"""
Proposed method: a pretrained embedding model (BGE-M3 by default), optionally
fine-tuned on our duplicate groups.

Fine-tuning uses a contrastive loss: two reports of the same bug are pulled
together, and every other report in the batch is pushed away. Written as a
plain PyTorch loop on purpose, like Stage 1A, so every step is visible.
"""
import random
import time
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from transformers import get_linear_schedule_with_warmup

import config
from .base import ReportEmbedder
from .metrics import recall_at_k


class TransformerEmbedder(ReportEmbedder):
    model_type = "transformer"

    def __init__(self, model_name=config.EMBEDDING_NAME, epochs=config.EMBEDDING_EPOCHS):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(model_name, device=self.device)
        self.model.max_seq_length = config.EMBEDDING_MAX_LENGTH
        self.epochs = epochs

    # ------------------------------------------------------------ helpers
    def _embed_with_grad(self, texts):
        """Like encode(), but keeps gradients so we can train."""
        # Newer sentence-transformers call it `preprocess`, older ones `tokenize`.
        prepare = getattr(self.model, "preprocess", None) or self.model.tokenize
        features = prepare(list(texts))
        features = {name: value.to(self.device) if torch.is_tensor(value) else value
                    for name, value in features.items()}
        vectors = self.model(features)["sentence_embedding"]
        return F.normalize(vectors, dim=-1)

    @staticmethod
    def _positive_pairs(texts, bug_ids):
        """Every pair of reports that belong to the same bug: [(text_a, text_b, bug_id), ...]."""
        by_bug = defaultdict(list)
        for text, bug_id in zip(texts, bug_ids):
            by_bug[bug_id].append(text)
        return [(a, b, bug_id) for bug_id, group in by_bug.items() for a, b in combinations(group, 2)]

    @staticmethod
    def _batches(pairs, batch_size):
        """
        Shuffle and cut into batches with at most one pair per bug. The other
        pairs in a batch serve as negatives, so two pairs of the same bug in one
        batch would teach the model that duplicates are different.
        """
        pairs = pairs[:]
        random.shuffle(pairs)
        while pairs:
            batch, used_bugs, rest = [], set(), []
            for pair in pairs:
                if len(batch) < batch_size and pair[2] not in used_bugs:
                    batch.append(pair)
                    used_bugs.add(pair[2])
                else:
                    rest.append(pair)
            pairs = rest
            yield batch

    def _copy_to_cpu(self):
        """Backup of the weights in normal RAM (a copy on the GPU would cost as much memory as the model)."""
        return {k: v.detach().to("cpu", copy=True) for k, v in self.model.state_dict().items()}

    def _freeze_word_embeddings(self):
        """
        BGE-M3's word-embedding table (250k words x 1024) is almost half of the model.
        Freezing it saves several GB of gradients and optimizer state; the layers that
        combine words into a meaning are still trained.
        """
        transformer = getattr(self.model[0], "auto_model", None)
        embeddings = getattr(getattr(transformer, "embeddings", None), "word_embeddings", None)
        if embeddings is not None:
            embeddings.weight.requires_grad_(False)

    def _val_recall(self, val_texts, val_bug_ids):
        return recall_at_k(self.encode(val_texts), val_bug_ids, [1])[1]

    # ------------------------------------------------------------ training
    def fit(self, texts, bug_ids, val_texts=None, val_bug_ids=None):
        if self.epochs == 0:
            print("EMBEDDING_EPOCHS = 0: using the model as downloaded, no fine-tuning")
            return self

        texts, bug_ids = list(texts), list(bug_ids)
        random.seed(config.RANDOM_SEED)
        torch.manual_seed(config.RANDOM_SEED)

        pairs = self._positive_pairs(texts, bug_ids)
        if not pairs:
            raise ValueError("training data has no bug with 2+ reports, nothing to learn from")
        steps_per_epoch = len(list(self._batches(pairs, config.EMBEDDING_BATCH_SIZE)))
        total_steps = steps_per_epoch * self.epochs

        if getattr(config, "EMBEDDING_FREEZE_WORD_EMBEDDINGS", True):
            self._freeze_word_embeddings()
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        print(f"training {sum(p.numel() for p in trainable) / 1e6:.0f}M of "
              f"{sum(p.numel() for p in self.model.parameters()) / 1e6:.0f}M parameters on {self.device}, "
              f"{steps_per_epoch} steps per epoch")
        optimizer = torch.optim.AdamW(trainable, lr=config.EMBEDDING_LEARNING_RATE)
        scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

        # Start from the untrained model's score, so fine-tuning can never make things worse.
        best_recall, best_state = -1.0, None
        if val_texts is not None:
            best_recall = self._val_recall(val_texts, val_bug_ids)
            best_state = self._copy_to_cpu()
            print(f"before training: val Recall@1 {best_recall:.3f}")

        for epoch in range(1, self.epochs + 1):
            self.model.train()
            epoch_loss = 0.0
            started = time.time()
            for step, batch in enumerate(self._batches(pairs, config.EMBEDDING_BATCH_SIZE), 1):
                vectors_a = self._embed_with_grad([a for a, _, _ in batch])
                vectors_b = self._embed_with_grad([b for _, b, _ in batch])
                # scores[i][j] = similarity of a_i and b_j. The right answer for a_i is b_i.
                scores = vectors_a @ vectors_b.T / config.EMBEDDING_TEMPERATURE
                targets = torch.arange(len(batch), device=self.device)
                loss = (F.cross_entropy(scores, targets) + F.cross_entropy(scores.T, targets)) / 2

                loss.backward()
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                epoch_loss += loss.item()
                if step % 10 == 0 or step == steps_per_epoch:
                    per_step = (time.time() - started) / step
                    print(f"  epoch {epoch} step {step}/{steps_per_epoch} | loss {loss.item():.3f} | "
                          f"{per_step:.1f}s/step, ~{per_step * (steps_per_epoch - step) / 60:.0f} min left", flush=True)

            message = f"epoch {epoch}: train loss {epoch_loss / steps_per_epoch:.3f}"

            # Keep the epoch with the best validation Recall@1.
            if val_texts is not None:
                val_recall = self._val_recall(val_texts, val_bug_ids)
                message += f" | val Recall@1 {val_recall:.3f}"
                if val_recall > best_recall:
                    best_recall = val_recall
                    best_state = self._copy_to_cpu()
            print(message)

        if best_state is not None:
            self.model.load_state_dict(best_state)
            print(f"kept the best version (val Recall@1 {best_recall:.3f})")
        return self

    # ------------------------------------------------------------ inference
    def encode(self, texts):
        self.model.eval()
        return self.model.encode(
            list(texts),
            batch_size=config.EMBEDDING_BATCH_SIZE,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)

    # ------------------------------------------------------------ save / load
    def save(self, folder):
        Path(folder).mkdir(parents=True, exist_ok=True)
        self.model.save(str(folder))

    @classmethod
    def load(cls, folder):
        # A saved folder looks like a downloaded model, so load it the same way.
        return cls(model_name=str(folder), epochs=0)
