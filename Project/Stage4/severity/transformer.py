"""
Proposed method: fine-tune a small pretrained Transformer (RoBERTa by default),
the same as Stage 1A but with the 4 severity levels as classes.

Written as a plain PyTorch loop on purpose, so every step is visible:
tokenize -> forward pass -> loss -> backward -> update, once per batch.
"""
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

import config
from .base import SeverityClassifier

LABEL_TO_ID = {label: i for i, label in enumerate(config.LEVELS)}


class TransformerClassifier(SeverityClassifier):
    model_type = "transformer"

    def __init__(self, model_name=config.TRANSFORMER_NAME):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=len(config.LEVELS),
            id2label=dict(enumerate(config.LEVELS)),
            label2id=LABEL_TO_ID,
        ).to(self.device)

    # ------------------------------------------------------------ helpers
    def _tokenize(self, texts):
        return self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=config.TRANSFORMER_MAX_LENGTH,
            return_tensors="pt",
        ).to(self.device)

    def _batches(self, texts, labels=None, shuffle=False):
        """Yield (batch_texts, batch_label_ids) pairs."""
        indices = list(range(len(texts)))
        loader = DataLoader(indices, batch_size=config.TRANSFORMER_BATCH_SIZE, shuffle=shuffle)
        for batch_idx in loader:
            batch_texts = [texts[i] for i in batch_idx]
            batch_labels = None
            if labels is not None:
                batch_labels = torch.tensor([LABEL_TO_ID[labels[i]] for i in batch_idx], device=self.device)
            yield batch_texts, batch_labels

    # ------------------------------------------------------------ training
    def fit(self, texts, labels, val_texts=None, val_labels=None):
        texts, labels = list(texts), list(labels)
        torch.manual_seed(config.RANDOM_SEED)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=config.TRANSFORMER_LEARNING_RATE)
        steps_per_epoch = (len(texts) + config.TRANSFORMER_BATCH_SIZE - 1) // config.TRANSFORMER_BATCH_SIZE
        total_steps = steps_per_epoch * config.TRANSFORMER_EPOCHS
        scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

        best_f1, best_state = -1.0, None
        for epoch in range(1, config.TRANSFORMER_EPOCHS + 1):
            self.model.train()
            epoch_loss = 0.0
            for batch_texts, batch_labels in self._batches(texts, labels, shuffle=True):
                output = self.model(**self._tokenize(batch_texts), labels=batch_labels)
                output.loss.backward()
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                epoch_loss += output.loss.item()

            message = f"epoch {epoch}: train loss {epoch_loss / steps_per_epoch:.3f}"

            # Keep the epoch with the best validation Macro-F1.
            if val_texts is not None:
                val_f1 = f1_score(list(val_labels), self.predict(list(val_texts)), average="macro")
                message += f" | val Macro-F1 {val_f1:.3f}"
                if val_f1 > best_f1:
                    best_f1 = val_f1
                    best_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
            print(message)

        if best_state is not None:
            self.model.load_state_dict(best_state)
            print(f"kept the best epoch (val Macro-F1 {best_f1:.3f})")
        return self

    # ------------------------------------------------------------ inference
    @torch.no_grad()
    def predict_proba(self, texts):
        self.model.eval()
        texts = list(texts)
        all_probs = []
        for batch_texts, _ in self._batches(texts):
            logits = self.model(**self._tokenize(batch_texts)).logits
            all_probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
        return np.concatenate(all_probs)

    # ------------------------------------------------------------ save / load
    def save(self, folder):
        Path(folder).mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(folder)
        self.tokenizer.save_pretrained(folder)

    @classmethod
    def load(cls, folder):
        # A saved folder looks like a Hugging Face model, so load it the same way.
        return cls(model_name=str(folder))
