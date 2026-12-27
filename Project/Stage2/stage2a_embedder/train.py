"""
Train and evaluate a Stage 2A embedder.

Run from the project folder:
    python -m stage2a_embedder.train --model baseline
    python -m stage2a_embedder.train --model transformer
    python -m stage2a_embedder.train --model transformer --epochs 0 --save-as bge_no_finetune
                                                                      (no fine-tuning, kept separately)
    python -m stage2a_embedder.train --model transformer --data data/our_pilot_set.jsonl

Prints:
  - Recall@k for k in config.K_VALUES_TO_COMPARE -> use it to choose CANDIDATE_K
  - the cosine-only baseline: the best similarity threshold on validation, scored on TEST
  - the minimum similarity for sending a candidate to the LLM, picked on validation

Compare all saved embedders afterwards with:  python compare_models.py --data <same file>
"""
import argparse

import numpy as np

import config
from . import create_embedder, save_embedder
from .data import load_bug_reports, split_by_bug
from .metrics import best_threshold, pair_similarities, print_scores, recall_at_k, threshold_scores


def describe(name, df):
    sizes = df["bug_id"].value_counts()
    return f"{name} {len(df)} reports / {len(sizes)} bugs ({(sizes > 1).sum()} with duplicates)"


def main():
    parser = argparse.ArgumentParser(description="Train the Stage 2A embedder")
    parser.add_argument("--model", choices=["baseline", "transformer"], default="baseline")
    parser.add_argument("--data", default=config.EMBEDDER_DATA, help="JSONL with bug_id, report, structured")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override EMBEDDING_EPOCHS (transformer only; 0 = no fine-tuning)")
    parser.add_argument("--save-as", default=None,
                        help="Folder name under saved_models/ (default: the model type). Use it to keep several runs.")
    args = parser.parse_args()

    # 1. Data, split by bug
    train, val, test = split_by_bug(load_bug_reports(args.data))
    print(" | ".join(describe(n, d) for n, d in [("train", train), ("validation", val), ("test", test)]))

    # 2. Train (the transformer uses validation to pick its best epoch)
    embedder = create_embedder(args.model)
    if args.epochs is not None and hasattr(embedder, "epochs"):
        embedder.epochs = args.epochs
    embedder.fit(train["text"], train["bug_id"], val["text"], val["bug_id"])

    val_vectors, test_vectors = embedder.encode(val["text"]), embedder.encode(test["text"])

    # 3. Retrieval: does the right bug make it into the k candidates?
    for title, vectors, part in [("validation", val_vectors, val), ("TEST", test_vectors, test)]:
        recalls = recall_at_k(vectors, part["bug_id"], config.K_VALUES_TO_COMPARE)
        print_scores({f"Recall@{k}": r for k, r in recalls.items()}, f"{args.model} retrieval - {title}")
    print(f"\n(CANDIDATE_K in config.py is {config.CANDIDATE_K}: pick the smallest k with high validation recall)")

    # 4. Baseline merging: cosine threshold only. Tuned on validation, reported on test.
    val_sims, val_same = pair_similarities(val_vectors, val["bug_id"])
    threshold = best_threshold(val_sims, val_same)
    test_sims, test_same = pair_similarities(test_vectors, test["bug_id"])
    print_scores(threshold_scores(test_sims, test_same, threshold),
                 f"cosine-only baseline, threshold {threshold:.3f} (from validation) - TEST pairs")

    # 5. Below which similarity is a candidate not worth an LLM call?
    #    Keep CANDIDATE_KEEP_SHARE of the real duplicate pairs above it.
    min_similarity = float(np.quantile(val_sims[val_same], 1 - config.CANDIDATE_KEEP_SHARE))
    lost = (test_sims[test_same] < min_similarity).mean()
    not_sent = (test_sims[~test_same] < min_similarity).mean()
    print(f"\nCandidate minimum similarity {min_similarity:.3f} (keeps {config.CANDIDATE_KEEP_SHARE:.0%} "
          f"of validation duplicates).\nOn TEST: {lost:.0%} of duplicate pairs fall below it (never reach "
          f"the LLM), {not_sent:.0%} of non-duplicate pairs are filtered out (LLM calls saved).")

    # 6. Save, so stage2_merge.py can use it
    folder = config.MODELS_DIR / (args.save_as or args.model)
    save_embedder(embedder, folder, cosine_threshold=threshold, candidate_min_similarity=min_similarity,
                  extra={"trained_on": str(args.data)})
    print(f"\nSaved to {folder}")


if __name__ == "__main__":
    main()
