"""
Compare every saved Stage 2A embedder on the SAME test split.

Run from the Stage2 folder, after training the embedders you want to compare, e.g.:
    python -m stage2a_embedder.train --model baseline    --data data/gitbugs_duplicates.jsonl
    python -m stage2a_embedder.train --model transformer --data data/gitbugs_duplicates.jsonl --epochs 0 --save-as bge_no_finetune
    python -m stage2a_embedder.train --model transformer --data data/gitbugs_duplicates.jsonl
    python compare_models.py

Options:
    --models baseline transformer   only these folders in saved_models/ (default: all of them)
    --data data/....jsonl           must be the data the models were trained on (default: read from the models)

Each embedder merges two test reports when their similarity is at or above the threshold
it picked on validation during training (cosine-only merging, no LLM).
Writes to results/:
    stage2_comparison.csv          Recall@k, pair precision / recall / F1, pair counts
    stage2_recall_at_k.png         Recall@k curves, one line per model
    stage2_pair_confusion.png      2x2 pair confusion matrix per model (merged or not vs. truly same bug or not)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import config
from stage2a_embedder import META_FILE, load_embedder
from stage2a_embedder.data import load_bug_reports, split_by_bug
from stage2a_embedder.metrics import pair_similarities, recall_at_k, threshold_scores

RESULTS_DIR = config.PROJECT_DIR / "results"


def saved_models(names):
    if names:
        return [config.MODELS_DIR / n for n in names]
    return sorted(p for p in config.MODELS_DIR.glob("*") if (p / META_FILE).exists())


def training_data_of(folders, override):
    """Use the data the models were trained on, so the test split is identical."""
    if override:
        return override
    used = {json.loads((f / META_FILE).read_text()).get("trained_on") for f in folders}
    if None in used:
        raise SystemExit("Some models do not record their training data (trained before this script existed).\n"
                         "Pass it explicitly:  python compare_models.py --data data/<file>.jsonl")
    if len(used) > 1:
        raise SystemExit(f"These models were trained on different data: {sorted(used)}\n"
                         "Their test splits differ, so the comparison would not be fair. "
                         "Pick models with --models, or retrain them on the same --data.")
    path = used.pop()
    if not Path(path).exists():
        raise SystemExit(f"The models were trained on {path}, which is not here. Pass --data.")
    return path


def main():
    parser = argparse.ArgumentParser(description="Compare saved Stage 2A embedders on the same test split")
    parser.add_argument("--models", nargs="*", help="Folder names in saved_models/ (default: all)")
    parser.add_argument("--data", default=None, help="Data file (default: what the models were trained on)")
    args = parser.parse_args()

    folders = saved_models(args.models)
    if not folders:
        raise SystemExit("No saved embedders yet. Train one first, e.g.\n"
                         "    python -m stage2a_embedder.train --model baseline --data data/gitbugs_duplicates.jsonl")
    _, _, test = split_by_bug(load_bug_reports(training_data_of(folders, args.data)))
    print(f"Test split: {len(test)} reports, {test['bug_id'].nunique()} bugs")

    rows, pair_counts = [], {}
    for folder in folders:
        embedder = load_embedder(folder)
        vectors = embedder.encode(test["text"])
        recalls = recall_at_k(vectors, test["bug_id"], config.K_VALUES_TO_COMPARE)
        sims, same = pair_similarities(vectors, test["bug_id"])
        merged = sims >= embedder.cosine_threshold
        tp, fp = int((merged & same).sum()), int((merged & ~same).sum())
        fn, tn = int((~merged & same).sum()), int((~merged & ~same).sum())
        pair_counts[folder.name] = np.array([[tp, fn], [fp, tn]])
        row = {"model": folder.name, **{f"recall@{k}": r for k, r in recalls.items()},
               **{f"pair_{k}": v for k, v in threshold_scores(sims, same, embedder.cosine_threshold).items()},
               "threshold": embedder.cosine_threshold, "wrong_merges": fp, "missed_merges": fn}
        rows.append(row)

    table = pd.DataFrame(rows).sort_values("pair_f1", ascending=False)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    RESULTS_DIR.mkdir(exist_ok=True)
    table.to_csv(RESULTS_DIR / "stage2_comparison.csv", index=False)
    plot(table, pair_counts)
    print(f"\nTables and charts saved in {RESULTS_DIR}")


def plot(table, pair_counts):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ks = config.K_VALUES_TO_COMPARE
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for _, row in table.iterrows():
        values = [row[f"recall@{k}"] for k in ks]
        ax.plot(ks, values, marker="o", label=row["model"])
        ax.annotate(f"{values[-1]:.2f}", (ks[-1], values[-1]), xytext=(4, 0), textcoords="offset points",
                    fontsize=8, va="center")
    ax.set_xticks(ks)
    ax.set_xlabel("k (candidates looked at)")
    ax.set_ylabel("Recall@k")
    ax.set_ylim(0, 1)
    ax.set_title("Stage 2 - is the right bug among the top k?")
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "stage2_recall_at_k.png", dpi=150)
    plt.close(fig)

    order = list(table["model"])
    fig, axes = plt.subplots(1, len(order), figsize=(4 * len(order), 3.8), squeeze=False)
    labels = ["same bug", "different bugs"]
    for ax, name in zip(axes[0], order):
        m = pair_counts[name]
        share = m / np.maximum(m.sum(axis=1, keepdims=True), 1)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{m[i, j]:,}\n{share[i, j]:.1%}", ha="center", va="center", fontsize=9,
                        color="white" if share[i, j] > 0.6 else "black")
        ax.set_xticks([0, 1], ["merged", "not merged"])
        ax.set_yticks([0, 1], labels)
        ax.set_ylabel("truth")
        f1 = table.loc[table["model"] == name, "pair_f1"].item()
        ax.set_title(f"{name}\npair F1 {f1:.3f}", fontsize=10)
    fig.suptitle("Stage 2 - report pairs on the test split (wrong merges = different bugs, merged)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "stage2_pair_confusion.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
