"""
Compare every saved Stage 4 severity model on the SAME test split.

Run from the Stage4 folder, after training the models you want to compare:
    python -m severity.train --model tfidf
    python -m severity.train --model transformer
    python compare_models.py

Options:
    --models tfidf transformer     only these folders in saved_models/ (default: all of them)
    --data data/severity           must be the data the models were trained on (default: read from the models)
    --eval-data data/game.csv      also compare on an extra labeled test set (e.g. real game reports)

The rules baseline is always included (it needs no training).
Writes to results/:
    stage4_comparison.csv          Macro-F1, 2+ levels off, F1 per level, for every model
    stage4_confusion_matrices.png  one confusion matrix per model, side by side
    stage4_f1_per_level.png        F1 per severity level, one bar per model
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

import config
from severity import META_FILE, create_classifier, load_classifier
from severity.data import load_training_data, split_data
from severity.metrics import evaluate

RESULTS_DIR = config.PROJECT_DIR / "results"


def saved_models(names):
    folders = sorted(p for p in config.MODELS_DIR.glob("*") if (p / META_FILE).exists())
    if names:
        folders = [config.MODELS_DIR / n for n in names]
    return folders


def training_data_of(folders, override):
    """Use the data the models were trained on, so the test split is identical."""
    if override:
        return override
    used = {json.loads((f / META_FILE).read_text()).get("trained_on") for f in folders}
    used.discard(None)
    if len(used) > 1:
        raise SystemExit(f"These models were trained on different data: {sorted(used)}\n"
                         "Their test splits differ, so the comparison would not be fair. "
                         "Pick models with --models, or retrain them on the same --data.")
    path = used.pop() if used else None
    if path and Path(path).exists():
        return path
    if path:
        print(f"(trained on {path}, which is not here; using {config.TRAINING_DATA_DIR} instead)")
    return config.TRAINING_DATA_DIR


def score(name, labels, predicted):
    labels, predicted = list(labels), list(predicted)
    headline = evaluate(labels, predicted, title=name, show=False)
    per_level = f1_score(labels, predicted, labels=config.LEVELS, average=None, zero_division=0)
    row = {"model": name, "macro_f1": headline["macro_f1"], "two_plus_levels_off": headline["far_off"]}
    row.update({f"f1_{config.LEVEL_NAMES[l]}": v for l, v in zip(config.LEVELS, per_level)})
    matrix = confusion_matrix(labels, predicted, labels=config.LEVELS)
    return row, matrix


def compare(models, texts, labels, title, tag):
    rows, matrices = [], {}
    for name, classifier in models.items():
        row, matrix = score(name, labels, classifier.predict(list(texts)))
        rows.append(row)
        matrices[name] = matrix
    table = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    print(f"\n=== {title} ({len(labels)} reports) ===")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    table.to_csv(RESULTS_DIR / f"stage4_comparison{tag}.csv", index=False)
    plot(matrices, table, title, tag)


def plot(matrices, table, title, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [config.LEVEL_NAMES[l] for l in config.LEVELS]
    order = list(table["model"])

    # Confusion matrices: colour = share of each true level (rows add up to 100%), text = count
    fig, axes = plt.subplots(1, len(order), figsize=(4.2 * len(order), 4.9), squeeze=False)
    for ax, name in zip(axes[0], order):
        m = matrices[name]
        share = m / np.maximum(m.sum(axis=1, keepdims=True), 1)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, f"{m[i, j]}\n{share[i, j]:.0%}", ha="center", va="center", fontsize=8,
                        color="white" if share[i, j] > 0.6 else "black")
        ax.set_xticks(range(len(names)), names, rotation=30, fontsize=8)
        ax.set_yticks(range(len(names)), names, fontsize=8)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        f1 = table.loc[table["model"] == name, "macro_f1"].item()
        ax.set_title(f"{name}\nMacro-F1 {f1:.3f}", fontsize=10)
    fig.suptitle(f"Stage 4 severity - {title}")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"stage4_confusion_matrices{tag}.png", dpi=150)
    plt.close(fig)

    # F1 per level, one bar per model
    fig, ax = plt.subplots(figsize=(8, 4))
    width = 0.8 / len(order)
    for k, name in enumerate(order):
        row = table[table["model"] == name].iloc[0]
        values = [row[f"f1_{n}"] for n in names]
        bars = ax.bar(np.arange(len(names)) + k * width - 0.4 + width / 2, values, width, label=name)
        ax.bar_label(bars, fmt="%.2f", fontsize=7)
    ax.set_xticks(range(len(names)), names)
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1")
    ax.set_title(f"Stage 4 F1 per severity level - {title}")
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"stage4_f1_per_level{tag}.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Compare saved Stage 4 models on the same test split")
    parser.add_argument("--models", nargs="*", help="Folder names in saved_models/ (default: all)")
    parser.add_argument("--data", default=None, help="Training data (default: what the models were trained on)")
    parser.add_argument("--eval-data", default=None, help="Extra labeled CSV, e.g. real game reports")
    args = parser.parse_args()

    folders = saved_models(args.models)
    data = training_data_of(folders, args.data)
    _, _, test = split_data(load_training_data(data))

    models = {"rules baseline": create_classifier("rules")}
    for folder in folders:
        if folder.name != "rules":
            models[folder.name] = load_classifier(folder)
    if len(models) == 1:
        print("No trained models in saved_models/ yet - only the rules baseline is compared.")

    RESULTS_DIR.mkdir(exist_ok=True)
    compare(models, test["text"], test["label"], "test split", "")
    if args.eval_data:
        extra = load_training_data(args.eval_data)
        compare(models, extra["text"], extra["label"], "extra test set", "_extra")
    print(f"\nTables and charts saved in {RESULTS_DIR}")


if __name__ == "__main__":
    main()
