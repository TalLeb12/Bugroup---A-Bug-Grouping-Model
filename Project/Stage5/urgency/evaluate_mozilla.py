"""
Test the urgency formula on real Mozilla bugs (midterm, slide 16).

Truth: the priority Mozilla developers set, P1 (most urgent) to P5. It stands in for our
3 raters until they rank game bugs. S = severity 1 to 4, N = 1 + people on the CC list.

    1. split 70 / 15 / 15, stratified by priority (random_state from config.py)
    2. train: grid search of α and β by Spearman
    3. validation: LOW / MEDIUM / HIGH thresholds (P1 = HIGH, P2 = MEDIUM, P3 to P5 = LOW)
    4. test: baseline N × S, the proposal's weights (α = 2, β = 1) and the calibrated weights

Run from the Stage5 folder (needs data/mozilla/mozilla_urgency.csv, see README section 5):
    python -m urgency.evaluate_mozilla
Writes results/stage5_mozilla_eval.json, .md and .png. It does not touch
saved_models/calibration.json, so the pipeline keeps α = 2, β = 1.
"""
import json
from itertools import combinations_with_replacement

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split

import config


def split(df):
    train_share, val_share, test_share = config.MOZILLA_SPLIT
    train, rest = train_test_split(df, test_size=val_share + test_share,
                                   random_state=config.RANDOM_SEED, stratify=df["priority"])
    val, test = train_test_split(rest, test_size=test_share / (val_share + test_share),
                                 random_state=config.RANDOM_SEED, stratify=rest["priority"])
    return train, val, test


def urgency(df, alpha, beta):
    return alpha * df["severity"] + beta * np.log2(1 + (1 + df["cc_count"]))


def baseline(df):
    return (1 + df["cc_count"]) * df["severity"]


def spearman(scores, df):
    """P1 is the most urgent, so compare with minus the priority."""
    return float(spearmanr(scores, -df["priority"]).statistic)


def grid_search(train):
    tried = [(spearman(urgency(train, a, b), train), a, b)
             for a in config.MOZILLA_ALPHA_GRID for b in config.MOZILLA_BETA_GRID]
    # Ties (same order of bugs) go to the values closest to the proposal's.
    best = max(tried, key=lambda t: (round(t[0], 4), -abs(t[1] - config.ALPHA), -abs(t[2] - config.BETA)))
    return best, sorted(tried, reverse=True)


def level(value, thresholds):
    if value >= thresholds["high"]:
        return "high"
    return "medium" if value >= thresholds["medium"] else "low"


def fit_thresholds(scores, truth):
    best, best_acc = None, -1.0
    for medium, high in combinations_with_replacement(sorted(set(scores)), 2):
        t = {"medium": medium, "high": high}
        acc = float(np.mean([level(s, t) == y for s, y in zip(scores, truth)]))
        if acc > best_acc:
            best, best_acc = t, acc
    return best, best_acc


def main():
    if not config.MOZILLA_DATA.exists():
        raise SystemExit(f"Missing {config.MOZILLA_DATA}. Build it with tools/convert_lamkanfi_urgency.py (README section 5).")
    df = pd.read_csv(config.MOZILLA_DATA)
    train, val, test = split(df)
    print(f"Mozilla bugs: {len(df)} | train {len(train)} | validation {len(val)} | test {len(test)}")

    (train_rho, alpha, beta), tried = grid_search(train)
    print("\nTrain, best α and β by Spearman:")
    for rho, a, b in tried[:5]:
        print(f"  α = {a:<4} β = {b:<5} {rho:.3f}")
    print(f"  chosen: α = {alpha}, β = {beta}")

    truth_val = val["priority"].map(config.MOZILLA_PRIORITY_LEVEL)
    truth_test = test["priority"].map(config.MOZILLA_PRIORITY_LEVEL)
    thresholds, val_acc = fit_thresholds(list(urgency(val, alpha, beta)), list(truth_val))
    test_acc = float(np.mean([level(s, thresholds) == y for s, y in zip(urgency(test, alpha, beta), truth_test)]))

    rows = [
        ("Report count × severity (baseline)", "N × S", spearman(baseline(test), test)),
        ("Formula, proposal weights", f"{config.ALPHA:g} × S + {config.BETA:g} × log2(1 + N)",
         spearman(urgency(test, config.ALPHA, config.BETA), test)),
        ("Formula, calibrated (ours)", f"{alpha:g} × S + {beta:g} × log2(1 + N)",
         spearman(urgency(test, alpha, beta), test)),
    ]
    print(f"\nTEST ({len(test)} bugs), Spearman vs developer priority:")
    for name, formula, rho in rows:
        print(f"  {name:<38} {formula:<26} {rho:.3f}")
    print(f"\nLevels: HIGH from {thresholds['high']:g}, MEDIUM from {thresholds['medium']:g}; "
          f"agreement with priority levels: validation {val_acc:.1%}, test {test_acc:.1%}")

    config.RESULTS_DIR.mkdir(exist_ok=True)
    summary = {
        "data": {"bugs": len(df), "train": len(train), "validation": len(val), "test": len(test)},
        "chosen": {"alpha": alpha, "beta": beta, "train_spearman": round(train_rho, 4)},
        "test_spearman": {name: round(rho, 4) for name, _, rho in rows},
        "levels": {"thresholds": thresholds, "validation_accuracy": round(val_acc, 4), "test_accuracy": round(test_acc, 4)},
        "train_grid_top": [{"alpha": a, "beta": b, "spearman": round(r, 4)} for r, a, b in tried[:10]],
        "note": "Pipeline keeps alpha = 2, beta = 1: the CC list is a weak stand-in for player report counts.",
    }
    (config.RESULTS_DIR / "stage5_mozilla_eval.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = ["# Stage 5 on Mozilla bugs", "",
          f"{len(df)} fixed Mozilla bugs, split {len(train)} / {len(val)} / {len(test)} (stratified by priority). "
          "Truth: developer priority P1 to P5. S = severity 1 to 4, N = 1 + people on the CC list.", "",
          "| System | Urgency formula | Spearman vs priority (test) |", "|---|---|---|"]
    md += [f"| {n} | {f} | {r:.3f} |" for n, f, r in rows]
    md += ["", f"Calibrated on train: α = {alpha}, β = {beta} (train Spearman {train_rho:.3f}).",
           f"Levels on validation: HIGH from {thresholds['high']:g}, MEDIUM from {thresholds['medium']:g}; "
           f"test agreement {test_acc:.1%}.", "",
           "The pipeline keeps α = 2, β = 1 until real player report counts can be used for calibration."]
    (config.RESULTS_DIR / "stage5_mozilla_eval.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 3.2))
        names = ["Baseline\nN × S", "Proposal\nα = 2, β = 1", f"Calibrated\nα = {alpha:g}, β = {beta:g}"]
        values = [r for _, _, r in rows]
        bars = ax.bar(names, values, color=["#b9b4cc", "#9c86f7", "#6c4cf5"])
        ax.bar_label(bars, labels=[f"{v:.3f}" for v in values], padding=3)
        ax.set_ylabel("Spearman vs priority (test)")
        ax.set_ylim(0, max(values) * 1.2)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(config.RESULTS_DIR / "stage5_mozilla_eval.png", dpi=150)
    except ImportError:
        print("(matplotlib not installed: no chart)")
    print(f"\nSaved to {config.RESULTS_DIR}/stage5_mozilla_eval.json, .md and .png")


if __name__ == "__main__":
    main()
