"""The Stage 4 metrics from the proposal: Macro-F1 and a confusion matrix."""
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score

import config


def evaluate(true_labels, predicted_labels, title="Results", show=True) -> dict:
    """Print a readable report and return the headline numbers."""
    true_labels, predicted_labels = list(true_labels), list(predicted_labels)
    macro_f1 = f1_score(true_labels, predicted_labels, labels=config.LEVELS, average="macro", zero_division=0)
    # How often the guess is two or more levels off (LOW called HIGH): the worst kind of mistake.
    far_off = sum(abs(config.LEVEL_SCORE[t] - config.LEVEL_SCORE[p]) >= 2
                  for t, p in zip(true_labels, predicted_labels)) / len(true_labels)
    if show:
        names = [config.LEVEL_NAMES[l] for l in config.LEVELS]
        print(f"\n=== {title} ===")
        print(f"Macro-F1:            {macro_f1:.3f}")
        print(f"2+ levels off:       {far_off:.1%}\n")
        print(classification_report(true_labels, predicted_labels, labels=config.LEVELS,
                                    target_names=names, zero_division=0))
        matrix = confusion_matrix(true_labels, predicted_labels, labels=config.LEVELS)
        table = pd.DataFrame(matrix, index=[f"true {n}" for n in names], columns=[f"pred {n}" for n in names])
        print("Confusion matrix:")
        print(table.to_string())
    return {"macro_f1": macro_f1, "far_off": far_off}
