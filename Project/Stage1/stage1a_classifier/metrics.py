"""The Stage 1A metrics from the proposal: Macro-F1, spam Precision, confusion matrix."""
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score

import config


def evaluate(true_labels, predicted_labels, title="Results") -> dict:
    """Print a readable report and return the headline numbers."""
    macro_f1 = f1_score(true_labels, predicted_labels, labels=config.LABELS, average="macro")
    # Spam precision matters most: a real bug marked as spam gets thrown away.
    spam_precision = precision_score(
        true_labels, predicted_labels, labels=["spam"], average="macro", zero_division=0
    )

    print(f"\n=== {title} ===")
    print(f"Macro-F1:       {macro_f1:.3f}")
    print(f"Spam Precision: {spam_precision:.3f}\n")
    print(classification_report(true_labels, predicted_labels, labels=config.LABELS, zero_division=0))

    matrix = confusion_matrix(true_labels, predicted_labels, labels=config.LABELS)
    table = pd.DataFrame(
        matrix,
        index=[f"true {l}" for l in config.LABELS],
        columns=[f"pred {l}" for l in config.LABELS],
    )
    print("Confusion matrix:")
    print(table.to_string())

    return {"macro_f1": macro_f1, "spam_precision": spam_precision}
