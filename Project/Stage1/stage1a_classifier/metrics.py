"""Classifier metrics and validation-only confidence-threshold selection."""
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score

import config


def _measure(true_labels, predicted_labels, confidence, threshold):
    true_labels = list(true_labels)
    predicted_labels = list(predicted_labels)
    confidence = np.asarray(confidence, dtype=float)
    review = (confidence <= threshold) | (np.asarray(predicted_labels) == "missing_info")
    decided_indices = np.flatnonzero(~review)
    rejected_indices = [
        index for index in decided_indices if predicted_labels[index] == "spam"
    ]
    spam_precision = (
        sum(true_labels[index] == "spam" for index in rejected_indices) / len(rejected_indices)
        if rejected_indices else 0.0
    )
    return {
        "threshold": float(threshold),
        "macro_f1": float(f1_score(
            true_labels, predicted_labels, labels=config.LABELS, average="macro", zero_division=0
        )),
        "spam_precision": float(spam_precision),
        "spam_rejections": len(rejected_indices),
        "review_rate": float(review.mean()) if len(review) else 0.0,
        "review_count": int(review.sum()),
    }


def tune_threshold(true_labels, probabilities, spam_precision_target=config.SPAM_PRECISION_TARGET):
    """
    Maximize validation automation coverage while meeting the spam-precision target.

    Missing-info predictions always go to review. If the target cannot be met,
    select a threshold that avoids automatic spam rejection and report failure.
    """
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.ndim != 2 or probabilities.shape[1] != len(config.LABELS):
        raise ValueError(f"Expected probability matrix with {len(config.LABELS)} columns")
    if (len(probabilities) != len(true_labels) or not np.isfinite(probabilities).all()
            or (probabilities < 0).any() or (probabilities > 1).any()
            or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)):
        raise ValueError("Validation labels and valid probability rows must have equal length")
    if not 0 <= spam_precision_target <= 1:
        raise ValueError("spam_precision_target must be between 0 and 1")
    if len(probabilities) == 0:
        raise ValueError("Cannot tune a threshold on an empty validation set")

    predictions = [config.LABELS[index] for index in probabilities.argmax(axis=1)]
    confidence = probabilities.max(axis=1)
    thresholds = sorted(set([0.0, *confidence.tolist()]))
    candidates = [_measure(true_labels, predictions, confidence, value) for value in thresholds]
    feasible = [
        item for item in candidates
        if item["spam_rejections"] > 0 and item["spam_precision"] >= spam_precision_target
    ]
    if feasible:
        chosen = max(
            feasible,
            key=lambda item: (
                1 - item["review_rate"],
                item["spam_precision"],
                -item["threshold"],
            ),
        )
        return chosen, True

    no_spam_rejection = max(
        (item for item in candidates if item["spam_rejections"] == 0),
        key=lambda item: (1 - item["review_rate"], -item["threshold"]),
        default=None,
    )
    if no_spam_rejection is not None:
        return no_spam_rejection, False
    all_review = _measure(true_labels, predictions, confidence, 1.0)
    return all_review, False


def evaluate(true_labels, predicted_labels, confidence, threshold, title="Results"):
    """Print raw classifier Macro-F1 and cutoff-dependent review/spam safety metrics."""
    metrics = _measure(true_labels, predicted_labels, confidence, threshold)
    print(f"\n=== {title} ===")
    print(f"Threshold:      {metrics['threshold']:.6f}")
    print(f"Macro-F1:       {metrics['macro_f1']:.3f} (all reports, raw classifier labels)")
    print(f"Spam precision: {metrics['spam_precision']:.3f} "
          f"({metrics['spam_rejections']} auto-rejections)")
    print(f"Review rate:    {metrics['review_rate']:.1%} "
          f"({metrics['review_count']}/{len(true_labels)} reports)")
    print(classification_report(
        true_labels, predicted_labels, labels=config.LABELS, zero_division=0
    ))
    matrix = confusion_matrix(true_labels, predicted_labels, labels=config.LABELS)
    print("Confusion matrix (raw classifier labels):")
    print(matrix)
    return metrics
