"""Evaluate local embedding similarity on reviewed labeled report pairs."""
import argparse
import json
from pathlib import Path

from embedding_checker import DEFAULT_MODEL, EmbeddingDuplicateChecker

DEFAULT_THRESHOLDS = [0.7, 0.75, 0.8, 0.85, 0.9]


def _read_pairs(path):
    with Path(path).open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def _metrics(pairs, scores, threshold):
    true_positive = false_positive = false_negative = true_negative = 0
    for pair, score in zip(pairs, scores):
        predicted_duplicate = score >= threshold
        is_duplicate = pair["label"] == "duplicate"
        if is_duplicate and predicted_duplicate:
            true_positive += 1
        elif not is_duplicate and predicted_duplicate:
            false_positive += 1
        elif is_duplicate:
            false_negative += 1
        else:
            true_negative += 1

    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive else 0.0
    )
    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative else 0.0
    )
    accuracy = (true_positive + true_negative) / len(pairs)
    return {
        "threshold": threshold,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_negative": true_negative,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "accuracy": round(accuracy, 4),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the local embedding model on reviewed report pairs."
    )
    parser.add_argument(
        "--pairs",
        default="examples/labeled_pairs.jsonl",
        help="JSONL file with report pairs and review_status labels",
    )
    parser.add_argument(
        "--thresholds",
        nargs="+",
        type=float,
        default=DEFAULT_THRESHOLDS,
        help="Cosine similarity cutoffs to evaluate",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model name or local folder")
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default=None,
        help="Inference device (default: automatic selection)",
    )
    args = parser.parse_args()

    if any(not 0 <= threshold <= 1 for threshold in args.thresholds):
        parser.error("all thresholds must be between 0 and 1")

    all_pairs = _read_pairs(args.pairs)
    reviewed = [pair for pair in all_pairs if pair.get("review_status") == "reviewed"]
    if not reviewed:
        parser.error("the pair file contains no rows marked review_status='reviewed'")
    if any(pair.get("label") not in {"duplicate", "not_duplicate"} for pair in reviewed):
        parser.error("reviewed rows must have label 'duplicate' or 'not_duplicate'")

    checker = EmbeddingDuplicateChecker(
        [pair["report_b"] for pair in reviewed],
        model_name=args.model,
        device=args.device,
    )
    scores = []
    for index, pair in enumerate(reviewed):
        ranked = checker.rank_reports(pair["report_a"])
        match = next(
            (item for item in ranked if item["collection_index"] == index),
            None,
        )
        scores.append(match["similarity"] if match else 0.0)

    print(json.dumps({
        "model": args.model,
        "reviewed_pair_count": len(reviewed),
        "pending_pair_count_excluded": len(all_pairs) - len(reviewed),
        "warning": "Synthetic-pair results are for development only.",
        "pair_scores": [
            {
                "pair_id": pair["pair_id"],
                "label": pair["label"],
                "similarity": score,
            }
            for pair, score in zip(reviewed, scores)
        ],
        "threshold_metrics": [
            _metrics(reviewed, scores, threshold)
            for threshold in args.thresholds
        ],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
