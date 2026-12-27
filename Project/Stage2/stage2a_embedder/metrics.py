"""
The Stage 2 metrics from the proposal: Recall@k (did the right bug make the
candidate list?) and pairwise Precision, Recall, F1 (were the right reports merged?).
"""
from itertools import combinations

import numpy as np


def recall_at_k(vectors, bug_ids, ks) -> dict:
    """
    For every report whose bug has at least one other report: rank all other
    reports' bugs by similarity and check whether its own bug is in the top k.
    Returns {k: share of hits}.
    """
    bug_ids = list(bug_ids)
    similarities = vectors @ vectors.T
    hits = {k: 0 for k in ks}
    queries = 0
    for i, bug_id in enumerate(bug_ids):
        if bug_ids.count(bug_id) < 2:
            continue
        queries += 1
        ranked_bugs = []
        for j in np.argsort(-similarities[i]):
            if j != i and bug_ids[j] not in ranked_bugs:
                ranked_bugs.append(bug_ids[j])
        position = ranked_bugs.index(bug_id)
        for k in ks:
            hits[k] += position < k
    return {k: hits[k] / queries if queries else float("nan") for k in ks}


def pair_similarities(vectors, bug_ids):
    """Similarity of every pair of reports, and whether the pair is the same bug."""
    bug_ids = list(bug_ids)
    similarities, same = [], []
    for i, j in combinations(range(len(bug_ids)), 2):
        similarities.append(float(vectors[i] @ vectors[j]))
        same.append(bug_ids[i] == bug_ids[j])
    return np.array(similarities), np.array(same)


def precision_recall_f1(true_positive, false_positive, false_negative) -> dict:
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def threshold_scores(similarities, same, threshold) -> dict:
    """Pair-level scores if every pair above `threshold` is called a duplicate."""
    predicted = similarities >= threshold
    return precision_recall_f1(int((predicted & same).sum()), int((predicted & ~same).sum()),
                               int((~predicted & same).sum()))


def best_threshold(similarities, same) -> float:
    """The similarity threshold with the best pair-level F1 (pick it on validation)."""
    if not same.any():
        raise ValueError("no duplicate pairs to tune the threshold on")
    candidates = np.unique(similarities[same])
    return float(max(candidates, key=lambda t: threshold_scores(similarities, same, t)["f1"]))


def pairwise_scores(true_bug_ids, predicted_bug_ids) -> dict:
    """
    Compare a merge result with the truth, over every pair of reports:
    a pair is positive if both reports are in the same bug.
    Precision = of the pairs we merged, how many really are the same bug.
    """
    true_bug_ids, predicted_bug_ids = list(true_bug_ids), list(predicted_bug_ids)
    tp = fp = fn = 0
    for i, j in combinations(range(len(true_bug_ids)), 2):
        truly_same = true_bug_ids[i] == true_bug_ids[j]
        merged = predicted_bug_ids[i] == predicted_bug_ids[j]
        tp += truly_same and merged
        fp += merged and not truly_same
        fn += truly_same and not merged
    return precision_recall_f1(tp, fp, fn)


def print_scores(scores: dict, title="Results"):
    print(f"\n=== {title} ===")
    for name, value in scores.items():
        print(f"{name:<12} {value:.3f}")
