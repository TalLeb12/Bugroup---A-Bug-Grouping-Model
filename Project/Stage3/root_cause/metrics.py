"""
Stage 3 metrics.

Classification (each bug against its true root causes; a bug can have several):
    precision   of the root causes we gave bugs, how many were right
    recall      of the bugs' true root causes, how many we found
    F1          the two together
    exact match the bug got exactly its true set of root causes (Unknown counts as the empty set)
    macro-F1    F1 per root cause, averaged, so small root causes count as much as big ones
    Unknown     on standalone bugs (should be high) and on bugs with a real cause (should be low)

Pairwise (from the proposal, slide 14, and the only score that also applies to clustering):
a pair of bugs is positive if they share at least one root cause. Pairs are only
formed inside one game.
"""
from itertools import combinations


def _prf(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def classification_scores(true_sets, predicted_sets, cause_ids) -> dict:
    tp = sum(len(t & p) for t, p in zip(true_sets, predicted_sets))
    fp = sum(len(p - t) for t, p in zip(true_sets, predicted_sets))
    fn = sum(len(t - p) for t, p in zip(true_sets, predicted_sets))
    precision, recall, f1 = _prf(tp, fp, fn)

    per_cause = {}
    for rc in cause_ids:
        c_tp = sum(rc in t and rc in p for t, p in zip(true_sets, predicted_sets))
        c_fp = sum(rc not in t and rc in p for t, p in zip(true_sets, predicted_sets))
        c_fn = sum(rc in t and rc not in p for t, p in zip(true_sets, predicted_sets))
        if c_tp + c_fn:                       # only root causes that have test bugs
            per_cause[rc] = _prf(c_tp, c_fp, c_fn)[2]

    unknown = [not p for p in predicted_sets]
    standalone = [u for u, t in zip(unknown, true_sets) if not t]
    caused = [u for u, t in zip(unknown, true_sets) if t]
    n = len(true_sets)
    return {
        "precision": precision, "recall": recall, "f1": f1,
        "exact_match": sum(t == p for t, p in zip(true_sets, predicted_sets)) / n if n else 0.0,
        "macro_f1": sum(per_cause.values()) / len(per_cause) if per_cause else 0.0,
        "per_cause_f1": per_cause,
        "unknown_rate": sum(unknown) / n if n else 0.0,
        "unknown_on_standalone": sum(standalone) / len(standalone) if standalone else float("nan"),
        "unknown_on_caused": sum(caused) / len(caused) if caused else float("nan"),
    }


def pair_counts(true_sets, predicted_sets) -> dict:
    """true_sets / predicted_sets: one set of root-cause ids per bug, same order."""
    tp = fp = fn = 0
    for i, j in combinations(range(len(true_sets)), 2):
        truly = bool(true_sets[i] & true_sets[j])
        predicted = bool(predicted_sets[i] & predicted_sets[j])
        tp += truly and predicted
        fp += predicted and not truly
        fn += truly and not predicted
    return {"tp": tp, "fp": fp, "fn": fn}


def pair_scores(true_sets, predicted_sets) -> dict:
    counts = pair_counts(true_sets, predicted_sets)
    if counts["tp"] + counts["fn"] == 0:      # no two bugs share a root cause: nothing to measure
        nan = float("nan")
        return {"pair_precision": nan, "pair_recall": nan, "pair_f1": nan, **counts}
    precision, recall, f1 = _prf(counts["tp"], counts["fp"], counts["fn"])
    return {"pair_precision": precision, "pair_recall": recall, "pair_f1": f1, **counts}
