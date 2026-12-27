"""
The urgency formulas from the proposal (slide 16).

    Per bug:          Urgency = α·S + β·log2(1 + N)
    Per root cause:   Σ Urgency(bug)  (or the mean, or the mean weighted by report count)
    Baseline:         COUNT × SEVERITY  =  N · S

log2(1 + N): the 2nd report adds more than the 100th. A bug reported 100 times is
more urgent than one reported once, but not 100 times more.
"""
import math

import config


def severity_score(level: str) -> int:
    return config.SEVERITY_SCORE[level]


def bug_urgency(severity: str, reports: int, alpha: float, beta: float) -> float:
    return alpha * severity_score(severity) + beta * math.log2(1 + reports)


def baseline_score(severity: str, reports: int) -> float:
    """COUNT × SEVERITY: the starting point and the baseline (slide 16)."""
    return reports * severity_score(severity)


def aggregate(bugs, method: str) -> float:
    """bugs: [(urgency, report_count), ...] -> the root cause's urgency."""
    if method == "sum":
        return sum(u for u, _ in bugs)
    if method == "mean":
        return sum(u for u, _ in bugs) / len(bugs)
    if method == "weighted_mean":
        return sum(u * n for u, n in bugs) / sum(n for _, n in bugs)
    raise ValueError(f"Unknown aggregation {method!r}. Choose from {config.RC_AGGREGATIONS}")


# ---------------------------------------------------------------- levels
def thresholds_from_shares(values) -> dict:
    """
    Relative levels, used until calibration sets real thresholds:
    the top HIGH_SHARE of the list are HIGH, the next MEDIUM_SHARE MEDIUM.
    """
    ordered = sorted(values, reverse=True)
    if not ordered:
        return {"high": math.inf, "medium": math.inf}
    n_high = max(1, round(len(ordered) * config.HIGH_SHARE))
    n_medium = round(len(ordered) * config.MEDIUM_SHARE)
    high = ordered[n_high - 1]
    medium = ordered[min(n_high + n_medium, len(ordered)) - 1]
    return {"high": high, "medium": medium}


def level(value: float, thresholds: dict) -> str:
    if value >= thresholds["high"]:
        return "high"
    if value >= thresholds["medium"]:
        return "medium"
    return "low"
