"""
The Stage 5 metrics from the proposal (slide 16): Spearman's rank correlation with the
manual ranking, and inter-rater agreement.

Spearman: +1 = exactly the raters' order, 0 = unrelated, -1 = reversed.
"""
from itertools import combinations

from scipy.stats import spearmanr


def spearman_with_ranking(urgency, consensus_rank) -> float:
    """Urgency is high for urgent items and rank is low, so flip the sign of one."""
    return float(spearmanr(urgency, -consensus_rank).statistic)


def inter_rater_agreement(df, rank_columns) -> float:
    """
    Average Spearman between every two raters. Low = the raters themselves disagree,
    so no formula can match "the" ranking well.
    """
    pairs = [float(spearmanr(df[a], df[b]).statistic) for a, b in combinations(rank_columns, 2)]
    return sum(pairs) / len(pairs) if pairs else float("nan")


def level_accuracy(predicted, true) -> float:
    pairs = [(p, t) for p, t in zip(predicted, true) if t is not None]
    return sum(p == t for p, t in pairs) / len(pairs) if pairs else float("nan")
