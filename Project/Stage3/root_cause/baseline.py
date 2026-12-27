"""
The baselines the classifier must beat. No LLM in either.

1. Nearest root cause: each bug goes to the catalog root cause whose description is
   closest (cosine on embeddings), or to Unknown if even the closest is below a
   threshold. The simplest classifier into the same list.
2. Plain clustering on the bugs' embeddings (the proposal's baseline, slide 14). It
   makes groups, not classes, so only the pairwise scores apply to it.
"""
import numpy as np
from sklearn.cluster import AgglomerativeClustering

from .classifier import bug_text
from .store import cause_text


def nearest_cause(embedder, bugs, catalog, threshold) -> list[set]:
    """One set per bug: {rc_id} of the closest root cause, or an empty set (Unknown)."""
    if not bugs:
        return []
    causes = np.asarray(embedder.encode([cause_text(c) for c in catalog]))
    similarity = np.asarray(embedder.encode([bug_text(b) for b in bugs])) @ causes.T
    best = similarity.argmax(axis=1)
    return [{catalog[j]["rc_id"]} if similarity[i, j] >= threshold else set() for i, j in enumerate(best)]


def cluster_bugs(embedder, bugs, distance) -> list[set]:
    """One set per bug with its cluster id (same shape as the classifier's output, for the pairwise metrics)."""
    if len(bugs) < 2:
        return [{0} for _ in bugs]
    vectors = embedder.encode([bug_text(b) for b in bugs])
    labels = AgglomerativeClustering(n_clusters=None, distance_threshold=distance,
                                     metric="cosine", linkage="average").fit_predict(vectors)
    return [{int(label)} for label in labels]
