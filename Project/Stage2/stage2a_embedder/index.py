"""
The vector index: every report's vector, labeled with the bug it belongs to.

Search is a plain dot product over all vectors (cosine, since vectors have
length 1). That is fast enough for tens of thousands of reports; for millions,
swap this class for FAISS without touching the rest of the code.
"""
import numpy as np


class BugIndex:
    def __init__(self, dimensions=None):
        self.vectors = None if dimensions is None else np.zeros((0, dimensions), dtype=np.float32)
        self.bug_ids = []

    def __len__(self):
        return len(self.bug_ids)

    def add(self, vector, bug_id):
        vector = np.asarray(vector, dtype=np.float32).reshape(1, -1)
        self.vectors = vector if self.vectors is None else np.vstack([self.vectors, vector])
        self.bug_ids.append(bug_id)

    def search(self, vector, k):
        """
        The k nearest *bugs* (not reports): [(bug_id, similarity), ...], most similar first.
        A bug's similarity is that of its closest report.
        """
        if not self.bug_ids:
            return []
        similarities = self.vectors @ np.asarray(vector, dtype=np.float32)
        best = {}
        for i in np.argsort(-similarities):
            bug_id = self.bug_ids[i]
            if bug_id not in best:
                best[bug_id] = float(similarities[i])
                if len(best) == k:
                    break
        return list(best.items())
