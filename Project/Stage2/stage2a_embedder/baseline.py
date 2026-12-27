"""
Baseline: TF-IDF vectors. Counts shared words, knows nothing about meaning
("crashed" and "closes to desktop" look unrelated). Fast, no GPU, no download.
"""
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer

from .base import ReportEmbedder


class BaselineEmbedder(ReportEmbedder):
    model_type = "baseline"

    def __init__(self):
        # Single words and word pairs ("level 3", "to desktop"). Rows come out
        # with length 1, so a dot product is the cosine similarity.
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, lowercase=True)

    def fit(self, texts, bug_ids, val_texts=None, val_bug_ids=None):
        # Only learns the vocabulary; bug ids and validation are not used.
        self.vectorizer.fit(list(texts))
        return self

    def encode(self, texts):
        return self.vectorizer.transform(list(texts)).toarray()

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.vectorizer, folder / "vectorizer.joblib")

    @classmethod
    def load(cls, folder):
        model = cls()
        model.vectorizer = joblib.load(Path(folder) / "vectorizer.joblib")
        return model
