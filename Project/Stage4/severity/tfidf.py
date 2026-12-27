"""TF-IDF features + Logistic Regression: a fast trained model (no GPU), as in Stage 1A."""
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

import config
from .base import SeverityClassifier


class TfidfClassifier(SeverityClassifier):
    model_type = "tfidf"

    def __init__(self):
        self.pipeline = Pipeline([
            # Single words and word pairs ("crashed to", "level 3").
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, lowercase=True)),
            # class_weight="balanced" stops the model favouring the biggest class.
            # C=10 (weaker regularization) gives sharper probabilities on small data,
            # which the confidence threshold in triage depends on.
            ("logreg", LogisticRegression(C=10, max_iter=2000, class_weight="balanced")),
        ])

    def fit(self, texts, labels, val_texts=None, val_labels=None):
        # The baseline has nothing to tune on validation, so those are ignored.
        self.pipeline.fit(list(texts), list(labels))
        return self

    def predict_proba(self, texts):
        probs = self.pipeline.predict_proba(list(texts))
        # sklearn orders columns alphabetically; reorder to match config.LEVELS.
        order = [list(self.pipeline.classes_).index(label) for label in config.LEVELS]
        return probs[:, order]

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, folder / "pipeline.joblib")

    @classmethod
    def load(cls, folder):
        model = cls()
        model.pipeline = joblib.load(Path(folder) / "pipeline.joblib")
        return model
