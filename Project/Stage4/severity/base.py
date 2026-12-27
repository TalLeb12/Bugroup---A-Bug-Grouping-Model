"""
The shared shape of every Stage 4 severity classifier.

Any classifier (rules, tfidf, transformer, or one you add later) must implement
`fit`, `predict_proba`, `save` and `load`. The rest of the project only talks
to this interface, so models can be swapped without changing other code.
"""
from abc import ABC, abstractmethod

import numpy as np

import config


class SeverityClassifier(ABC):
    # Written into the saved model folder so we know how to load it back.
    model_type: str = ""

    @abstractmethod
    def fit(self, texts, labels, val_texts=None, val_labels=None):
        """Train on lists of texts and label strings."""

    @abstractmethod
    def predict_proba(self, texts) -> np.ndarray:
        """
        Return an array of shape (len(texts), len(config.LEVELS)).
        Column i is the probability of config.LEVELS[i].
        """

    @abstractmethod
    def save(self, folder):
        """Save everything needed to load the model again."""

    @classmethod
    @abstractmethod
    def load(cls, folder):
        """Load a model saved with `save`."""

    def predict(self, texts) -> list[str]:
        """Most likely label for each text."""
        probs = self.predict_proba(texts)
        return [config.LEVELS[i] for i in probs.argmax(axis=1)]
