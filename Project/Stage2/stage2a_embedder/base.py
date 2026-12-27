"""
The shared shape of every Stage 2A embedder.

Any embedder (baseline, transformer, or one you add later) must implement
`fit`, `encode`, `save` and `load`. The rest of the project only talks to this
interface, so models can be swapped without changing other code.
"""
from abc import ABC, abstractmethod

import numpy as np


class ReportEmbedder(ABC):
    # Written into the saved model folder so we know how to load it back.
    model_type: str = ""
    # Picked on validation by train.py and restored by load_embedder:
    cosine_threshold = None           # the cosine-only baseline merges at or above it
    candidate_min_similarity = None   # candidates below it are not sent to the LLM

    @abstractmethod
    def fit(self, texts, bug_ids, val_texts=None, val_bug_ids=None):
        """Learn from texts and their bug ids (same id = same bug)."""

    @abstractmethod
    def encode(self, texts) -> np.ndarray:
        """
        Return an array of shape (len(texts), dimensions), one row per text,
        each row of length 1, so cosine similarity is just a dot product.
        """

    @abstractmethod
    def save(self, folder):
        """Save everything needed to load the model again."""

    @classmethod
    @abstractmethod
    def load(cls, folder):
        """Load a model saved with `save`."""
