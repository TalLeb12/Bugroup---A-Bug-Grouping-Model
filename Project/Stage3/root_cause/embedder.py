"""
Turning text into vectors, to find which root causes in the catalog a bug is
close to, and for the clustering baseline.

    "bge"   BGE-M3 as downloaded (proposal, slide 19). Needs a download, works best.
    "tfidf" shared words only. No download, no GPU; learns its vocabulary from
            the train part of the chosen game's synthetic data.

Both return rows of length 1, so cosine similarity is just a dot product.
"""
from pathlib import Path

import joblib
import numpy as np

import config


class TfidfEmbedder:
    kind = "tfidf"

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, lowercase=True)

    def fit(self, texts):
        self.vectorizer.fit(list(texts))
        return self

    def encode(self, texts):
        return self.vectorizer.transform(list(texts)).toarray().astype(np.float32)

    def save(self, folder):
        joblib.dump(self.vectorizer, Path(folder) / "tfidf.joblib")

    @classmethod
    def load(cls, folder):
        embedder = cls()
        embedder.vectorizer = joblib.load(Path(folder) / "tfidf.joblib")
        return embedder


class BgeEmbedder:
    kind = "bge"

    def __init__(self, model_name=config.EMBEDDING_NAME):
        import torch
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name, device="cuda" if torch.cuda.is_available() else "cpu")

    def fit(self, texts):
        return self   # used as downloaded; nothing to learn

    def encode(self, texts):
        return self.model.encode(list(texts), normalize_embeddings=True, convert_to_numpy=True,
                                 show_progress_bar=False).astype(np.float32)

    def save(self, folder):
        pass          # downloaded again by name

    @classmethod
    def load(cls, folder):
        return cls()


EMBEDDERS = {"tfidf": TfidfEmbedder, "bge": BgeEmbedder}


def create_embedder(kind=config.EMBEDDER):
    if kind not in EMBEDDERS:
        raise ValueError(f"Unknown embedder {kind!r}. Choose from {list(EMBEDDERS)}")
    return EMBEDDERS[kind]()


def load_embedder(kind, folder):
    return EMBEDDERS[kind].load(folder)
