"""Find semantically similar structured bug reports with local embeddings."""
import argparse
import importlib
import json
from pathlib import Path

import numpy as np

from report_utils import report_to_text

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_THRESHOLD = 0.7


class EmbeddingDuplicateChecker:
    """Rank reports by cosine similarity using a pretrained local model."""

    def __init__(self, reports, model_name=DEFAULT_MODEL, model=None, device=None):
        if not isinstance(reports, list):
            raise ValueError("The report collection must be a JSON array")

        self._collection_indices = []
        self._texts = []
        for index, report in enumerate(reports):
            text = report_to_text(report, f"reports[{index}]")
            if text:
                self._collection_indices.append(index)
                self._texts.append(text)

        self._model = model
        self._report_vectors = None
        if self._texts:
            if self._model is None:
                try:
                    SentenceTransformer = importlib.import_module(
                        "sentence_transformers"
                    ).SentenceTransformer
                except ImportError as error:
                    raise RuntimeError(
                        "Embedding support is not installed. Run "
                        "'python -m pip install -r requirements.txt' from Project\\Stage2."
                    ) from error
                self._model = SentenceTransformer(model_name, device=device)
            self._report_vectors = self._encode(self._texts)

    def _encode(self, texts):
        vectors = self._model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def rank_reports(self, report):
        if self._model is None or self._report_vectors is None:
            return []

        text = report_to_text(report, "new report")
        if not text:
            return []

        query_vector = self._encode([text])[0]
        scores = self._report_vectors @ query_vector
        matches = [
            {
                "collection_index": self._collection_indices[index],
                "similarity": round(float(score), 4),
            }
            for index, score in enumerate(scores)
        ]
        return sorted(matches, key=lambda match: match["similarity"], reverse=True)

    def find_candidates(self, report, threshold=DEFAULT_THRESHOLD):
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        return [
            match
            for match in self.rank_reports(report)
            if match["similarity"] >= threshold
        ]

    def retrieve_candidates(self, report, k, threshold=0.0):
        if k < 1:
            raise ValueError("k must be at least 1")
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        return [
            match
            for match in self.rank_reports(report)
            if match["similarity"] >= threshold
        ][:k]


def _read_json(path):
    with Path(path).open(encoding="utf-8") as file:
        return json.load(file)


def main():
    parser = argparse.ArgumentParser(
        description="Find semantically similar reports with a local embedding model."
    )
    parser.add_argument("--new", required=True, help="JSON file for the new report")
    parser.add_argument(
        "--collection",
        required=True,
        help="JSON file containing an array of existing structured reports",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=f"Minimum cosine similarity (default: {DEFAULT_THRESHOLD})",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Sentence-Transformers model name or local model folder (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default=None,
        help="Inference device (default: automatic selection)",
    )
    args = parser.parse_args()

    checker = EmbeddingDuplicateChecker(
        _read_json(args.collection),
        model_name=args.model,
        device=args.device,
    )
    matches = checker.find_candidates(_read_json(args.new), args.threshold)
    print(json.dumps({
        "model": args.model,
        "threshold": args.threshold,
        "is_duplicate_candidate": bool(matches),
        "matches": matches,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
