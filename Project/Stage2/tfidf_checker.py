"""Find wording-based duplicate candidates with the historical TF-IDF baseline."""
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from report_utils import report_to_text

DEFAULT_THRESHOLD = 0.8
MIN_SYMPTOM_SIMILARITY = 0.6


def _new_vectorizer():
    return TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        lowercase=True,
        strip_accents="unicode",
    )


def _words(text):
    return set(re.findall(r"(?u)\b\w+\b", text.lower()))


def _has_specific_symptom(text):
    return len(_words(text) - ENGLISH_STOP_WORDS) >= 2


def _symptom(report):
    if not isinstance(report, dict):
        raise ValueError("report must be a JSON object")
    structured = report.get("structured", report)
    if not isinstance(structured, dict):
        raise ValueError("report.structured must be a JSON object")
    return structured.get("what_happened") or ""


def _symptom_similarity(left, right):
    left_words = _words(left)
    right_words = _words(right)
    union = left_words | right_words
    return len(left_words & right_words) / len(union) if union else 0.0


class TfidfDuplicateChecker:
    """Rank reports by TF-IDF cosine similarity, preserving the old filters."""

    def __init__(self, reports):
        if not isinstance(reports, list):
            raise ValueError("The report collection must be a JSON array")

        self._collection_indices = []
        documents = []
        self._symptom_by_index = {}
        for index, report in enumerate(reports):
            text = report_to_text(report, f"reports[{index}]")
            if text:
                self._collection_indices.append(index)
                documents.append(text)
            symptom = _symptom(report)
            self._symptom_by_index[index] = symptom

        self._vectorizer = None
        self._report_vectors = None
        if documents:
            self._vectorizer = _new_vectorizer()
            self._report_vectors = self._vectorizer.fit_transform(documents)

    def rank_reports(self, report):
        if self._vectorizer is None:
            return []
        text = report_to_text(report, "new report")
        if not text:
            return []
        scores = cosine_similarity(
            self._vectorizer.transform([text]), self._report_vectors
        )[0]
        symptom = _symptom(report)
        return sorted(
            [
                {
                    "collection_index": report_index,
                    "similarity": round(float(score), 4),
                    "symptom_similarity": round(
                        _symptom_similarity(symptom, self._symptom_by_index[report_index]),
                        4,
                    ),
                }
                for report_index, score in zip(self._collection_indices, scores)
            ],
            key=lambda match: match["similarity"],
            reverse=True,
        )

    def retrieve_candidates(self, report, k, threshold=0.0):
        if k < 1:
            raise ValueError("k must be at least 1")
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        symptom = _symptom(report)
        if not _has_specific_symptom(symptom):
            return []
        return [
            match
            for match in self.rank_reports(report)
            if match["similarity"] >= threshold
            and match["symptom_similarity"] >= MIN_SYMPTOM_SIMILARITY
        ][:k]

    def find_candidates(self, report, threshold=DEFAULT_THRESHOLD):
        return self.retrieve_candidates(report, k=max(1, len(self._collection_indices)),
                                        threshold=threshold)
