"""Find wording-based duplicate candidates in a collection of bug reports."""
import argparse
import json
import re
from pathlib import Path

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DEFAULT_THRESHOLD = 0.8
MIN_SYMPTOM_SIMILARITY = 0.6


def _new_vectorizer():
    return TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        lowercase=True,
        strip_accents="unicode",
    )


def _has_specific_symptom(text):
    words = set(re.findall(r"(?u)\b\w+\b", text.lower()))
    return len(words - ENGLISH_STOP_WORDS) >= 2


def _symptom_similarity(left, right):
    left_words = set(re.findall(r"(?u)\b\w+\b", left.lower()))
    right_words = set(re.findall(r"(?u)\b\w+\b", right.lower()))
    union = left_words | right_words
    if not union:
        return 0.0
    return len(left_words & right_words) / len(union)


def _structured_report(report, context):
    if not isinstance(report, dict):
        raise ValueError(f"{context} must be a JSON object")

    if "structured" in report:
        report = report["structured"]
        if not isinstance(report, dict):
            raise ValueError(f"{context}.structured must be a JSON object")

    what_happened = report.get("what_happened")
    if what_happened is not None and not isinstance(what_happened, str):
        raise ValueError(f"{context}.what_happened must be a string or null")

    steps = report.get("steps", [])
    if not isinstance(steps, list) or not all(isinstance(step, str) for step in steps):
        raise ValueError(f"{context}.steps must be a list of strings")

    location = report.get("location")
    if location is not None and not isinstance(location, str):
        raise ValueError(f"{context}.location must be a string or null")

    return what_happened, steps, location


def report_to_text(report, context):
    what_happened, steps, location = _structured_report(report, context)
    fields = []
    if what_happened:
        fields.append(f"what happened: {what_happened}")
    if steps:
        fields.append(f"steps: {' '.join(steps)}")
    if location:
        fields.append(f"location: {location}")
    return " ".join(fields)


class DuplicateChecker:
    """Rank existing reports by TF-IDF cosine similarity to a new report."""

    def __init__(self, reports):
        if not isinstance(reports, list):
            raise ValueError("The report collection must be a JSON array")

        self._collection_indices = []
        documents = []
        self._symptom_indices = []
        self._symptom_texts = []
        for index, report in enumerate(reports):
            text = report_to_text(report, f"reports[{index}]")
            if text:
                self._collection_indices.append(index)
                documents.append(text)

            what_happened, _, _ = _structured_report(report, f"reports[{index}]")
            symptom = what_happened or ""
            if _has_specific_symptom(symptom):
                self._symptom_indices.append(index)
                self._symptom_texts.append(symptom)

        self._vectorizer = None
        self._report_vectors = None
        if documents:
            self._vectorizer = _new_vectorizer()
            self._report_vectors = self._vectorizer.fit_transform(documents)

    def find_candidates(self, report, threshold=DEFAULT_THRESHOLD):
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        if self._vectorizer is None:
            return []

        text = report_to_text(report, "new report")
        if not text:
            return []

        what_happened, _, _ = _structured_report(report, "new report")
        symptom = what_happened or ""
        if not _has_specific_symptom(symptom) or not self._symptom_texts:
            return []

        query_vector = self._vectorizer.transform([text])
        scores = cosine_similarity(query_vector, self._report_vectors)[0]
        symptom_scores_by_index = {
            index: _symptom_similarity(symptom, existing_symptom)
            for index, existing_symptom in zip(
                self._symptom_indices, self._symptom_texts
            )
        }

        matches = [
            {
                "collection_index": self._collection_indices[index],
                "similarity": round(float(score), 4),
                "symptom_similarity": round(
                    symptom_scores_by_index.get(self._collection_indices[index], 0.0),
                    4,
                ),
            }
            for index, score in enumerate(scores)
            if score >= threshold
            and symptom_scores_by_index.get(
                self._collection_indices[index], 0.0
            ) >= MIN_SYMPTOM_SIMILARITY
        ]
        return sorted(matches, key=lambda match: match["similarity"], reverse=True)


def _read_json(path):
    with Path(path).open(encoding="utf-8") as file:
        return json.load(file)


def main():
    parser = argparse.ArgumentParser(
        description="Find wording-based duplicate candidates for a structured bug report."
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
    args = parser.parse_args()

    checker = DuplicateChecker(_read_json(args.collection))
    matches = checker.find_candidates(_read_json(args.new), args.threshold)
    print(json.dumps({
        "threshold": args.threshold,
        "is_duplicate_candidate": bool(matches),
        "matches": matches,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
