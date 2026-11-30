import unittest

import numpy as np

from embedding_checker import EmbeddingDuplicateChecker


class FakeEmbeddingModel:
    def encode(self, texts, **_kwargs):
        vectors = {
            "what happened: game crashes when opening the map": [1.0, 0.0],
            "what happened: opening the map crashes the game": [0.98, 0.2],
            "what happened: character falls through the floor": [0.0, 1.0],
        }
        return np.asarray([vectors[text.lower()] for text in texts], dtype=np.float32)


class EmbeddingDuplicateCheckerTests(unittest.TestCase):
    def test_similar_report_is_ranked_and_returned(self):
        checker = EmbeddingDuplicateChecker(
            [{"what_happened": "Game crashes when opening the map"}],
            model=FakeEmbeddingModel(),
        )

        matches = checker.find_candidates({
            "what_happened": "Opening the map crashes the game",
        }, threshold=0.9)

        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0]["collection_index"], 0)
        self.assertGreater(matches[0]["similarity"], 0.9)

    def test_unrelated_report_is_not_returned_at_threshold(self):
        checker = EmbeddingDuplicateChecker(
            [{"what_happened": "Game crashes when opening the map"}],
            model=FakeEmbeddingModel(),
        )

        matches = checker.find_candidates({
            "what_happened": "Character falls through the floor",
        }, threshold=0.9)

        self.assertEqual(matches, [])

    def test_rank_reports_returns_all_scores_in_descending_order(self):
        checker = EmbeddingDuplicateChecker(
            [
                {"what_happened": "Game crashes when opening the map"},
                {"what_happened": "Character falls through the floor"},
            ],
            model=FakeEmbeddingModel(),
        )

        matches = checker.rank_reports({
            "what_happened": "Opening the map crashes the game",
        })

        self.assertEqual([match["collection_index"] for match in matches], [0, 1])
        self.assertGreater(matches[0]["similarity"], matches[1]["similarity"])

    def test_empty_collection_does_not_load_model(self):
        checker = EmbeddingDuplicateChecker([])

        self.assertEqual(
            checker.find_candidates({"what_happened": "Game crashes"}),
            [],
        )

    def test_threshold_outside_similarity_range_is_rejected(self):
        checker = EmbeddingDuplicateChecker([], model=FakeEmbeddingModel())

        with self.assertRaises(ValueError):
            checker.find_candidates({"what_happened": "Game crashes"}, 1.1)


if __name__ == "__main__":
    unittest.main()
