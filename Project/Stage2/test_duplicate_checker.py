import unittest

from duplicate_checker import DuplicateChecker


class DuplicateCheckerTests(unittest.TestCase):
    def test_similar_wording_is_returned_as_a_candidate(self):
        checker = DuplicateChecker([
            {
                "what_happened": "The game crashes when opening the map",
                "steps": ["Save the game", "Open the map"],
                "location": "Map screen",
            }
        ])

        matches = checker.find_candidates({
            "what_happened": "The game crashes when opening the map",
            "steps": ["Save the game", "Open the map"],
            "location": "Map screen",
        })

        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0]["collection_index"], 0)
        self.assertEqual(matches[0]["similarity"], 1.0)

    def test_different_symptom_is_not_returned_at_default_threshold(self):
        checker = DuplicateChecker([
            {
                "what_happened": "The game crashes when opening the map",
                "steps": ["Save the game", "Open the map"],
                "location": "Map screen",
            }
        ])

        matches = checker.find_candidates({
            "what_happened": "The character falls through the floor",
            "steps": ["Walk near the bridge"],
            "location": "Swamp",
        })

        self.assertEqual(matches, [])

    def test_empty_collection_returns_no_candidates(self):
        checker = DuplicateChecker([])

        self.assertEqual(
            checker.find_candidates({"what_happened": "Game crashes"}),
            [],
        )

    def test_triage_result_with_structured_field_is_supported(self):
        checker = DuplicateChecker([
            {
                "structured": {
                    "what_happened": "The game freezes",
                    "steps": ["Open the shop"],
                    "location": "Shop",
                }
            }
        ])

        matches = checker.find_candidates({
            "structured": {
                "what_happened": "The game freezes",
                "steps": ["Open the shop"],
                "location": "Shop",
            }
        })

        self.assertEqual(matches[0]["similarity"], 1.0)

    def test_vague_problem_cannot_match_from_steps_and_location_alone(self):
        checker = DuplicateChecker([
            {
                "what_happened": "The game",
                "steps": ["Save the game", "Open the map"],
                "location": "Map screen",
            }
        ])

        matches = checker.find_candidates({
            "what_happened": "Opening the map crashes the game",
            "steps": ["Save the game", "Open the map"],
            "location": "Map screen",
        })

        self.assertEqual(matches, [])

    def test_similar_problem_wording_is_still_returned(self):
        checker = DuplicateChecker([
            {
                "what_happened": "The game crashes when opening the map",
                "steps": ["Save the game", "Open the map"],
                "location": "Map screen",
            }
        ])

        matches = checker.find_candidates({
            "what_happened": "Opening the map crashes the game",
            "steps": ["Save the game", "Open the map"],
            "location": "Map screen",
        })

        self.assertEqual(len(matches), 1)
        self.assertGreaterEqual(matches[0]["symptom_similarity"], 0.6)

    def test_similar_problem_match_does_not_depend_on_other_collection_items(self):
        matching_report = {
            "what_happened": "The game crashes when opening the map",
            "steps": ["Save the game", "Open the map"],
            "location": "Map screen",
        }
        unrelated_reports = [
            {
                "what_happened": "The map screen shows blank tiles after opening the game",
                "steps": ["Open the game", "Open the map"],
                "location": "Map screen",
            },
            {
                "what_happened": "Sound disappears after the boss cutscene",
                "steps": ["Play level 3", "Watch the boss cutscene"],
                "location": "Level 3",
            },
        ]
        checker = DuplicateChecker([matching_report] + unrelated_reports)

        matches = checker.find_candidates({
            "what_happened": "Opening the map crashes the game",
            "steps": ["Save the game", "Open the map"],
            "location": "Map screen",
        })

        self.assertEqual([match["collection_index"] for match in matches], [0])

    def test_threshold_outside_similarity_range_is_rejected(self):
        checker = DuplicateChecker([])

        with self.assertRaises(ValueError):
            checker.find_candidates({"what_happened": "Game crashes"}, 1.1)


if __name__ == "__main__":
    unittest.main()
