import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evaluate_matching import _metrics, _read_groups, _select


class EvaluateMatchingTests(unittest.TestCase):
    def test_metrics_keep_abstentions_out_of_negative_counts(self):
        result = _metrics([
            ("duplicate", "merge"),
            ("not_duplicate", "merge"),
            ("duplicate", "abstain"),
            ("not_duplicate", "do_not_merge"),
            ("unknown", "merge"),
        ])

        self.assertEqual(result["true_positive"], 1)
        self.assertEqual(result["false_positive"], 1)
        self.assertEqual(result["false_negative"], 1)
        self.assertEqual(result["true_negative"], 1)
        self.assertEqual(result["abstentions"], 1)
        self.assertEqual(result["coverage"], 0.75)
        self.assertEqual(result["precision"], 0.5)
        self.assertEqual(result["recall"], 0.5)

    def test_reader_rejects_report_leakage_across_splits(self):
        groups = [
            {
                "query_id": "validation-query",
                "query_report_id": "shared-report",
                "split": "validation",
                "dataset_type": "pilot",
                "report_a": {},
                "candidates": [],
            },
            {
                "query_id": "test-query",
                "query_report_id": "shared-report",
                "split": "test",
                "dataset_type": "pilot",
                "report_a": {},
                "candidates": [],
            },
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "groups.jsonl"
            path.write_text(
                "\n".join(json.dumps(group) for group in groups),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "multiple splits"):
                _read_groups(path)

    def test_parameter_selection_uses_validation_only_and_prefers_precision(self):
        validation = [{"split": "validation"}]
        with patch("evaluate_matching._evaluate") as evaluate:
            evaluate.side_effect = lambda received, threshold, k, *_args, **_kwargs: {
                "precision": threshold,
                "recall": 1.0,
                "f1": 0.5,
            }
            selected = _select(
                validation, [0.4, 0.8], [1], "embedding", "model", None, None
            )

        self.assertEqual(selected["threshold"], 0.8)
        self.assertTrue(all(call.args[0] is validation for call in evaluate.call_args_list))


if __name__ == "__main__":
    unittest.main()
