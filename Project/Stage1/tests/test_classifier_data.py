import tempfile
import unittest
from pathlib import Path

import pandas as pd

from stage1a_classifier.data import load_reports, split_reports
from stage1a_classifier.metrics import tune_threshold


class GroupedSplitTests(unittest.TestCase):
    def _dataset(self, path):
        rows = []
        labels = ["valid_bug", "spam", "missing_info"]
        for index in range(36):
            rows.append({
                "text": f"report {index}",
                "label": labels[index % len(labels)],
                "group_id": f"rewrite-set-{index // 2}",
            })
        pd.DataFrame(rows).to_csv(path, index=False)

    def test_related_rows_stay_together_and_manifest_locks_assignments(self):
        with tempfile.TemporaryDirectory() as temporary:
            csv_path = Path(temporary) / "pilot.csv"
            manifest_path = Path(temporary) / "splits.json"
            self._dataset(csv_path)
            reports = load_reports(csv_path, dataset_version="pilot-v1")

            first = split_reports(reports, manifest_path, dataset_version="pilot-v1")
            second = split_reports(reports, manifest_path, dataset_version="pilot-v1")
            self.assertEqual(first[3], second[3])

            assignments = {}
            for split_name, frame in zip(("train", "validation", "test"), first[:3]):
                for group_id in frame["group_id"]:
                    self.assertEqual(assignments.get(group_id, split_name), split_name)
                    assignments[group_id] = split_name
            self.assertEqual(len(assignments), 18)
            self.assertTrue(manifest_path.exists())

    def test_changed_dataset_version_cannot_reuse_locked_manifest(self):
        with tempfile.TemporaryDirectory() as temporary:
            csv_path = Path(temporary) / "pilot.csv"
            manifest_path = Path(temporary) / "splits.json"
            self._dataset(csv_path)
            split_reports(load_reports(csv_path, "pilot-v1"), manifest_path, "pilot-v1")

            with self.assertRaisesRegex(ValueError, "locked to dataset"):
                split_reports(load_reports(csv_path, "pilot-v2"), manifest_path, "pilot-v2")

    def test_input_csv_rejects_empty_text_and_unknown_labels(self):
        with tempfile.TemporaryDirectory() as temporary:
            csv_path = Path(temporary) / "invalid.csv"
            pd.DataFrame([{"text": "", "label": "spam"}]).to_csv(csv_path, index=False)
            with self.assertRaisesRegex(ValueError, "Empty report text"):
                load_reports(csv_path)

            pd.DataFrame([{"text": "A report", "label": "uncertain"}]).to_csv(csv_path, index=False)
            with self.assertRaisesRegex(ValueError, "Unknown labels"):
                load_reports(csv_path)

    def test_input_csv_requires_all_classifier_labels(self):
        with tempfile.TemporaryDirectory() as temporary:
            csv_path = Path(temporary) / "incomplete.csv"
            pd.DataFrame([
                {"text": "A valid report", "label": "valid_bug"},
                {"text": "An ad", "label": "spam"},
            ]).to_csv(csv_path, index=False)
            with self.assertRaisesRegex(ValueError, "missing required labels"):
                load_reports(csv_path)

    def test_threshold_uses_validation_spam_precision_and_reports_review_rate(self):
        labels = ["spam", "valid_bug", "valid_bug", "missing_info"]
        probabilities = [
            [0.05, 0.90, 0.05],
            [0.70, 0.20, 0.10],
            [0.40, 0.35, 0.25],
            [0.05, 0.05, 0.90],
        ]
        result, target_met = tune_threshold(labels, probabilities, spam_precision_target=0.95)
        self.assertTrue(target_met)
        self.assertGreaterEqual(result["spam_precision"], 0.95)
        self.assertGreater(result["review_rate"], 0)

    def test_unreachable_precision_target_uses_valid_all_review_threshold(self):
        result, target_met = tune_threshold(
            ["valid_bug"], [[0.0, 1.0, 0.0]], spam_precision_target=0.95
        )
        self.assertFalse(target_met)
        self.assertEqual(result["threshold"], 1.0)
        self.assertEqual(result["review_rate"], 1.0)
        self.assertEqual(result["spam_rejections"], 0)


if __name__ == "__main__":
    unittest.main()
