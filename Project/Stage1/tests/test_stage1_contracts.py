import uuid
import unittest
from unittest.mock import patch

from pydantic import ValidationError
from jsonschema.exceptions import ValidationError as JsonSchemaValidationError

import config
from stage1_triage import Triage
from stage1b_simplifier.evaluate import score_one
from stage1b_simplifier.schema import StructuredReport
from stage1b_simplifier.simplifier import Simplifier


class FixedClassifier:
    def __init__(self, probabilities):
        self.probabilities = probabilities

    def predict_proba(self, texts):
        return [self.probabilities]


class FixedSimplifier:
    def __init__(self, structured=None, error=None):
        self.structured = structured
        self.error = error

    def simplify(self, report):
        if self.error:
            raise self.error
        return self.structured


class BadOutputClient:
    def complete(self, system_prompt, messages):
        return "not JSON"


class TriageContractTests(unittest.TestCase):
    def test_accepted_result_matches_package_contract_and_marks_unknown_fields(self):
        triage = Triage(
            FixedClassifier([0.9, 0.05, 0.05]),
            FixedSimplifier(StructuredReport(
                missing_info=False,
                steps=["Open the map"],
                what_happened="The game crashes",
                location=None,
                frequency="unknown",
            )),
        )

        result = triage.process("Open the map and the game crashes")
        self.assertEqual(result.status, "accepted")
        self.assertEqual(result.structured["unknown_fields"], ["location", "frequency"])
        self.assertEqual(result.confidence["kind"], "uncalibrated_score")

    def test_vague_report_is_review_not_rejected(self):
        triage = Triage(FixedClassifier([0.05, 0.05, 0.9]), FixedSimplifier())

        result = triage.process("Something is wrong")
        self.assertEqual(result.status, "review")
        self.assertEqual(result.predicted_class, "missing_info")
        self.assertEqual(result.reason_codes, ["insufficient_information"])

    def test_missing_eventual_problem_routes_to_review_even_if_llm_flag_is_false(self):
        triage = Triage(
            FixedClassifier([0.9, 0.05, 0.05]),
            FixedSimplifier(StructuredReport(
                missing_info=False,
                steps=[],
                what_happened=None,
                location=None,
                frequency="unknown",
            )),
        )

        result = triage.process("The report does not say what happened")
        self.assertEqual(result.status, "review")
        self.assertEqual(result.reason_codes, ["insufficient_information"])

    def test_low_confidence_spam_prediction_is_review_not_rejection(self):
        triage = Triage(
            FixedClassifier([0.3, 0.5, 0.2]),
            FixedSimplifier(),
            confidence_threshold=0.6,
        )

        result = triage.process("Possibly a bug, not sure")
        self.assertEqual(result.status, "review")
        self.assertEqual(result.predicted_class, "spam")
        self.assertEqual(result.reason_codes, ["low_confidence"])

    def test_score_equal_to_threshold_is_sent_to_review(self):
        triage = Triage(
            FixedClassifier([0.25, 0.5, 0.25]),
            FixedSimplifier(),
            confidence_threshold=0.5,
        )
        self.assertEqual(triage.process("Borderline prediction").status, "review")

    def test_malformed_llm_output_routes_to_review(self):
        with patch.object(config, "LLM_MAX_RETRIES", 0):
            simplifier = Simplifier(client=BadOutputClient())
            triage = Triage(FixedClassifier([0.9, 0.05, 0.05]), simplifier)

            result = triage.process("The map crashes")
        self.assertEqual(result.status, "review")
        self.assertEqual(result.reason_codes, ["invalid_output"])

    def test_extra_llm_fields_are_rejected(self):
        with self.assertRaises(ValidationError):
            StructuredReport.model_validate({
                "missing_info": False,
                "steps": [],
                "what_happened": "The game crashes",
                "location": None,
                "frequency": "unknown",
                "invented": "not allowed",
            })

    def test_simplifier_field_scores_include_missing_information_decision(self):
        prediction = {
            "missing_info": True,
            "steps": [],
            "what_happened": None,
            "location": None,
            "frequency": "unknown",
        }
        scores = score_one(prediction, prediction.copy())
        self.assertEqual(set(scores.values()), {1.0})

    def test_package_input_report_is_validated(self):
        triage = Triage(FixedClassifier([0.05, 0.05, 0.9]), FixedSimplifier())
        record = {
            "schema_version": "1.0.0",
            "report_id": str(uuid.uuid4()),
            "revision": 1,
            "source": {
                "system": "test",
                "native_id": "test-1",
                "received_at": "2026-01-01T00:00:00Z",
            },
            "text": "The game has problems",
        }

        result = triage.process_input(record)
        self.assertEqual(result.report_id, record["report_id"])
        with self.assertRaises(JsonSchemaValidationError):
            triage.process_input({**record, "extra": "not in the contract"})

    def test_invalid_classifier_probabilities_fail_explicitly(self):
        triage = Triage(FixedClassifier([0.2, 0.2, 0.2]), FixedSimplifier())
        with self.assertRaisesRegex(ValueError, "invalid class probabilities"):
            triage.process("A report")


if __name__ == "__main__":
    unittest.main()
