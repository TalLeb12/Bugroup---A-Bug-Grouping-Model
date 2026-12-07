"""
Stage 1 triage with output records validated against package 0's schema.

Run from the Stage1 folder:
    python stage1_triage.py "I saved, opened the map and it crashed"
"""
import argparse
import json
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from jsonschema import FormatChecker, validate

import config
from stage1a_classifier import load_classifier
from stage1b_simplifier import Simplifier, SimplifierError


def _read_schema(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


@dataclass
class TriageResult:
    schema_version: str
    triage_id: str
    report_id: str
    status: str
    predicted_class: str
    confidence: dict
    reason_codes: list[str]
    structured: Optional[dict]


class Triage:
    def __init__(self, classifier, simplifier, confidence_threshold=None):
        self.classifier = classifier
        self.simplifier = simplifier
        if confidence_threshold is None:
            confidence_threshold = getattr(
                classifier, "confidence_threshold", config.CONFIDENCE_THRESHOLD
            )
        if not 0 <= confidence_threshold <= 1:
            raise ValueError("confidence_threshold must be between 0 and 1")
        self.confidence_threshold = confidence_threshold
        self.output_schema = _read_schema(config.TRIAGE_RESULT_SCHEMA)
        self.input_schema = _read_schema(config.INPUT_REPORT_SCHEMA)

    def process_input(self, input_report: dict) -> TriageResult:
        """Validate a package 0 input-report record before triaging it."""
        validate(instance=input_report, schema=self.input_schema, format_checker=FormatChecker())
        return self.process(input_report["text"], report_id=input_report["report_id"])

    def process(self, report: str, report_id=None) -> TriageResult:
        if not isinstance(report, str) or not report.strip():
            raise ValueError("report must be a non-empty string")
        report_id = str(uuid.UUID(str(report_id))) if report_id else str(uuid.uuid4())
        probabilities = np.asarray(self.classifier.predict_proba([report]), dtype=float)
        if probabilities.shape != (1, len(config.LABELS)):
            raise ValueError(
                f"Classifier returned shape {probabilities.shape}; "
                f"expected (1, {len(config.LABELS)})"
            )
        scores = probabilities[0]
        if (not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any()
                or not np.isclose(scores.sum(), 1.0, atol=1e-5)):
            raise ValueError("Classifier returned invalid class probabilities")
        best = int(scores.argmax())
        label, confidence = config.LABELS[best], float(scores[best])

        def result(status, reason_codes, structured=None):
            output = TriageResult(
                schema_version="1.0.0",
                triage_id=str(uuid.uuid4()),
                report_id=report_id,
                status=status,
                predicted_class=label,
                confidence={"score": round(confidence, 6), "kind": "uncalibrated_score"},
                reason_codes=reason_codes,
                structured=structured,
            )
            validate(
                instance=asdict(output),
                schema=self.output_schema,
                format_checker=FormatChecker(),
            )
            return output

        if confidence <= self.confidence_threshold:
            return result("review", ["low_confidence"])
        if label == "spam":
            return result("rejected", [])
        if label == "missing_info":
            return result("review", ["insufficient_information"])

        try:
            simplified = self.simplifier.simplify(report)
        except SimplifierError:
            return result("review", ["invalid_output"])

        if simplified.missing_info or not simplified.what_happened:
            return result("review", ["insufficient_information"])

        structured = simplified.model_dump(exclude={"missing_info"})
        unknown_fields = []
        if not structured["what_happened"]:
            unknown_fields.append("what_happened")
        if not structured["steps"]:
            unknown_fields.append("steps")
        if not structured["location"]:
            unknown_fields.append("location")
        if structured["frequency"] == "unknown":
            unknown_fields.append("frequency")
        structured["unknown_fields"] = unknown_fields
        return result("accepted", [], structured)

    def process_many(self, reports):
        return [self.process(report) for report in reports]


def main():
    parser = argparse.ArgumentParser(description="Run Stage 1 triage on reports")
    parser.add_argument("reports", nargs="*", help="Report texts")
    parser.add_argument("--file", help="Text file with one report per line")
    parser.add_argument("--classifier", default=config.MODELS_DIR / "baseline",
                        help="Folder of a trained classifier")
    parser.add_argument("--backend", choices=["ollama", "claude", "openai"], default=config.LLM_BACKEND)
    parser.add_argument("--threshold", type=float, default=None,
                        help="Override the validation-selected model threshold")
    parser.add_argument("--out", default=config.PROJECT_DIR / "results" / "triage_results.json",
                        help="Where to save the results (JSON file)")
    args = parser.parse_args()

    reports = list(args.reports)
    if args.file:
        with open(args.file, encoding="utf-8") as file:
            reports += [line.strip() for line in file if line.strip()]
    if not reports:
        parser.error("give at least one report, or --file")

    triage = Triage(
        load_classifier(args.classifier),
        Simplifier(backend=args.backend),
        confidence_threshold=args.threshold,
    )
    results = [asdict(result) for result in triage.process_many(reports)]
    for result in results:
        print(json.dumps(result, indent=2, ensure_ascii=False))

    out_file = Path(args.out)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved {len(results)} results to {out_file.resolve()}")


if __name__ == "__main__":
    main()
