"""
Stage 1 - Triage. Connects Stage 1A (classifier) and Stage 1B (simplifier).

Every report gets one of three decisions:
    accepted  -> a valid bug, passed on with its structured (JSON) form
    rejected  -> spam
    review    -> missing info, or the system is unsure (real bugs are never thrown away)

Flow:
    report --> [1A classifier] --spam--------------------------> rejected
                     |        --missing_info------------------> review
                     |        --unsure (low confidence)-------> review
                     v valid_bug
               [1B simplifier] --too vague / broken output----> review
                     |
                     v
                  accepted (+ structured report)

Run from the project folder:
    python stage1_triage.py "I saved, opened the map and it crashed to desktop"
    python stage1_triage.py --file my_reports.txt          (one report per line)
    python stage1_triage.py --classifier saved_models/transformer --backend claude "..."
"""
import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import config
from stage1a_classifier import load_classifier
from stage1b_simplifier import Simplifier, SimplifierError


@dataclass
class TriageResult:
    report: str
    decision: str                 # "accepted" | "rejected" | "review"
    reason: str                   # why, in plain words
    predicted_label: str          # what 1A said
    confidence: float             # how sure 1A was (0-1)
    structured: Optional[dict] = None   # 1B output, only for accepted reports


class Triage:
    def __init__(self, classifier, simplifier, confidence_threshold=config.CONFIDENCE_THRESHOLD):
        self.classifier = classifier
        self.simplifier = simplifier
        self.confidence_threshold = confidence_threshold

    def process(self, report: str) -> TriageResult:
        # ---- Stage 1A: what kind of report is this?
        probabilities = self.classifier.predict_proba([report])[0]
        best = probabilities.argmax()
        label, confidence = config.LABELS[best], float(probabilities[best])

        def result(decision, reason, structured=None):
            return TriageResult(report, decision, reason, label, round(confidence, 3), structured)

        if confidence < self.confidence_threshold:
            return result("review", f"classifier unsure (confidence {confidence:.2f})")
        if label == "spam":
            return result("rejected", "classified as spam")
        if label == "missing_info":
            return result("review", "classified as missing info")

        # ---- Stage 1B: a valid bug, so simplify it
        try:
            structured = self.simplifier.simplify(report)
        except SimplifierError as error:
            return result("review", f"simplifier failed: {error}")

        if structured.missing_info:
            return result("review", "simplifier could not tell what happened", structured.model_dump())
        return result("accepted", "valid bug", structured.model_dump())

    def process_many(self, reports):
        return [self.process(r) for r in reports]


def main():
    parser = argparse.ArgumentParser(description="Run Stage 1 triage on reports")
    parser.add_argument("reports", nargs="*", help="Report texts")
    parser.add_argument("--file", help="Text file with one report per line")
    parser.add_argument("--classifier", default=config.MODELS_DIR / "baseline",
                        help="Folder of a trained classifier")
    parser.add_argument("--backend", choices=["ollama", "claude", "openai"], default=config.LLM_BACKEND)
    parser.add_argument("--out", default=config.PROJECT_DIR / "results" / "triage_results.json",
                        help="Where to save the results (JSON file)")
    args = parser.parse_args()

    reports = list(args.reports)
    if args.file:
        with open(args.file, encoding="utf-8") as f:
            reports += [line.strip() for line in f if line.strip()]
    if not reports:
        parser.error("give at least one report, or --file")

    triage = Triage(load_classifier(args.classifier), Simplifier(backend=args.backend))
    results = [asdict(r) for r in triage.process_many(reports)]

    # Show in the terminal...
    for result in results:
        print(json.dumps(result, indent=2, ensure_ascii=False))

    # ...and save to a file (each run overwrites it; use --out for a different name).
    out_file = Path(args.out)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {len(results)} results to {out_file.resolve()}")


if __name__ == "__main__":
    main()
