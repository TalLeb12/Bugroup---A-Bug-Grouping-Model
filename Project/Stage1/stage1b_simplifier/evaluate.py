"""
Evaluate the simplifier against hand-written answers (data/simplifier_gold.jsonl).

Run from the project folder:
    python -m stage1b_simplifier.evaluate --backend ollama
    python -m stage1b_simplifier.evaluate --backend claude
    python -m stage1b_simplifier.evaluate --backend openai --model gpt-4o

Metrics (from the proposal):
  - JSON validity: share of reports where the model returned valid JSON
  - Field accuracy: per field, how close the output is to the gold answer
  - Faithfulness: checked by hand -> outputs are saved to results/ for you to read
"""
import argparse
import json
import re

import config
from .simplifier import Simplifier, SimplifierError


def word_overlap_f1(predicted, expected) -> float:
    """
    Fuzzy match for free-text fields: F1 over shared words.
    "Game crashed to desktop" vs "Game crashes to desktop" -> 0.75.
    Both empty counts as a perfect match.
    """
    pred_words = set(re.findall(r"\w+", (predicted or "").lower()))
    gold_words = set(re.findall(r"\w+", (expected or "").lower()))
    if not pred_words and not gold_words:
        return 1.0
    if not pred_words or not gold_words:
        return 0.0
    common = len(pred_words & gold_words)
    if common == 0:
        return 0.0
    precision, recall = common / len(pred_words), common / len(gold_words)
    return 2 * precision * recall / (precision + recall)


def score_one(predicted: dict, expected: dict) -> dict:
    return {
        "missing_info": float(predicted["missing_info"] == expected["missing_info"]),
        "frequency": float(predicted["frequency"] == expected["frequency"]),
        "what_happened": word_overlap_f1(predicted["what_happened"], expected["what_happened"]),
        "location": word_overlap_f1(predicted["location"], expected["location"]),
        "steps": word_overlap_f1(" ".join(predicted["steps"]), " ".join(expected["steps"])),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate the Stage 1B simplifier")
    parser.add_argument("--backend", choices=["ollama", "claude", "openai"], default=config.LLM_BACKEND)
    parser.add_argument("--model", default=None, help="Override the model name from config.py")
    parser.add_argument(
        "--faithfulness-annotations", default=None,
        help='JSONL with {"report": "...", "faithfulness": "supported|unsupported|uncertain"}',
    )
    args = parser.parse_args()

    gold = [json.loads(line) for line in config.SIMPLIFIER_GOLD.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    if not gold:
        raise ValueError(f"No simplifier gold cases found in {config.SIMPLIFIER_GOLD}")
    simplifier = Simplifier(backend=args.backend, model=args.model)

    annotations = {}
    if args.faithfulness_annotations:
        with open(args.faithfulness_annotations, encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                annotation = json.loads(line)
                if annotation.get("faithfulness") not in {"supported", "unsupported", "uncertain"}:
                    raise ValueError(f"Invalid faithfulness annotation at line {line_number}")
                annotations[annotation["report"]] = annotation["faithfulness"]

    results, valid_count = [], 0
    for item in gold:
        try:
            predicted = simplifier.simplify(item["report"]).model_dump()
            valid_count += 1
            scores = score_one(predicted, item["expected"])
        except SimplifierError as error:
            predicted, scores = {"error": str(error)}, None
        results.append({
            "report": item["report"],
            "expected": item["expected"],
            "predicted": predicted,
            "scores": scores,
            "faithfulness": annotations.get(item["report"], "pending_manual_review"),
        })
        print("." if scores else "x", end="", flush=True)

    # ---- summary
    scored = [r["scores"] for r in results if r["scores"]]
    print(f"\n\n=== Simplifier: {args.backend} ({args.model or config.LLM_MODELS[args.backend]}) ===")
    print(f"JSON validity: {valid_count}/{len(gold)} = {valid_count / len(gold):.2%}")
    if scored:
        print("Field accuracy (average over valid outputs):")
        for field in scored[0]:
            print(f"  {field:<14} {sum(s[field] for s in scored) / len(scored):.3f}")
        print(f"Missing-information decision accuracy: "
              f"{sum(s['missing_info'] for s in scored) / len(scored):.3f}")

    adjudicated = [
        result["faithfulness"] for result in results
        if result["faithfulness"] in {"supported", "unsupported", "uncertain"}
    ]
    if adjudicated:
        supported = adjudicated.count("supported")
        unsupported = adjudicated.count("unsupported")
        print(f"Faithfulness annotations: {len(adjudicated)}/{len(results)}")
        print(f"Supported fields/outputs: {supported}/{len(adjudicated)} "
              f"({supported / len(adjudicated):.2%})")
        print(f"Unsupported fields/outputs: {unsupported}/{len(adjudicated)} "
              f"({unsupported / len(adjudicated):.2%})")
        print(f"Uncertain: {adjudicated.count('uncertain')}")
    else:
        print("Faithfulness: not scored; manually annotate outputs and rerun with "
              "--faithfulness-annotations.")

    # ---- save for the manual faithfulness check
    out_dir = config.PROJECT_DIR / "results"
    out_dir.mkdir(exist_ok=True)
    out_file = out_dir / f"simplifier_{args.backend}.jsonl"
    out_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in results))
    print(f"\nAll outputs saved to {out_file} - read a sample to check faithfulness.")


if __name__ == "__main__":
    main()
