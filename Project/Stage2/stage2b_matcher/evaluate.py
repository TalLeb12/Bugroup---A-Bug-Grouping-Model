"""
Evaluate the matcher against hand-labeled report pairs (data/matcher_gold.jsonl).

Run from the project folder:
    python -m stage2b_matcher.evaluate --backend ollama
    python -m stage2b_matcher.evaluate --backend claude
    python -m stage2b_matcher.evaluate --backend claude --no-abstain     (must answer same / different)
    python -m stage2b_matcher.evaluate --backend openai --model gpt-4o

Metrics (from the proposal):
  - JSON validity: share of pairs where the model returned valid JSON
  - Precision / Recall / F1 for "same": did it merge the right pairs? ("unsure" counts as not merged)
  - Abstain rate: how often it answered "unsure", and on which kind of pair
  - Wrong merges on ambiguous pairs: a general report merged with a specific one (should be 0)
"""
import argparse
import json

import config
from stage2a_embedder.metrics import precision_recall_f1
from .matcher import Matcher, MatcherError


def main():
    parser = argparse.ArgumentParser(description="Evaluate the Stage 2B matcher")
    parser.add_argument("--backend", choices=["ollama", "claude", "openai"], default=config.LLM_BACKEND)
    parser.add_argument("--model", default=None, help="Override the model name from config.py")
    parser.add_argument("--no-abstain", action="store_true", help="Do not allow the 'unsure' answer")
    args = parser.parse_args()

    gold = [json.loads(line) for line in config.MATCHER_GOLD.read_text(encoding="utf-8").splitlines() if line.strip()]
    matcher = Matcher(backend=args.backend, model=args.model, allow_unsure=not args.no_abstain)

    results = []
    for item in gold:
        try:
            answer = matcher.compare(item["report_b"], [item["report_a"]], 1)
            predicted, reason = answer.decision, answer.reason
        except MatcherError as error:
            predicted, reason = None, str(error)
        results.append({**item, "predicted": predicted, "reason": reason})
        print({"same": "=", "different": ".", "unsure": "?", None: "x"}[predicted], end="", flush=True)

    # ---- summary
    valid = [r for r in results if r["predicted"]]
    tp = sum(r["label"] == "same" and r["predicted"] == "same" for r in valid)
    fp = sum(r["label"] != "same" and r["predicted"] == "same" for r in valid)
    fn = sum(r["label"] == "same" and r["predicted"] != "same" for r in valid)
    scores = precision_recall_f1(tp, fp, fn)

    version = "no abstain" if args.no_abstain else "with abstain"
    print(f"\n\n=== Matcher: {args.backend} ({args.model or config.LLM_MODELS[args.backend]}), {version} ===")
    print(f"JSON validity: {len(valid)}/{len(gold)} = {len(valid) / len(gold):.2%}")
    print(f"Precision {scores['precision']:.3f} | Recall {scores['recall']:.3f} | F1 {scores['f1']:.3f}"
          f"   (positive = 'same')")

    for kind, keep in [("same pairs", lambda r: r["label"] == "same"),
                       ("different pairs", lambda r: r["label"] == "different" and "ambiguous" not in r["note"]),
                       ("ambiguous pairs", lambda r: "ambiguous" in r["note"])]:
        group = [r for r in valid if keep(r)]
        if group:
            counts = {d: sum(r["predicted"] == d for r in group) for d in ["same", "different", "unsure"]}
            print(f"  {kind:<16} ({len(group):>2}): " + ", ".join(f"{d} {n}" for d, n in counts.items()))

    wrong_ambiguous = sum("ambiguous" in r["note"] and r["predicted"] == "same" for r in valid)
    print(f"Wrong merges on ambiguous pairs: {wrong_ambiguous}  (should be 0)")

    # ---- save, to read the reasons of the mistakes
    out_dir = config.RESULTS_DIR
    out_dir.mkdir(exist_ok=True)
    out_file = out_dir / f"matcher_{args.backend}{'_no_abstain' if args.no_abstain else ''}.jsonl"
    out_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in results), encoding="utf-8")
    print(f"\nAll answers saved to {out_file} - read the mistakes and their reasons.")


if __name__ == "__main__":
    main()
