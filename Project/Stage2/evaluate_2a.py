"""
Stage 2 end to end: the comparison from the proposal, on the test bugs.

    cosine only  ->  Embedding + LLM  ->  + Abstain

Each method merges the same test reports (in the same shuffled order, starting
from an empty store), and the result is scored against the true bug groups with
pairwise Precision, Recall and F1. Precision matters most: a wrong merge hides a real bug.

Run from the project folder (train the embedder first):
    python evaluate_merging.py --embedder saved_models/baseline --methods cosine
    python evaluate_merging.py --embedder saved_models/transformer --backend claude
    python evaluate_merging.py --split validation          (while tuning settings)
"""
import argparse
import json
import random

import config
from stage2_merge import METHODS, BugStore, Merger
from stage2a_embedder import load_embedder
from stage2a_embedder.data import load_bug_reports, split_by_bug
from stage2a_embedder.metrics import pairwise_scores
from stage2b_matcher import Matcher


def main():
    parser = argparse.ArgumentParser(description="Compare the Stage 2 merging methods")
    parser.add_argument("--embedder", default=config.MODELS_DIR / "baseline", help="Folder of a trained embedder")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--backend", choices=["ollama", "claude", "openai"], default=config.LLM_BACKEND)
    parser.add_argument("--model", default=None, help="Override the LLM model name from config.py")
    parser.add_argument("--data", default=config.EMBEDDER_DATA,
                        help="Must be the same file the embedder was trained on (same split)")
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    args = parser.parse_args()

    _, val, test = split_by_bug(load_bug_reports(args.data))
    part = test if args.split == "test" else val
    items = part[["bug_id", "report", "structured"]].to_dict("records")
    random.Random(config.RANDOM_SEED).shuffle(items)   # reports arrive in no particular order
    print(f"{args.split}: {len(items)} reports from {part['bug_id'].nunique()} bugs")

    embedder = load_embedder(args.embedder)
    summary = {}
    for method in args.methods:
        matcher = None
        if method != "cosine":
            matcher = Matcher(backend=args.backend, model=args.model, allow_unsure=method == "llm_abstain")
        merger = Merger(embedder, matcher, method, BugStore())
        print(f"\nrunning {method} ...", flush=True)
        results = merger.process_many([{"report": i["report"], "structured": i["structured"]} for i in items])

        scores = pairwise_scores([i["bug_id"] for i in items], [r.bug_id for r in results])
        scores.update({"bugs_found": len(merger.store.bugs),
                       "sent_to_review": sum(r.needs_review for r in results),
                       "llm_calls": merger.llm_calls})
        summary[method] = scores

    # ---- the comparison table
    print(f"\n=== Merging - {args.split.upper()} ({part['bug_id'].nunique()} true bugs) ===")
    print(f"{'method':<12} {'Precision':>9} {'Recall':>7} {'F1':>6} {'bugs':>5} {'review':>7} {'LLM calls':>10}")
    for method, s in summary.items():
        print(f"{method:<12} {s['precision']:>9.3f} {s['recall']:>7.3f} {s['f1']:>6.3f} "
              f"{s['bugs_found']:>5} {s['sent_to_review']:>7} {s['llm_calls']:>10}")

    out_dir = config.RESULTS_DIR
    out_dir.mkdir(exist_ok=True)
    out_file = out_dir / f"merging_{args.split}.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved to {out_file}")


if __name__ == "__main__":
    main()
