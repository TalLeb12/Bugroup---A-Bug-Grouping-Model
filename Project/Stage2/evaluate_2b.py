"""
Stage 2B evaluation: does the LLM check improve merging over a cosine threshold alone?

Compares, on the SAME test reports, in the SAME order, each starting from an empty store:
    cosine        merge into the closest bug if similarity >= the threshold picked on validation (no LLM)
    llm           the embedding finds candidates, the LLM answers "same" or "different"
    llm_abstain   like llm, but the LLM may also answer "unsure" (then: not merged, sent to review)

Scored on every pair of the sampled reports against the true bug groups
(Precision, Recall, F1, wrong merges, missed merges), plus LLM calls and run time.

Run from the Stage2 folder, with the embedder you trained on the same data file, e.g.:
    python evaluate_2b.py --embedder saved_models/bge_base_finetuned --data data/gitbugs_human_duplicates.jsonl
    python evaluate_2b.py ... --max-bugs 60            (quicker try-out)
    python evaluate_2b.py ... --methods cosine llm     (skip a method)
    python evaluate_2b.py ... --backend claude         (another LLM)

Writes to results/:
    stage2b_comparison.json    the numbers for every method
    stage2b_examples.csv       report pairs where the methods disagree, with the LLM's reason
"""
import argparse
import csv
import json
import random
import time
from itertools import combinations

import config
from stage2_merge import METHODS, BugStore, Merger
from stage2a_embedder import load_embedder
from stage2a_embedder.data import load_bug_reports, split_by_bug
from stage2b_matcher import Matcher


def sample_bugs(part, max_bugs, seed):
    """Keep whole bugs (all their reports), so every true duplicate pair stays in the sample."""
    bug_ids = sorted(part["bug_id"].unique())
    random.Random(seed).shuffle(bug_ids)
    keep = set(bug_ids[:max_bugs]) if max_bugs else set(bug_ids)
    return part[part["bug_id"].isin(keep)]


def pair_counts(true_ids, predicted_ids):
    tp = fp = fn = 0
    for i, j in combinations(range(len(true_ids)), 2):
        same, merged = true_ids[i] == true_ids[j], predicted_ids[i] == predicted_ids[j]
        tp += same and merged
        fp += merged and not same
        fn += same and not merged
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1,
            "correct_merges": tp, "wrong_merges": fp, "missed_merges": fn}


def short(text, n=160):
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + "..."


def main():
    parser = argparse.ArgumentParser(description="Stage 2B: cosine threshold vs embedding + LLM")
    parser.add_argument("--embedder", required=True, help="Folder of the trained embedder, e.g. saved_models/bge_base_finetuned")
    parser.add_argument("--data", required=True, help="The data file that embedder was trained on (same split)")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--backend", choices=["ollama", "claude", "openai"], default=config.LLM_BACKEND)
    parser.add_argument("--model", default=None, help="Override the LLM model name from config.py")
    parser.add_argument("--max-bugs", type=int, default=120,
                        help="Test bugs to sample (0 = all 314). 120 bugs is about 250 reports")
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    args = parser.parse_args()

    _, val, test = split_by_bug(load_bug_reports(args.data))
    part = sample_bugs(test if args.split == "test" else val, args.max_bugs, config.RANDOM_SEED)
    items = part[["bug_id", "report", "structured"]].to_dict("records")
    random.Random(config.RANDOM_SEED).shuffle(items)   # reports arrive in no particular order
    true_ids = [i["bug_id"] for i in items]
    n_pairs = len(items) * (len(items) - 1) // 2
    print(f"{args.split}: {len(items)} reports from {part['bug_id'].nunique()} bugs "
          f"({n_pairs:,} report pairs, {sum(1 for a, b in combinations(true_ids, 2) if a == b)} true duplicates)")

    embedder = load_embedder(args.embedder)
    summary, predicted, reasons = {}, {}, {}
    for method in args.methods:
        matcher = None
        if method != "cosine":
            matcher = Matcher(backend=args.backend, model=args.model, allow_unsure=method == "llm_abstain")
        merger = Merger(embedder, matcher, method, BugStore())
        print(f"\nrunning {method} ...", flush=True)
        start, results = time.time(), []
        for n, item in enumerate(items, 1):
            results.append(merger.process({"report": item["report"], "structured": item["structured"]}))
            if n % 25 == 0 or n == len(items):
                print(f"  {n}/{len(items)} reports, {merger.llm_calls} LLM calls, "
                      f"{(time.time() - start) / 60:.1f} min", flush=True)
        predicted[method] = [r.bug_id for r in results]
        reasons[method] = [r.reason for r in results]
        scores = pair_counts(true_ids, predicted[method])
        scores.update({"bugs_found": len(merger.store.bugs), "true_bugs": part["bug_id"].nunique(),
                       "sent_to_review": sum(r.needs_review for r in results),
                       "llm_calls": merger.llm_calls, "minutes": round((time.time() - start) / 60, 1)})
        summary[method] = scores

    # ---- the table
    print(f"\n=== Stage 2B - {args.split.upper()}: {len(items)} reports, {part['bug_id'].nunique()} true bugs ===")
    print(f"{'method':<12} {'Prec':>6} {'Rec':>6} {'F1':>6} {'wrong':>6} {'missed':>7} {'bugs':>5} {'review':>7} {'LLM calls':>10} {'min':>6}")
    for method, s in summary.items():
        print(f"{method:<12} {s['precision']:>6.3f} {s['recall']:>6.3f} {s['f1']:>6.3f} {s['wrong_merges']:>6} "
              f"{s['missed_merges']:>7} {s['bugs_found']:>5} {s['sent_to_review']:>7} {s['llm_calls']:>10} {s['minutes']:>6}")

    out_dir = config.RESULTS_DIR
    out_dir.mkdir(exist_ok=True)
    meta = {"split": args.split, "reports": len(items), "true_bugs": int(part["bug_id"].nunique()),
            "embedder": str(args.embedder), "backend": args.backend, "model": args.model or config.LLM_MODELS[args.backend],
            "max_bugs": args.max_bugs}
    (out_dir / "stage2b_comparison.json").write_text(json.dumps({"settings": meta, "methods": summary}, indent=2),
                                                     encoding="utf-8")

    # ---- examples: pairs where cosine and an LLM method disagree
    rows = []
    llm_methods = [m for m in args.methods if m != "cosine"]
    if "cosine" in predicted and llm_methods:
        for i, j in combinations(range(len(items)), 2):
            truth = "same bug" if true_ids[i] == true_ids[j] else "different bugs"
            cos = predicted["cosine"][i] == predicted["cosine"][j]
            for m in llm_methods:
                llm = predicted[m][i] == predicted[m][j]
                if cos == llm:
                    continue
                right = "LLM" if llm == (truth == "same bug") else "cosine"
                rows.append({"truth": truth, "cosine": "merged" if cos else "kept apart",
                             "method": m, "llm": "merged" if llm else "kept apart", "who_was_right": right,
                             "report_a": short(items[i]["report"]), "report_b": short(items[j]["report"]),
                             "llm_reason_b": short(reasons[m][j], 240)})
        random.Random(1).shuffle(rows)
    with open(out_dir / "stage2b_examples.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["truth", "cosine", "method", "llm", "who_was_right",
                                               "report_a", "report_b", "llm_reason_b"])
        writer.writeheader()
        writer.writerows(rows[:300])
    print(f"\nSaved {out_dir / 'stage2b_comparison.json'} and {out_dir / 'stage2b_examples.csv'} "
          f"({len(rows)} disagreeing pairs, first 300 kept)")


if __name__ == "__main__":
    main()
