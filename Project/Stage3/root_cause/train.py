"""
"Train" Stage 3 for ONE game on its synthetic data, then test it against the baselines.

Choose the game you are getting reports about (--game). Training gives Stage 3:
    the CATALOG        every root cause of the game (name, system, what is wrong, where,
                       what players see, and a few known bugs of each)
    worked examples    solved bugs from the TRAIN part, placed in the LLM's instructions
                       (one cause, two causes, and Unknown)
    MIN_CONFIDENCE     picked on the VALIDATION part
The game's bugs are split by bug, so every root cause has bugs in train, validation
and test. The TEST part gives the final numbers and is used for nothing else.

The LLM itself is not changed (no fine-tuning), as in the proposal.

Run from the project folder:
    python -m root_cause.train --game ember_hollow
    python -m root_cause.train --game ember_hollow --backend claude
    python -m root_cause.train --game ember_hollow --embedder tfidf      (no download, no GPU)

Saves to saved_models/<game>-<backend>/classifier.json.
"""
import argparse

import config
from . import model_folder, save_trained
from .baseline import cluster_bugs, nearest_cause
from .classifier import Classifier, bug_text
from .data import choose_game, load_synthetic, split_by_bug
from .embedder import create_embedder
from .examples import build_catalog, pick_examples
from .llm_json import CachedLLM
from .metrics import classification_scores, pair_scores
from .store import cause_text


def truth(bugs):
    return [set(b["root_causes"]) for b in bugs]


def evaluate(true_sets, predicted_sets, cause_ids):
    return {**classification_scores(true_sets, predicted_sets, cause_ids), **pair_scores(true_sets, predicted_sets)}


def run_classifier(llm, embedder, catalog, examples, bugs, min_confidence, progress=False):
    classifier = Classifier(llm, embedder, catalog, examples, min_confidence)
    classifier.process_many(bugs, progress=progress)
    return [classifier.store.causes_of(b["bug_id"]) for b in bugs], classifier


def best(results, key="f1", default=None):
    """Best score; on a tie, the higher precision (a wrong root cause hides the real one), then the default."""
    def score(r):
        value, precision = r[1][key], r[1].get("precision", r[1].get("pair_precision"))
        nan_to_low = lambda v: -1.0 if v != v else round(v, 4)
        return nan_to_low(value), nan_to_low(precision), r[0] == default
    return max(results, key=score)


def print_table(rows):
    print(f"{'method':<26} {'Prec':>6} {'Rec':>6} {'F1':>6} {'Exact':>6} {'MacroF1':>8} {'Unknown':>8} "
          f"{'PairF1':>7}")
    for name, s in rows:
        cls = all(k in s for k in ("precision", "exact_match"))
        fmt = (lambda k, w=6: f"{s[k]:>{w}.3f}") if cls else (lambda k, w=6: f"{'-':>{w}}")
        unknown = f"{s['unknown_rate']:>8.1%}" if cls else f"{'-':>8}"
        pair = "-" if s["pair_f1"] != s["pair_f1"] else f"{s['pair_f1']:.3f}"
        print(f"{name:<26} {fmt('precision')} {fmt('recall')} {fmt('f1')} {fmt('exact_match')} "
              f"{fmt('macro_f1', 8)} {unknown} {pair:>7}")


def main():
    parser = argparse.ArgumentParser(description="Train and test the Stage 3 classifier for one game")
    parser.add_argument("--game", help="The game you are getting reports about (name in the synthetic data)")
    parser.add_argument("--backend", choices=["ollama", "claude", "openai"], default=config.LLM_BACKEND)
    parser.add_argument("--model", default=None, help="Override the model name from config.py")
    parser.add_argument("--embedder", choices=["bge", "tfidf"], default=config.EMBEDDER)
    parser.add_argument("--synthetic", default=None, help="Folder with dataset.jsonl (default: found automatically)")
    args = parser.parse_args()

    # 1. Data: one game, split by bug
    games, root_causes, folder = load_synthetic(args.synthetic)
    game = choose_game(games, args.game)
    parts = split_by_bug(games[game])
    print(f"Synthetic data: {folder.resolve()}\nGame: {game}")
    for split, bugs in parts.items():
        kinds = {k: sum(b["kind"] == k for b in bugs) for k in ["single", "multi", "standalone"]}
        causes = len({rc for b in bugs for rc in b["root_causes"]})
        print(f"  {split:<10} {len(bugs):>3} bugs ({kinds['single']} single, {kinds['multi']} multi, "
              f"{kinds['standalone']} standalone), {causes} root causes")

    # 2. The catalog and the worked examples, from the TRAIN part
    catalog = build_catalog(root_causes, game, parts["train"])
    cause_ids = [c["rc_id"] for c in catalog]
    print(f"\nCatalog: {len(catalog)} root causes")
    for c in catalog:
        print(f"  {c['rc_id']}: {c['name']} [{c['system']}]")
    examples = pick_examples(parts["train"])
    print(f"\nWorked examples from the train part ({len(examples)}):")
    for e in examples:
        answer = ", ".join(m["rc_id"] for m in e["answer"]["matches"]) or "Unknown"
        print(f"  {e['bug']['bug_id']}: {e['bug']['title']}  ->  {answer}")

    embedder = create_embedder(args.embedder)
    embedder.fit([bug_text(b) for b in parts["train"]] + [cause_text(c) for c in catalog])
    llm = CachedLLM(args.backend, args.model)

    # 3. VALIDATION part -> MIN_CONFIDENCE, and the baselines' thresholds
    val_bugs, val_true = parts["validation"], truth(parts["validation"])
    print(f"\nTrying MIN_CONFIDENCE on the validation part ({len(val_bugs)} bugs; "
          f"the LLM's answers are cached, so only the first try costs calls) ...")
    tried = []
    for i, level in enumerate(config.MIN_CONFIDENCE_GRID):
        predicted, _ = run_classifier(llm, embedder, catalog, examples, val_bugs, level, progress=i == 0)
        tried.append((level, evaluate(val_true, predicted, cause_ids)))
    print(f"{'MIN_CONFIDENCE':>14} {'Precision':>9} {'Recall':>7} {'F1':>6} {'Unknown':>8}")
    for level, s in tried:
        print(f"{level:>14} {s['precision']:>9.3f} {s['recall']:>7.3f} {s['f1']:>6.3f} {s['unknown_rate']:>8.1%}")
    min_confidence, _ = best(tried, default=config.MIN_CONFIDENCE)

    nearest = [(t, evaluate(val_true, nearest_cause(embedder, val_bugs, catalog, t), cause_ids))
               for t in config.NEAREST_SIMILARITY_GRID[args.embedder]]
    nearest_threshold, _ = best(nearest)
    clusters = [(d, pair_scores(val_true, cluster_bugs(embedder, val_bugs, d))) for d in config.CLUSTER_DISTANCE_GRID]
    cluster_distance, _ = best(clusters, key="pair_f1")
    print(f"\nChosen: MIN_CONFIDENCE={min_confidence} | nearest-cause similarity {nearest_threshold} | "
          f"clustering distance {cluster_distance}")

    # 4. TEST part -> the final numbers
    test_bugs, test_true = parts["test"], truth(parts["test"])
    print(f"\nRunning on the test part ({len(test_bugs)} bugs) ...")
    predicted, _ = run_classifier(llm, embedder, catalog, examples, test_bugs, min_confidence, progress=True)
    test_llm = evaluate(test_true, predicted, cause_ids)
    test_nearest = evaluate(test_true, nearest_cause(embedder, test_bugs, catalog, nearest_threshold), cause_ids)
    test_cluster = pair_scores(test_true, cluster_bugs(embedder, test_bugs, cluster_distance))

    print(f"\n=== Stage 3 - {game} - TEST ({len(test_bugs)} bugs, catalog of {len(catalog)} root causes) ===")
    print_table([("clustering (baseline)", test_cluster), ("nearest cause (baseline)", test_nearest),
                 (f"LLM classifier ({llm.model})", test_llm)])
    print(f"\nUnknown on standalone bugs (should be high): {test_llm['unknown_on_standalone']:.1%}")
    print(f"Unknown on bugs with a real cause (should be low): {test_llm['unknown_on_caused']:.1%}")
    print("(Prec / Rec / F1: root causes given to each bug; PairF1: pairs of bugs that share a root cause,\n"
          " '-' when no two test bugs share one)")
    print(f"LLM calls: {llm.calls} sent, {llm.cache_hits} answered from the cache")

    # 5. Save, so stage3_root_cause.py can use it
    folder_out = model_folder(game, args.backend)
    save_trained(folder_out, {
        "game": game, "backend": args.backend, "model": llm.model, "embedder": args.embedder,
        "min_confidence": min_confidence, "nearest_threshold": nearest_threshold,
        "cluster_distance": cluster_distance, "catalog": catalog, "examples": examples,
        "synthetic_data": str(folder.resolve()),
        "split_bugs": {s: [b["bug_id"] for b in bugs] for s, bugs in parts.items()},
        "test_scores": {"llm": test_llm, "nearest_cause": test_nearest, "clustering": test_cluster},
    }, embedder)
    print(f"\nSaved to {folder_out}\nNext: python stage3_root_cause.py --game {game}"
          + (f" --backend {args.backend}" if args.backend != config.LLM_BACKEND else ""))


if __name__ == "__main__":
    main()
