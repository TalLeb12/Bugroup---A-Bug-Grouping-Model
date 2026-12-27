"""
Stage 3 - Root Cause classifier. Runs the trained classifier on Stage 2's bugs.

Reads Stage 2's bug store (it finds it on its own) and puts every bug under the game's
known root causes (the catalog from training), or under Unknown if none fits.
Output: the root causes, most bugs first, each with the bugs under it and their counts,
then the Unknown bugs.

Flow, for every bug:
    bug --> [LLM] which root causes in the catalog? + confidence
               |-- none, or only below MIN_CONFIDENCE --> Unknown
               '-- 1 or 2 root causes ------------------> put under them

The store (results/root_causes.json) keeps growing: run this again after Stage 2
merges new reports. Only new bugs are classified; the report counts of known bugs
are refreshed.

Run from the project folder (train first: python -m root_cause.train --game <game>):
    python stage3_root_cause.py --game ember_hollow            (finds Stage 2's results)
    python stage3_root_cause.py --game ember_hollow --backend claude
    python stage3_root_cause.py --input ../Stage2/results/bugs.json
    python stage3_root_cause.py --catalog my_root_causes.json  (your own list of root causes)
    python stage3_root_cause.py --catalog minecraft.json --zero-shot --game minecraft
                                (no trained classifier: the LLM gets the list and no worked examples)
    python stage3_root_cause.py --fresh                        (forget the old results, start over)
--game can be left out when only one game has a trained classifier.
"""
import argparse
from datetime import datetime
from pathlib import Path

import config
from root_cause import build_classifier, find_trained, load_catalog, load_trained
from root_cause.data import find_stage2_results, load_stage2_bugs
from root_cause.classifier import bug_text
from root_cause.embedder import create_embedder
from root_cause.store import RootCauseStore, cause_text


def _plural(n, word):
    return f"{n} {word}{'' if n == 1 else 's'}"


def split_ranked(store: RootCauseStore):
    """Root causes with 2+ bugs (the real groups), and root causes with one bug so far."""
    ranked = store.ranked()
    return [c for c in ranked if c["bug_count"] >= 2], [c for c in ranked if c["bug_count"] == 1]


def print_root_causes(store: RootCauseStore):
    shared, single = split_ranked(store)
    print(f"\n=== Root causes, most bugs first ({len(shared)} with 2+ bugs) ===")
    for i, cause in enumerate(shared, 1):
        print(f"\n{i}. {cause['rc_id']}  {cause['name']}  [{cause['system']}]")
        print(f"   {_plural(cause['bug_count'], 'bug')}, {_plural(cause['report_count'], 'report')}, "
              f"confidence: {cause['confidence']}")
        for bug in cause["bugs"]:
            location = f" ({bug['location']})" if bug["location"] else ""
            print(f"     {bug['bug_id']}  {bug['title']}{location}: "
                  f"{_plural(bug['report_count'], 'report')}, {bug['confidence']}")
    if single:
        print(f"\nRoot causes with one bug so far: {len(single)}")
        for cause in single:
            bug = cause["bugs"][0]
            print(f"     {cause['rc_id']}  {cause['name']}  <- {bug['bug_id']} {bug['title']} ({bug['confidence']})")
    unused = store.unused()
    if unused:
        print(f"\nRoot causes with no bugs yet: {', '.join(c['rc_id'] for c in unused)}")
    unknown = store.unknown()
    if unknown:
        print(f"\nUnknown (no root cause in the list fits): {_plural(len(unknown), 'bug')}")
        for bug in unknown:
            print(f"     {bug['bug_id']}  {bug['title']}: {bug['reason']}")


def _cell(text):
    return str(text or "").replace("|", "/").replace("\n", " ")


def write_markdown(store: RootCauseStore, path, source):
    """The same list as a readable page (opens in any Markdown viewer, or on GitHub)."""
    shared, single = split_ranked(store)
    unknown, unused = store.unknown(), store.unused()
    lines = ["# Root causes", "",
             f"{len(shared)} root causes with 2+ bugs, {len(single)} with one bug, {len(unused)} with none yet. "
             f"{len(store.bugs)} bugs, {len(unknown)} Unknown.  ",
             f"Source: `{source}`, {datetime.now():%Y-%m-%d %H:%M}", "",
             "| # | Root cause | System | Bugs | Reports | Confidence |", "|---|---|---|---|---|---|"]
    lines += [f"| {i} | {c['rc_id']} {_cell(c['name'])} | {_cell(c['system'])} | {c['bug_count']} | "
              f"{c['report_count']} | {c['confidence']} |" for i, c in enumerate(shared + single, 1)]
    for i, c in enumerate(shared + single, 1):
        lines += ["", f"## {i}. {c['rc_id']}: {c['name']}", "",
                  f"**{_plural(c['bug_count'], 'bug')}, {_plural(c['report_count'], 'report')}**, "
                  f"{c['system']}, confidence: {c['confidence']}", "", c["description"], "",
                  "| Bug | Title | Location | Reports | Confidence | Evidence |", "|---|---|---|---|---|---|"]
        lines += [f"| {b['bug_id']} | {_cell(b['title'])} | {_cell(b['location'])} | {b['report_count']} | "
                  f"{b['confidence']} | {_cell(b['evidence'])} |" for b in c["bugs"]]
    if unused:
        lines += ["", f"## Root causes with no bugs yet: {len(unused)}", ""]
        lines += [f"- {c['rc_id']} {c['name']} [{c['system']}]" for c in unused]
    if unknown:
        lines += ["", f"## Unknown: {_plural(len(unknown), 'bug')}", "",
                  "No root cause in the list fits these bugs.", "",
                  "| Bug | Title | Reports | Why |", "|---|---|---|---|"]
        lines += [f"| {b['bug_id']} | {_cell(b['title'])} | {b['report_count']} | {_cell(b['reason'])} |"
                  for b in unknown]
    lines += ["", "_Each link has a confidence level and evidence, not a proof. Approve or reject it._"]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Run Stage 3: classify bugs into the game's root causes")
    parser.add_argument("--input", help="Stage 2 bug store (default: found automatically)")
    parser.add_argument("--game", help="The game these bugs are about (uses the classifier trained for it)")
    parser.add_argument("--backend", choices=["ollama", "claude", "openai"], default=None,
                        help="Which trained LLM to use, if the game was trained with several")
    parser.add_argument("--catalog", help="Your own list of root causes (JSON) instead of the trained one")
    parser.add_argument("--store", default=config.ROOT_CAUSE_STORE, help="The root-cause store (JSON file)")
    parser.add_argument("--fresh", action="store_true", help="Ignore the existing store and start over")
    parser.add_argument("--zero-shot", action="store_true",
                        help="Use --catalog without a trained classifier (no worked examples; settings from config.py)")
    parser.add_argument("--embedder", choices=["bge", "tfidf"], default=None,
                        help="With --zero-shot: the embedder for the shortlist (default: config.py)")
    args = parser.parse_args()

    # 1. Find and read Stage 2's bugs
    input_file = Path(args.input) if args.input else find_stage2_results()
    print(f"Stage 2 bugs: {input_file.resolve()}")
    bugs = load_stage2_bugs(input_file)

    # The classifier trained for this game, and its catalog of root causes
    if args.zero_shot:
        if not args.catalog:
            raise SystemExit("--zero-shot needs --catalog (the list of root causes to classify into)")
        catalog = load_catalog(args.catalog)
        backend = args.backend or config.LLM_BACKEND
        settings = {"game": args.game or Path(args.catalog).stem, "backend": backend,
                    "model": config.LLM_MODELS[backend], "embedder": args.embedder or config.EMBEDDER,
                    "min_confidence": config.MIN_CONFIDENCE, "catalog": catalog, "examples": []}
        embedder = create_embedder(settings["embedder"])
        embedder.fit([cause_text(c) for c in catalog] + [bug_text(b) for b in bugs])
        model_dir = "zero-shot (no trained classifier)"
    else:
        model_dir = find_trained(args.game, args.backend)
        settings, embedder = load_trained(model_dir)
        catalog = load_catalog(args.catalog) if args.catalog else settings["catalog"]
    game = settings["game"]
    print(f"Catalog: {len(catalog)} root causes"
          + (f" from {Path(args.catalog).resolve()}" if args.catalog else " from training"))

    store, saved = (RootCauseStore(catalog), {}) if args.fresh else RootCauseStore.load(args.store, catalog)
    if saved.get("game") and saved["game"] != game:
        raise SystemExit(f"{args.store} holds root causes of {saved['game']!r}, not {game!r}. "
                         f"Run again with --fresh to start over for {game}.")
    changed = [b["bug_id"] for b in bugs if b["bug_id"] in store.bugs and store.bugs[b["bug_id"]]["title"] != b["title"]]
    if changed:
        raise SystemExit(f"Bugs {', '.join(changed[:5])} have different titles than when they were classified, "
                         f"so Stage 2 was probably rebuilt from scratch. Run again with --fresh.")

    new_bugs = [b for b in bugs if b["bug_id"] not in store.bugs]
    for bug in bugs:                       # refresh counts of known bugs (Stage 2 may have merged more reports)
        if bug["bug_id"] in store.bugs:
            store.bugs[bug["bug_id"]]["report_count"] = bug["report_count"]
    print(f"{len(bugs)} bugs: {len(new_bugs)} new"
          + (f", {len(bugs) - len(new_bugs)} already classified (counts refreshed)" if store.bugs else ""))

    # 2. Classify the new bugs
    print(f"Game: {game} | classifier: {model_dir} ({settings['backend']} / {settings['model']}, "
          f"MIN_CONFIDENCE={settings['min_confidence']})")
    classifier = build_classifier(settings, embedder, store=store, catalog=catalog)
    if new_bugs:
        classifier.process_many(new_bugs, progress=True)

    # 3. Show in the terminal...
    print_root_causes(store)

    # ...and save: the store (input for Stage 4) and a readable page.
    store.save(args.store, extra={"game": game, "source": str(input_file.resolve()), "classifier": str(model_dir),
                                  "updated": datetime.now().isoformat(timespec="seconds")})
    page = Path(args.store).with_suffix(".md")
    write_markdown(store, page, input_file.resolve())
    print(f"\nSaved to {Path(args.store).resolve()}\nReadable version: {page.resolve()}"
          f"\nLLM calls: {classifier.llm.calls} sent, {classifier.llm.cache_hits} from the cache")


if __name__ == "__main__":
    main()
