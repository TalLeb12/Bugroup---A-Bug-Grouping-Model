"""
Stage 3 evaluation report for ONE game: the trained classifier against the two baselines,
on the game's TEST bugs (the part of its synthetic data never used for examples or settings).

Train first (this builds the catalog, picks the examples and settings and caches the LLM's answers):
    python -m root_cause.train --game ember_hollow

Then, from the Stage3 folder:
    python evaluate_stage3.py --game ember_hollow
    python evaluate_stage3.py --game ember_hollow --backend claude    (if you trained more than one LLM)

It re-runs the test part with the saved settings. The LLM's answers come from the cache that
training filled, so it costs few or no new calls.

Writes to results/stage3_eval_<game>/:
    report.md          everything below, readable in one page
    summary.json       the numbers (classifier and both baselines)
    scores.png         the scores as a chart
    per_cause.csv      for every root cause of the catalog: its test bugs, how many were found, F1
    bugs.csv           every test bug: true root causes, given root causes, right or not
    errors.csv         only the wrong ones, with the kind of error and the LLM's reason
"""
import argparse
import csv
import json
from pathlib import Path

import config
from root_cause import build_classifier, find_trained, load_trained
from root_cause.baseline import cluster_bugs, nearest_cause
from root_cause.data import load_synthetic
from root_cause.llm_json import CachedLLM
from root_cause.metrics import classification_scores, pair_scores


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def error_kind(true, given):
    if true == given:
        return "right"
    if not given:
        return "Unknown, but has a root cause"
    if not true:
        return "standalone bug given a root cause"
    if true & given:
        return "partly right" + (" (missed one)" if true - given else " (one extra)")
    return "wrong root cause"


def chart(path, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"), ("exact_match", "Exact"),
               ("pair_f1", "Pair F1")]
    colors = ["#d8d2ea", "#c9bdfb", "#6c4cf5"]
    fig, ax = plt.subplots(figsize=(10, 4))
    width = 0.8 / len(rows)
    for k, (name, s) in enumerate(rows):
        xs = [i + (k - (len(rows) - 1) / 2) * width for i in range(len(metrics))]
        values = [s.get(m, float("nan")) for m, _ in metrics]
        bars = ax.bar(xs, [0 if v != v else v for v in values], width, label=name, color=colors[k % 3])
        ax.bar_label(bars, labels=["" if v != v else f"{v:.2f}" for v in values], fontsize=8)
    ax.set_xticks(range(len(metrics)), [label for _, label in metrics])
    ax.set_ylim(0, 1.12)
    ax.set_title("Stage 3 on the test bugs")
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Stage 3 evaluation report for one game")
    parser.add_argument("--game")
    parser.add_argument("--backend", choices=["ollama", "claude", "openai"], default=None)
    parser.add_argument("--synthetic", default=None)
    args = parser.parse_args()

    model_dir = find_trained(args.game, args.backend)
    settings, embedder = load_trained(model_dir)
    game, catalog = settings["game"], settings["catalog"]
    cause_ids = [c["rc_id"] for c in catalog]
    names = {c["rc_id"]: c["name"] for c in catalog}

    games, _, _ = load_synthetic(args.synthetic or settings.get("synthetic_data"))
    by_id = {b["bug_id"]: b for b in games[game]}
    test = [by_id[i] for i in settings["split_bugs"]["test"] if i in by_id]
    true_sets = [set(b["root_causes"]) for b in test]
    print(f"Game: {game} | {len(test)} test bugs | catalog of {len(catalog)} root causes")

    llm = CachedLLM(settings["backend"], settings["model"])
    classifier = build_classifier(settings, embedder, llm)
    results = classifier.process_many(test, progress=True)
    given = [classifier.store.causes_of(b["bug_id"]) for b in test]

    s_llm = {**classification_scores(true_sets, given, cause_ids), **pair_scores(true_sets, given)}
    near = nearest_cause(embedder, test, catalog, settings["nearest_threshold"])
    s_near = {**classification_scores(true_sets, near, cause_ids), **pair_scores(true_sets, near)}
    s_cluster = pair_scores(true_sets, cluster_bugs(embedder, test, settings["cluster_distance"]))

    out = config.RESULTS_DIR / f"stage3_eval_{game}"
    out.mkdir(parents=True, exist_ok=True)
    rows = [("clustering (baseline)", s_cluster), ("nearest cause (baseline)", s_near),
            (f"LLM classifier ({settings['model']})", s_llm)]

    # ---- per bug
    bug_rows = []
    for bug, true, got, result in zip(test, true_sets, given, results):
        info = classifier.store.bugs[bug["bug_id"]]
        bug_rows.append({"bug_id": bug["bug_id"], "kind": bug["kind"], "title": bug["title"],
                         "true": " + ".join(f"{rc} {names.get(rc, '')}" for rc in sorted(true)) or "none (standalone)",
                         "given": " + ".join(f"{rc} {names.get(rc, '')}" for rc in sorted(got)) or "Unknown",
                         "result": error_kind(true, got), "llm_reason": info.get("reason", "")})
    fields = ["bug_id", "kind", "title", "true", "given", "result", "llm_reason"]
    write_csv(out / "bugs.csv", bug_rows, fields)
    errors = [r for r in bug_rows if r["result"] != "right"]
    write_csv(out / "errors.csv", errors, fields)

    # ---- per root cause
    cause_rows = []
    for rc in cause_ids:
        n_true = sum(rc in t for t in true_sets)
        n_found = sum(rc in t and rc in g for t, g in zip(true_sets, given))
        n_wrong = sum(rc in g and rc not in t for t, g in zip(true_sets, given))
        cause_rows.append({"rc_id": rc, "name": names[rc], "test_bugs": n_true, "found": n_found,
                           "wrongly_given": n_wrong,
                           "f1": f"{s_llm['per_cause_f1'][rc]:.3f}" if rc in s_llm["per_cause_f1"] else ""})
    write_csv(out / "per_cause.csv", cause_rows, list(cause_rows[0]))

    # ---- summary, chart, report
    summary = {"game": game, "test_bugs": len(test), "catalog_size": len(catalog),
               "settings": {k: settings[k] for k in ["backend", "model", "embedder", "min_confidence",
                                                     "nearest_threshold", "cluster_distance"]},
               "scores": {name: s for name, s in rows},
               "errors": {kind: sum(r["result"] == kind for r in bug_rows)
                          for kind in sorted({r["result"] for r in bug_rows})}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    try:
        chart(out / "scores.png", rows)
    except ImportError:
        print("(matplotlib not installed: no chart)")

    def f(s, k):
        return f"{s[k]:.3f}" if k in s and s[k] == s[k] else "-"
    md = [f"# Stage 3 evaluation: {game}", "",
          f"{len(test)} test bugs, catalog of {len(catalog)} root causes. LLM: {settings['model']} "
          f"({settings['backend']}), MIN_CONFIDENCE = {settings['min_confidence']}.", "",
          "| Method | Precision | Recall | F1 | Exact match | Macro-F1 | Unknown | Pair F1 |",
          "|---|---|---|---|---|---|---|---|"]
    md += [f"| {n} | {f(s,'precision')} | {f(s,'recall')} | {f(s,'f1')} | {f(s,'exact_match')} | "
           f"{f(s,'macro_f1')} | {f(s,'unknown_rate')} | {f(s,'pair_f1')} |" for n, s in rows]
    md += ["", f"Unknown on standalone bugs (should be high): {s_llm['unknown_on_standalone']:.1%}  ",
           f"Unknown on bugs with a real root cause (should be low): {s_llm['unknown_on_caused']:.1%}", "",
           "![scores](scores.png)", "", "## Errors by kind", ""]
    md += [f"- {kind}: {n}" for kind, n in summary["errors"].items() if kind != "right"] or ["- none"]
    md += ["", "## Per root cause", "", "| Root cause | Test bugs | Found | Wrongly given | F1 |",
           "|---|---|---|---|---|"]
    md += [f"| {r['rc_id']} {r['name']} | {r['test_bugs']} | {r['found']} | {r['wrongly_given']} | {r['f1']} |"
           for r in cause_rows]
    md += ["", "## Wrong answers", "", "| Bug | True | Given | Kind |", "|---|---|---|---|"]
    md += [f"| {r['bug_id']} {r['title']} | {r['true']} | {r['given']} | {r['result']} |" for r in errors]
    (out / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print("\n" + "\n".join(md[4:4 + 2 + len(rows)]))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
