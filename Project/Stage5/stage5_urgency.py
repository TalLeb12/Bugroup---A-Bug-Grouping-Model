"""
Stage 5 - Urgency. The last stage: turns Stage 4's list into the final ranked list.

Reads Stage 4's list (it finds it on its own) and adds urgency (slide 16):
    every bug        Urgency = α·S + β·log2(1 + N)     S = severity 1-4, N = reports
    every root cause Σ Urgency(bug) over the bugs under it (or mean / weighted mean, see config.py)
Then sorts everything by urgency, most urgent first, and gives each a level: LOW / MEDIUM / HIGH.

Severity is taken from Stage 4 as it is. This is the first stage where report
counts matter: a severe bug that few players hit vs a minor one that hits many.

Run from the project folder:
    python stage5_urgency.py                                    (finds Stage 4's results)
    python stage5_urgency.py --input ../Stage4/results/severity.json
Calibrate α, β and the levels first, once you have manual rankings:
    python -m urgency.calibrate
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import config
from urgency.formula import aggregate, baseline_score, bug_urgency, level, thresholds_from_shares
from urgency.inputs import find_stage4_results
from urgency.settings import describe, load_settings

NAMES = {"low": "LOW", "medium": "MEDIUM", "high": "HIGH", "very_high": "VERY HIGH"}


def _plural(n, word):
    return f"{n} {word}{'' if n == 1 else 's'}"


def add_urgency(stage4: dict, settings: dict) -> dict:
    """The final list: Stage 4's list with urgency on every bug and root cause, most urgent first."""
    alpha, beta = settings["alpha"], settings["beta"]

    # ---- every bug
    per_bug = {}
    for bug in stage4["bugs"]:
        per_bug[bug["bug_id"]] = {
            "urgency": round(bug_urgency(bug["severity"], bug["report_count"], alpha, beta), 3),
            "baseline_score": baseline_score(bug["severity"], bug["report_count"]),
        }
    bug_thresholds = settings["thresholds"].get("bug") or thresholds_from_shares(
        [u["urgency"] for u in per_bug.values()])
    for values in per_bug.values():
        values["urgency_level"] = level(values["urgency"], bug_thresholds)

    def with_urgency(bug):
        return {**bug, **per_bug[bug["bug_id"]]}

    def by_urgency(items):
        return sorted(items, key=lambda x: -x["urgency"])

    # ---- every root cause, from the bugs under it
    root_causes = []
    for cause in stage4["root_causes"]:
        bugs = by_urgency(with_urgency(b) for b in cause["bugs"])
        root_causes.append({
            **{k: v for k, v in cause.items() if k != "bugs"},
            "urgency": round(aggregate([(b["urgency"], b["report_count"]) for b in bugs],
                                       settings["rc_aggregation"]), 3),
            "baseline_score": sum(b["baseline_score"] for b in bugs),
            "bugs": bugs,
        })
    rc_thresholds = settings["thresholds"].get("root_cause") or thresholds_from_shares(
        [c["urgency"] for c in root_causes])
    for cause in root_causes:
        cause["urgency_level"] = level(cause["urgency"], rc_thresholds)

    return {"game": stage4.get("game"), "updated": datetime.now().isoformat(timespec="seconds"),
            "settings": {k: settings[k] for k in ["alpha", "beta", "rc_aggregation", "calibrated"]}
            | {"thresholds": {"bug": bug_thresholds, "root_cause": rc_thresholds}},
            "root_causes": by_urgency(root_causes),
            "unknown": by_urgency(with_urgency(b) for b in stage4["unknown"]),
            "bugs": by_urgency(with_urgency(b) for b in stage4["bugs"])}


def _bug_line(b):
    return (f"     {b['urgency']:>5.1f} {NAMES[b['urgency_level']]:<6}  {b['bug_id']}  {b['title']}  - "
            f"{NAMES[b['severity']]}, {_plural(b['report_count'], 'report')}")


def print_list(output):
    """Every root cause by urgency, each with all its bugs underneath; then the bugs with no root cause."""
    causes = output["root_causes"]
    shared = sum(c["bug_count"] >= 2 for c in causes)
    print(f"\n=== Root causes by urgency: {len(causes)} ({shared} shared by 2+ bugs) ===")
    for i, c in enumerate(causes, 1):
        alone = "  (only one bug so far)" if c["bug_count"] == 1 else ""
        print(f"\n{i}. [{NAMES[c['urgency_level']]}] {c['rc_id']}  {c['name']}   urgency {c['urgency']:.1f}{alone}")
        print(f"   severity {NAMES[c['severity']]} · {_plural(c['bug_count'], 'bug')} · "
              f"{_plural(c['report_count'], 'report')} · confidence {c['confidence']}")
        for b in c["bugs"]:
            print(_bug_line(b))
    if output["unknown"]:
        print(f"\n?. Unknown root cause: {_plural(len(output['unknown']), 'bug')} "
              f"(the reports say too little to link them)")
        for b in output["unknown"]:
            print(_bug_line(b))


def write_markdown(output, path, settings_text):
    causes = output["root_causes"]
    shared = sum(c["bug_count"] >= 2 for c in causes)
    lines = ["# Root causes by urgency", "",
             f"Game: {output.get('game') or '-'} · {datetime.now():%Y-%m-%d %H:%M}  ",
             f"{settings_text}  ",
             f"{len(causes)} root causes ({shared} shared by 2+ bugs) · {len(output['bugs'])} bugs · "
             f"{len(output['unknown'])} with an Unknown root cause", "",
             "| # | Urgency | Root cause | Severity | Bugs | Reports | Confidence |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {i} | **{NAMES[c['urgency_level']]}** ({c['urgency']:.1f}) | {c['rc_id']} {c['name']} | "
              f"{NAMES[c['severity']]} | {c['bug_count']} | {c['report_count']} | {c['confidence']} |"
              for i, c in enumerate(causes, 1)]
    if output["unknown"]:
        lines.append(f"| ? | | Unknown root cause | | {len(output['unknown'])} | "
                     f"{sum(b['report_count'] for b in output['unknown'])} | |")
    bug_header = ["| Urgency | Bug | Title | Severity | Reports |", "|---|---|---|---|---|"]

    def bug_row(b):
        return (f"| {NAMES[b['urgency_level']]} ({b['urgency']:.1f}) | {b['bug_id']} | {b['title']} | "
                f"{NAMES[b['severity']]} | {b['report_count']} |")

    for i, c in enumerate(causes, 1):
        alone = " · only one bug so far" if c["bug_count"] == 1 else ""
        lines += ["", f"## {i}. {c['rc_id']} · {c['name']} — {NAMES[c['urgency_level']]}", "",
                  f"Urgency {c['urgency']:.1f} · severity {NAMES[c['severity']]} · "
                  f"{_plural(c['bug_count'], 'bug')} · {_plural(c['report_count'], 'report')} · "
                  f"confidence {c['confidence']}{alone}", "", c["description"], ""] + bug_header
        lines += [bug_row(b) for b in c["bugs"]]
    if output["unknown"]:
        lines += ["", f"## ?. Unknown root cause · {_plural(len(output['unknown']), 'bug')}", "",
                  "The reports say too little to link these bugs to a root cause.", ""] + bug_header
        lines += [bug_row(b) for b in output["unknown"]]
    lines += ["", "## All bugs by urgency", ""] + bug_header + [bug_row(b) for b in output["bugs"]]
    lines += ["", "_Root causes are hypotheses with a confidence level: approve or reject them before acting._"]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Run Stage 5: urgency for bugs and root causes")
    parser.add_argument("--input", help="Stage 4 results (default: found automatically)")
    parser.add_argument("--out", default=config.OUTPUT_FILE, help="Where to save the results (JSON file)")
    args = parser.parse_args()

    # 1. Find and read Stage 4's list
    input_file = Path(args.input) if args.input else find_stage4_results()
    stage4 = json.loads(input_file.read_text(encoding="utf-8"))
    print(f"Stage 4 results: {input_file.resolve()}")
    print(f"{len(stage4['bugs'])} bugs, {len(stage4['root_causes'])} root causes")

    # 2. Urgency
    settings = load_settings()
    print(f"Settings: {describe(settings)}")
    output = add_urgency(stage4, settings)
    output["source"] = str(input_file.resolve())

    # 3. Show in the terminal...
    print_list(output)

    # ...and save: the final list, and a readable page.
    out_file = Path(args.out)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown(output, out_file.with_suffix(".md"), describe(settings))
    print(f"\nSaved to {out_file.resolve()}\nReadable version: {out_file.with_suffix('.md').resolve()}")


if __name__ == "__main__":
    main()
