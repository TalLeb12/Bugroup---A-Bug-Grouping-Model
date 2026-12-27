"""
Stage 4 - Severity. Adds a severity to every bug and every root cause in Stage 3's list.

Reads Stage 3's root-cause list (it finds it on its own) and returns the same list with:
    every bug        severity LOW / MEDIUM / HIGH / VERY HIGH, with a confidence
    every root cause the average severity of the bugs under it. Report counts play no part
                     here; they come in only in Stage 5 (urgency).

Flow, for every bug:
    bug --> severity set by hand? (data/severity_overrides.csv, or a `severity` field) --yes--> kept
              | no
              v
        [classifier] level + confidence --(game rules, if turned on)--> severity
                                         --confidence < threshold-----> marked uncertain

Then, for every root cause:
    score = average of S over its bugs   (S: LOW 1 ... VERY HIGH 4)
    severity = the level nearest to the score

Run from the project folder (train first: python -m severity.train --model tfidf):
    python stage4_severity.py                                   (finds Stage 3's results)
    python stage4_severity.py --classifier saved_models/transformer
    python stage4_severity.py --input ../Stage3/results/root_causes.json
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import config
from severity import load_classifier
from severity.data import bug_to_text, normalize_label
from severity.game_rules import apply_game_rules
from severity.inputs import find_stage3_results, load_overrides, load_stage2_reports


def score_to_level(score: float) -> str:
    """1.0-1.49 LOW, 1.5-2.49 MEDIUM, 2.5-3.49 HIGH, 3.5-4.0 VERY HIGH."""
    return min(config.LEVELS, key=lambda level: (abs(config.LEVEL_SCORE[level] - score),
                                                 -config.LEVEL_SCORE[level]))


def classify_bugs(classifier, stage3_bugs, stage2_bugs, overrides) -> dict:
    """{bug_id: {"severity", "severity_confidence", "severity_source", "uncertain", "severity_rule"}}"""
    result, to_classify = {}, []
    for bug in stage3_bugs:
        given = overrides.get(bug["bug_id"]) or normalize_label(stage2_bugs[bug["bug_id"]].get("severity") or "")
        if given:   # "if it already has one we keep it"
            result[bug["bug_id"]] = {"severity": given, "severity_confidence": 1.0, "severity_source": "given",
                                     "uncertain": False, "severity_rule": None}
        else:
            to_classify.append(bug["bug_id"])

    if to_classify:
        texts = [bug_to_text(stage2_bugs[b]) for b in to_classify]
        probabilities = classifier.predict_proba(texts)
        levels = [config.LEVELS[i] for i in probabilities.argmax(axis=1)]
        rules = [None] * len(levels)
        if config.USE_GAME_RULES:
            levels, rules = apply_game_rules(texts, levels)
        for bug_id, level, probs, rule in zip(to_classify, levels, probabilities, rules):
            confidence = float(probs.max())
            result[bug_id] = {"severity": level, "severity_confidence": round(confidence, 3),
                              "severity_source": "game rule" if rule else "classifier",
                              "uncertain": confidence < config.CONFIDENCE_THRESHOLD and not rule,
                              "severity_rule": rule}
    return result


def root_cause_severity(bugs: list[dict]) -> dict:
    """
    The plain average of its bugs' severities. How many reports a bug has does
    not make it more severe: counts are used only in Stage 5 (urgency).
    """
    score = sum(config.LEVEL_SCORE[b["severity"]] for b in bugs) / len(bugs)
    highest = max((b["severity"] for b in bugs), key=config.LEVEL_SCORE.get)
    return {"severity": score_to_level(score), "severity_score": round(score, 2),
            "highest_bug_severity": highest, "uncertain_bugs": sum(b["uncertain"] for b in bugs)}


def name(level):
    return config.LEVEL_NAMES[level]


def _plural(n, word):
    return f"{n} {word}{'' if n == 1 else 's'}"


def print_list(output):
    shared = [c for c in output["root_causes"] if c["bug_count"] >= 2]
    single = [c for c in output["root_causes"] if c["bug_count"] == 1]
    print(f"\n=== Root causes with severity ({len(shared)} shared by 2+ bugs) ===")
    for i, cause in enumerate(shared, 1):
        print(f"\n{i}. {cause['rc_id']}  {cause['name']}  [{cause['system']}]")
        print(f"   Severity: {name(cause['severity'])} (score {cause['severity_score']}, highest bug "
              f"{name(cause['highest_bug_severity'])}) · {_plural(cause['bug_count'], 'bug')} · "
              f"{_plural(cause['report_count'], 'report')}")
        for bug in cause["bugs"]:
            flag = "  (uncertain)" if bug["uncertain"] else "  (set by hand)" if bug["severity_source"] == "given" else ""
            print(f"     {name(bug['severity']):<9}  {bug['bug_id']}  {bug['title']}  - "
                  f"{_plural(bug['report_count'], 'report')}{flag}")
    if single:
        print(f"\nSingle-bug hypotheses: {len(single)}")
        for cause in single:
            bug = cause["bugs"][0]
            print(f"     {name(bug['severity']):<9}  {cause['rc_id']}  {cause['name']}  <- {bug['bug_id']} {bug['title']}")
    if output["unknown"]:
        print(f"\nUnknown root cause: {_plural(len(output['unknown']), 'bug')}")
        for bug in output["unknown"]:
            print(f"     {name(bug['severity']):<9}  {bug['bug_id']}  {bug['title']}")


def write_markdown(output, path):
    shared = [c for c in output["root_causes"] if c["bug_count"] >= 2]
    single = [c for c in output["root_causes"] if c["bug_count"] == 1]
    lines = ["# Root causes with severity", "",
             f"Game: {output.get('game') or '-'} · classifier: `{output['classifier']}` · "
             f"{datetime.now():%Y-%m-%d %H:%M}", "",
             "| # | Root cause | Severity | Score | Highest bug | Bugs | Reports |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {i} | {c['rc_id']} {c['name']} | **{name(c['severity'])}** | {c['severity_score']} | "
              f"{name(c['highest_bug_severity'])} | {c['bug_count']} | {c['report_count']} |"
              for i, c in enumerate(shared, 1)]
    bug_header = ["| Severity | Bug | Title | Reports | Confidence |", "|---|---|---|---|---|"]

    def bug_row(b):
        note = " (uncertain)" if b["uncertain"] else " (set by hand)" if b["severity_source"] == "given" else ""
        return (f"| {name(b['severity'])}{note} | {b['bug_id']} | {b['title']} | {b['report_count']} | "
                f"{b['severity_confidence']:.2f} |")

    for i, c in enumerate(shared, 1):
        lines += ["", f"## {i}. {c['rc_id']} · {c['name']} — {name(c['severity'])}", "",
                  f"Score {c['severity_score']} (1 = LOW … 4 = VERY HIGH, average of its bugs) · "
                  f"{_plural(c['bug_count'], 'bug')} · {_plural(c['report_count'], 'report')}", ""] + bug_header
        lines += [bug_row(b) for b in c["bugs"]]
    if single:
        lines += ["", f"## Single-bug hypotheses · {len(single)}", ""] + bug_header
        lines += [bug_row(c["bugs"][0]) for c in single]
    if output["unknown"]:
        lines += ["", f"## Unknown root cause · {_plural(len(output['unknown']), 'bug')}", ""] + bug_header
        lines += [bug_row(b) for b in output["unknown"]]
    lines += ["", "_To correct a severity, add `bug_id,severity` to `data/severity_overrides.csv` and run again._"]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Run Stage 4: add severity to bugs and root causes")
    parser.add_argument("--input", help="Stage 3 results (default: found automatically)")
    parser.add_argument("--stage2", help="Stage 2 bugs, for the report texts (default: the file Stage 3 used)")
    parser.add_argument("--classifier", default=config.MODELS_DIR / "tfidf", help="Folder of a trained classifier")
    parser.add_argument("--out", default=config.OUTPUT_FILE, help="Where to save the results (JSON file)")
    args = parser.parse_args()

    # 1. Find and read Stage 3's list, and the Stage 2 reports behind it
    input_file = Path(args.input) if args.input else find_stage3_results()
    stage3 = json.loads(input_file.read_text(encoding="utf-8"))
    stage2_bugs, stage2_file = load_stage2_reports(stage3, args.stage2)
    overrides = load_overrides()
    print(f"Stage 3 results: {input_file.resolve()}\nReport texts from: {stage2_file.resolve()}")
    print(f"{len(stage3['bugs'])} bugs, {len(stage3['root_causes'])} root causes"
          + (f", {len(overrides)} severities set by hand" if overrides else ""))

    # 2. Severity for every bug
    severities = classify_bugs(load_classifier(args.classifier), stage3["bugs"], stage2_bugs, overrides)

    # 3. The same list, with severity on every bug and every root cause
    def with_severity(bug):
        return {**bug, **severities[bug["bug_id"]]}

    root_causes = []
    for cause in stage3["root_causes"]:
        bugs = [with_severity(b) for b in cause["bugs"]]
        root_causes.append({**{k: v for k, v in cause.items() if k != "bugs"}, **root_cause_severity(bugs),
                            "bugs": bugs})
    output = {"game": stage3.get("game"), "source": str(input_file.resolve()), "classifier": str(args.classifier),
              "game_rules": config.USE_GAME_RULES, "updated": datetime.now().isoformat(timespec="seconds"),
              "root_causes": root_causes,
              "unknown": [with_severity(b) for b in stage3["unknown"]],
              "bugs": [with_severity(b) for b in stage3["bugs"]]}

    # 4. Show in the terminal...
    print_list(output)
    uncertain = sum(b["uncertain"] for b in output["bugs"])
    if uncertain:
        print(f"\n{_plural(uncertain, 'bug')} marked uncertain (confidence < {config.CONFIDENCE_THRESHOLD}): "
              f"check them, and correct any in {config.OVERRIDES_FILE.name}")

    # ...and save: the list (input for Stage 5) and a readable page.
    out_file = Path(args.out)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown(output, out_file.with_suffix(".md"))
    print(f"\nSaved to {out_file.resolve()}\nReadable version: {out_file.with_suffix('.md').resolve()}")


if __name__ == "__main__":
    main()
