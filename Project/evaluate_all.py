"""
Test the whole pipeline on the end-to-end test set (test_dataset/), and score every stage.

    python evaluate_all.py                       (run all five stages, then score)
    python evaluate_all.py --backend claude      (the LLM for stages 1, 2 and 3)
    python evaluate_all.py --game minecraft      (the game whose trained Stage 3 classifier to use; default minecraft)
    python evaluate_all.py --stage3-zero-shot    (Stage 3 without training: classify into the test set's own root causes)
    python evaluate_all.py --score-only test_dataset/runs/2026-12-26_1400   (score an earlier run again)

Build the test set first:  cd test_dataset ; python collect_test_data.py ; python build_test_set.py

Every run gets its own folder, test_dataset/runs/<date_time>/, with each stage's output and log, so
your normal results in the Stage folders are not touched. The stages run exactly as in
run_pipeline.py: each gets the previous stage's real output, so mistakes carry forward.

What is scored (each stage on what actually reached it, plus what was lost on the way):
    1 Triage        label of every report: accuracy, macro-F1, confusion matrix
    2 Merging       reports of the same bug merged: pair precision / recall / F1, split and mixed bugs
    3 Root causes   connected pairs put under the same root cause; unrelated pairs kept apart
    4 Severity      severity per bug against Mojang Priority: accuracy, macro-F1, within one level
    5 Urgency       ranking against Mojang's (priority, then votes): Spearman, and how many of the
                    10 most urgent bugs the pipeline put in its own top 10
Writes evaluation.md (read this), evaluation.json, and one CSV of mistakes per stage, in the run folder.
"""
import argparse
import hashlib
import csv
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
TEST = PROJECT / "test_dataset"
KEYS_FILE = PROJECT / "api_keys.env"
LABELS = ["valid_bug", "spam", "missing_info"]
LEVELS = ["low", "medium", "high", "very_high"]
LEVEL = {name: i for i, name in enumerate(LEVELS)}


# ====================================================================== running the pipeline
def load_api_keys():
    if not KEYS_FILE.exists():
        return
    for line in KEYS_FILE.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip().strip('"').strip("'")
        if value and not os.environ.get(key.strip()):
            os.environ[key.strip()] = value


def first_trained(stage: int, names: list[str]) -> Path:
    for name in names:
        folder = PROJECT / f"Stage{stage}" / "saved_models" / name
        if (folder / "bugroup_meta.json").exists():
            return folder
    raise SystemExit(f"Stage {stage}: none of these trained models found in saved_models/: {', '.join(names)}")


def commands(run: Path, args) -> dict:
    py = sys.executable
    backend = ["--backend", args.backend] if args.backend else []
    stage1 = args.stage1 or first_trained(1, ["minecraft_transformer", "minecraft_baseline", "transformer", "baseline"])
    stage2 = args.stage2 or first_trained(2, ["bge_base_finetuned", "transformer", "bge_base_pretrained", "baseline"])
    stage4 = args.stage4 or first_trained(4, ["transformer", "tfidf"])
    # Default: the classifier trained on the synthetic data, with its own catalog. Its causes have other names than
    # the test's, so it is scored on pairs only: linked bugs under one root cause, unrelated bugs apart.
    if args.stage3_zero_shot:
        stage3_mode = ["--catalog", str(TEST / "root_causes_catalog.json"), "--zero-shot", "--game", args.game or "minecraft"]
    else:
        stage3_mode = ["--game", args.game or "minecraft"]
    return {
        1: [py, "stage1_triage.py", "--file", str(run / "reports.txt"), "--classifier", str(stage1),
            "--out", str(run / "stage1.json")] + backend,
        2: [py, "stage2_merge.py", "--input", str(run / "stage1.json"), "--embedder", str(stage2),
            "--store", str(run / "stage2_bugs.json"), "--fresh"] + backend,
        3: [py, "stage3_root_cause.py", "--input", str(run / "stage2_bugs.json"), "--store", str(run / "stage3.json"),
            "--fresh"] + stage3_mode + backend,
        4: [py, "stage4_severity.py", "--input", str(run / "stage3.json"), "--stage2", str(run / "stage2_bugs.json"),
            "--classifier", str(stage4), "--out", str(run / "stage4.json")],
        5: [py, "stage5_urgency.py", "--input", str(run / "stage4.json"), "--out", str(run / "stage5.json")],
    }


def run_pipeline(run: Path, reports: list[dict], args):
    load_api_keys()
    (run / "reports.txt").write_text("\n".join(r["text"] for r in reports) + "\n", encoding="utf-8")
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    plan = commands(run, args)
    (run / "commands.json").write_text(json.dumps({n: c for n, c in plan.items()}, indent=2), encoding="utf-8")
    for n, command in plan.items():
        print(f"\n=== Stage {n} ===\n  {' '.join(command[1:])}")
        with open(run / f"stage{n}.log", "w", encoding="utf-8") as log:
            process = subprocess.Popen(command, cwd=PROJECT / f"Stage{n}", env=env, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
            last = ""
            for line in process.stdout:
                log.write(line)
                if line.strip():
                    last = line.rstrip()
                    print(f"\r  {last[:110]:<110}", end="", flush=True)
            process.wait()
        print()
        if process.returncode != 0:
            raise SystemExit(f"Stage {n} failed (last line: {last}). Full output: {run / f'stage{n}.log'}")


# ====================================================================== reading
def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fields=None):
    fields = fields or (list(rows[0]) if rows else ["empty"])
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


# ====================================================================== small metrics
def f1(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def macro_f1(truth, predicted, labels):
    scores = []
    for label in labels:
        tp = sum(t == label and p == label for t, p in zip(truth, predicted))
        fp = sum(t != label and p == label for t, p in zip(truth, predicted))
        fn = sum(t == label and p != label for t, p in zip(truth, predicted))
        if tp + fn:
            scores.append(f1(tp, fp, fn)[2])
    return sum(scores) / len(scores) if scores else 0.0


def ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return out


def spearman(x, y):
    if len(x) < 3:
        return float("nan")
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sx = sum((a - mx) ** 2 for a in rx) ** 0.5
    sy = sum((b - my) ** 2 for b in ry) ** 0.5
    return cov / (sx * sy) if sx and sy else float("nan")


def confusion(truth, predicted, labels):
    table = {t: Counter() for t in labels}
    for t, p in zip(truth, predicted):
        table.setdefault(t, Counter())[p] += 1
    return {t: {p: table[t][p] for p in labels} for t in table}


# ====================================================================== scoring
def load_catalog_ids(path: Path) -> list:
    causes = load_json(path)
    return causes.get("catalog", causes) if isinstance(causes, dict) else causes


def score(run: Path) -> dict:
    reports = read_csv(TEST / "test_reports.csv")
    truth_bugs = {b["bug"]: b for b in read_csv(TEST / "truth_bugs.csv")}
    pairs = read_csv(TEST / "root_cause_pairs.csv")
    by_id = {r["report_id"]: r for r in reports}
    result, mistakes = {}, {}

    # ---- Stage 1: one result per input line, in order
    stage1 = load_json(run / "stage1.json")
    if len(stage1) != len(reports):
        raise SystemExit(f"Stage 1 has {len(stage1)} results for {len(reports)} reports")
    text_to_ids = defaultdict(list)
    for r, s in zip(reports, stage1):
        r["predicted"], r["decision"] = s["predicted_label"], s["decision"]
        text_to_ids[s["report"]].append(r["report_id"])
    truth = [r["label"] for r in reports]
    predicted = [r["predicted"] for r in reports]
    valid = [r for r in reports if r["label"] == "valid_bug"]
    result["stage1"] = {
        "reports": len(reports),
        "accuracy": sum(t == p for t, p in zip(truth, predicted)) / len(reports),
        "macro_f1": macro_f1(truth, predicted, LABELS),
        "confusion": confusion(truth, predicted, LABELS),
        "valid_bugs_accepted": sum(r["decision"] == "accepted" for r in valid) / max(len(valid), 1),
        "spam_rejected": sum(r["decision"] == "rejected" for r in reports if r["label"] == "spam")
                         / max(sum(r["label"] == "spam" for r in reports), 1),
        "missing_info_to_review": sum(r["decision"] == "review" for r in reports if r["label"] == "missing_info")
                                  / max(sum(r["label"] == "missing_info" for r in reports), 1),
        "non_bugs_accepted": sum(r["decision"] == "accepted" for r in reports if r["label"] != "valid_bug"),
    }
    mistakes["stage1"] = [{"report_id": r["report_id"], "truth": r["label"], "predicted": r["predicted"],
                           "decision": r["decision"], "source": r["source"], "text": r["text"][:300]}
                          for r in reports if r["predicted"] != r["label"]]

    # ---- Stage 2: which pipeline bug each report ended up in
    stage2 = load_json(run / "stage2_bugs.json")["bugs"]
    report_bug = {}
    for bug in stage2:
        for item in bug["reports"]:
            ids = text_to_ids.get(item["report"], [])
            free = [i for i in ids if i not in report_bug]
            if free:
                report_bug[free[0]] = bug["bug_id"]
    reached = [r for r in valid if r["report_id"] in report_bug]
    tp = fp = fn = 0
    for i, a in enumerate(reached):
        for b in reached[i + 1:]:
            same_truth, same_pipe = a["bug"] == b["bug"], report_bug[a["report_id"]] == report_bug[b["report_id"]]
            tp += same_truth and same_pipe
            fp += same_pipe and not same_truth
            fn += same_truth and not same_pipe
    p, rcl, f = f1(tp, fp, fn)
    pipe_members = defaultdict(list)
    for rid, bug_id in report_bug.items():
        pipe_members[bug_id].append(by_id[rid])
    pipe_to_truth = {}
    for bug_id, members in pipe_members.items():
        votes = Counter(m["bug"] for m in members if m["bug"])
        pipe_to_truth[bug_id] = votes.most_common(1)[0][0] if votes else None
    truth_to_pipe = {}
    for truth_bug in truth_bugs:
        holders = Counter(report_bug[r["report_id"]] for r in reached if r["bug"] == truth_bug)
        if holders:
            truth_to_pipe[truth_bug] = holders.most_common(1)[0][0]
    multi = [b for b in truth_bugs if sum(r["bug"] == b for r in reports) >= 2]
    split = [b for b in multi if len({report_bug[r["report_id"]] for r in reached if r["bug"] == b}) > 1]
    mixed = [bid for bid, m in pipe_members.items() if len({x["bug"] for x in m if x["bug"]}) > 1]
    result["stage2"] = {
        "valid_reports_reached": len(reached), "valid_reports": len(valid),
        "bugs_found": len(truth_to_pipe), "bugs": len(truth_bugs), "pipeline_bugs": len(stage2),
        "pair_precision": p, "pair_recall": rcl, "pair_f1": f, "same_bug_pairs": tp + fn,
        "bugs_with_2plus_reports": len(multi), "bugs_split": len(split), "pipeline_bugs_mixing_bugs": len(mixed),
    }
    mistakes["stage2"] = (
        [{"kind": "split (not merged)", "truth_bug": b, "pipeline_bugs": " ".join(sorted(
            {report_bug[r["report_id"]] for r in reached if r["bug"] == b})), "title": truth_bugs[b]["title"]} for b in split]
        + [{"kind": "wrong merge", "pipeline_bugs": bid, "truth_bug": " ".join(sorted({x["bug"] for x in pipe_members[bid] if x["bug"]})),
            "title": "; ".join(x["text"][:60] for x in pipe_members[bid])} for bid in mixed])

    # ---- Stage 3: root causes of each pipeline bug
    stage3 = load_json(run / "stage3.json")
    causes_of = defaultdict(set)
    for cause in stage3["root_causes"]:
        for bug in cause["bugs"]:
            causes_of[bug["bug_id"]].add(cause["rc_id"])
    pair_rows = []
    for pair in pairs:
        a, b = truth_to_pipe.get(pair["bug_a"]), truth_to_pipe.get(pair["bug_b"])
        if not a or not b:
            together = None
        else:
            together = a == b or bool(causes_of[a] & causes_of[b])
        pair_rows.append({**pair, "pipeline_a": a or "", "pipeline_b": b or "",
                          "causes_a": " ".join(sorted(causes_of.get(a, []))) or ("Unknown" if a else "not reached"),
                          "causes_b": " ".join(sorted(causes_of.get(b, []))) or ("Unknown" if b else "not reached"),
                          "together": "" if together is None else int(together)})
    conn = [r for r in pair_rows if r["connected"] == "1"]
    unrel = [r for r in pair_rows if r["connected"] == "0"]
    conn_reached = [r for r in conn if r["together"] != ""]
    unrel_reached = [r for r in unrel if r["together"] != ""]
    rc_bugs = [b for b, t in truth_bugs.items() if t["root_cause"]]
    # "Right root cause" only means something when Stage 3 chose from the test set's own catalog
    test_ids = {c["rc_id"] for c in load_catalog_ids(TEST / "root_causes_catalog.json")}
    used_ids = {c["rc_id"] for c in (stage3.get("catalog") or stage3["root_causes"])}
    test_catalog = bool(used_ids & test_ids) if used_ids else False
    rc_right = [b for b in rc_bugs if truth_to_pipe.get(b) and truth_bugs[b]["root_cause"] in causes_of[truth_to_pipe[b]]]
    reached_bugs = set(truth_to_pipe.values())
    sizes = Counter(rc for b in reached_bugs for rc in causes_of[b])
    result["stage3"] = {
        "connected_pairs": len(conn), "connected_pairs_reached": len(conn_reached),
        "connected_together": sum(r["together"] == 1 for r in conn_reached) / max(len(conn_reached), 1),
        "connected_together_of_all": sum(r["together"] == 1 for r in conn) / max(len(conn), 1),
        "unrelated_pairs": len(unrel), "unrelated_pairs_reached": len(unrel_reached),
        "unrelated_wrongly_together": sum(r["together"] == 1 for r in unrel_reached) / max(len(unrel_reached), 1),
        "catalog": "test set" if test_catalog else "trained",
        "root_cause_bugs": len(rc_bugs),
        "right_root_cause": len(rc_right) / max(len(rc_bugs), 1) if test_catalog else None,
        "unknown_rate": sum(1 for b in reached_bugs if not causes_of[b]) / max(len(reached_bugs), 1),
        "causes_used": len(sizes),
        "biggest_cause_share": max(sizes.values()) / max(len(reached_bugs), 1) if sizes else 0.0,
    }
    mistakes["stage3"] = pair_rows

    # ---- Stage 4: severity per bug against Mojang Priority
    stage4 = {b["bug_id"]: b for b in load_json(run / "stage4.json")["bugs"]}
    rows4 = []
    for truth_bug, pipe in truth_to_pipe.items():
        want = truth_bugs[truth_bug]["severity"]
        if want and pipe in stage4:
            rows4.append({"truth_bug": truth_bug, "pipeline_bug": pipe, "truth": want, "predicted": stage4[pipe]["severity"],
                          "mojang_priority": truth_bugs[truth_bug]["mojang_priority"], "title": truth_bugs[truth_bug]["title"]})
    t4, p4 = [r["truth"] for r in rows4], [r["predicted"] for r in rows4]
    result["stage4"] = {
        "bugs_scored": len(rows4),
        "accuracy": sum(a == b for a, b in zip(t4, p4)) / max(len(rows4), 1),
        "macro_f1": macro_f1(t4, p4, LEVELS),
        "within_one_level": sum(abs(LEVEL[a] - LEVEL.get(b, -9)) <= 1 for a, b in zip(t4, p4)) / max(len(rows4), 1),
        "confusion": confusion(t4, p4, LEVELS),
    }
    mistakes["stage4"] = [r for r in rows4 if r["truth"] != r["predicted"]]

    # ---- Stage 5: the ranking against Mojang's
    stage5 = {b["bug_id"]: b for b in load_json(run / "stage5.json")["bugs"]}
    rows5 = []
    for truth_bug, pipe in truth_to_pipe.items():
        rank = truth_bugs[truth_bug]["urgency_rank"]
        if rank and pipe in stage5:
            rows5.append({"truth_bug": truth_bug, "pipeline_bug": pipe, "truth_rank": int(rank),
                          "urgency": stage5[pipe]["urgency"], "baseline": stage5[pipe].get("baseline_score"),
                          "title": truth_bugs[truth_bug]["title"]})
    rows5.sort(key=lambda r: -r["urgency"])
    for n, r in enumerate(rows5, 1):
        r["pipeline_rank"] = n
    top_truth = {r["truth_bug"] for r in sorted(rows5, key=lambda r: r["truth_rank"])[:10]}
    top_pipe = {r["truth_bug"] for r in rows5[:10]}
    result["stage5"] = {
        "bugs_scored": len(rows5),
        "spearman": spearman([r["urgency"] for r in rows5], [-r["truth_rank"] for r in rows5]),
        "spearman_baseline": spearman([r["baseline"] or 0 for r in rows5], [-r["truth_rank"] for r in rows5]),
        "top10_overlap": len(top_truth & top_pipe), "top10_of": min(10, len(rows5)),
    }
    mistakes["stage5"] = rows5
    return result, mistakes


# ====================================================================== the report
def pct(x):
    return "-" if x is None or x != x else f"{x:.0%}"


def num(x):
    return "-" if x is None or x != x else f"{x:.3f}"


def write_report(run: Path, result: dict, mistakes: dict, meta: dict):
    s1, s2, s3, s4, s5 = (result[f"stage{n}"] for n in range(1, 6))
    for n, rows in mistakes.items():
        write_csv(run / f"{n}_{'pairs' if n == 'stage3' else 'ranking' if n == 'stage5' else 'mistakes'}.csv", rows)
    (run / "evaluation.json").write_text(json.dumps({"meta": meta, **result}, indent=2, default=str), encoding="utf-8")

    def table(conf, labels):
        lines = ["| truth \\ predicted | " + " | ".join(labels) + " |", "|---" * (len(labels) + 1) + "|"]
        lines += [f"| {t} | " + " | ".join(str(conf.get(t, {}).get(p, 0)) for p in labels) + " |" for t in labels]
        return lines

    md = [f"# End-to-end evaluation", "", f"Run `{run.name}`, {meta['date']}. Test set: {s1['reports']} reports, "
          f"{s2['bugs']} bugs. Each stage got the previous stage's real output.", "",
          "## Summary", "", "| Stage | Main score | Also |", "|---|---|---|",
          f"| 1 Triage | macro-F1 **{num(s1['macro_f1'])}** | accuracy {pct(s1['accuracy'])}; "
          f"{pct(s1['valid_bugs_accepted'])} of valid bugs passed on |",
          f"| 2 Merging | pair F1 **{num(s2['pair_f1'])}** | precision {num(s2['pair_precision'])}, recall "
          f"{num(s2['pair_recall'])}; {s2['bugs_found']}/{s2['bugs']} bugs found |",
          f"| 3 Root causes | connected pairs together **{pct(s3['connected_together'])}** | unrelated pairs wrongly "
          f"together {pct(s3['unrelated_wrongly_together'])}; "
          + (f"right root cause {pct(s3['right_root_cause'])} |" if s3.get("right_root_cause") is not None
             else f"{s3.get('causes_used', '-')} causes used (trained catalog) |"),
          f"| 4 Severity | macro-F1 **{num(s4['macro_f1'])}** | accuracy {pct(s4['accuracy'])}; within one level "
          f"{pct(s4['within_one_level'])} ({s4['bugs_scored']} bugs) |",
          f"| 5 Urgency | Spearman **{num(s5['spearman'])}** | baseline N x S {num(s5['spearman_baseline'])}; "
          f"top 10: {s5['top10_overlap']} of {s5['top10_of']} |", "",
          f"**End to end:** of the {s5['top10_of']} most urgent bugs (Mojang Priority, then votes), the pipeline put "
          f"**{s5['top10_overlap']}** in its own top {s5['top10_of']}.", "",
          "## 1 Triage", "", *table(s1["confusion"], LABELS), "",
          f"- Valid bugs passed on to Stage 2: {pct(s1['valid_bugs_accepted'])}. The others never reach the later stages.",
          f"- Spam rejected: {pct(s1['spam_rejected'])}. Missing info sent to review: {pct(s1['missing_info_to_review'])}.",
          f"- Not-bugs passed on as bugs: {s1['non_bugs_accepted']}.", "",
          "## 2 Merging", "",
          f"- {s2['valid_reports_reached']} of {s2['valid_reports']} valid reports reached Stage 2; "
          f"they became {s2['pipeline_bugs']} bugs (the truth: {s2['bugs_found']} different bugs among them).",
          f"- Pairs of reports of the same bug: {s2['same_bug_pairs']}. Precision {num(s2['pair_precision'])}, "
          f"recall {num(s2['pair_recall'])}.",
          f"- Of {s2['bugs_with_2plus_reports']} bugs with 2+ reports, {s2['bugs_split']} were split. "
          f"{s2['pipeline_bugs_mixing_bugs']} pipeline bugs mix reports of different bugs.", "",
          "## 3 Root causes", "",
          f"- Connected pairs (Mojang links, same category): {s3['connected_pairs']}; both bugs reached Stage 3 in "
          f"{s3['connected_pairs_reached']}. Put under the same root cause: {pct(s3['connected_together'])} "
          f"({pct(s3['connected_together_of_all'])} of all, counting lost bugs as misses).",
          f"- Unrelated pairs (different category, no link): {s3['unrelated_pairs']}; wrongly together: "
          f"{pct(s3['unrelated_wrongly_together'])}.",
          (f"- Bugs of a known root cause put under exactly that one: {pct(s3['right_root_cause'])} of {s3['root_cause_bugs']}."
           if s3.get("right_root_cause") is not None else
           "- Catalog: the trained classifier's own root causes. Their names differ from the test's, so only the "
           "pairs above are scored (not whether a bug got the right name)."),
          f"- Root causes used: {s3.get('causes_used', '-')}; the biggest holds {pct(s3.get('biggest_cause_share'))} "
          "of the bugs that reached Stage 3 (if one cause holds almost all, the pair scores mean little).",
          f"- Bugs left Unknown: {pct(s3['unknown_rate'])}.", "",
          "## 4 Severity", "", *table(s4["confusion"], LEVELS), "",
          "## 5 Urgency", "",
          f"- {s5['bugs_scored']} bugs with a Mojang Priority reached Stage 5. Spearman with Mojang's order: "
          f"{num(s5['spearman'])} (baseline N x S: {num(s5['spearman_baseline'])}).", "",
          "## Files", "", "- stage1_mistakes.csv, stage2_mistakes.csv, stage3_pairs.csv, stage4_mistakes.csv, "
          "stage5_ranking.csv: every mistake, to group by cause.",
          "- stage1.log ... stage5.log: what each stage printed.", ""]
    (run / "evaluation.md").write_text("\n".join(md), encoding="utf-8")
    print("\n" + "\n".join(md[4:15]))
    print(f"\nFull report: {run / 'evaluation.md'}")


# The numbers --compare puts side by side: (stage, key in evaluation.json, what it means, higher is better;
# None: neither)
COMPARE_ROWS = [
    ("stage1", "macro_f1", "Stage 1 macro-F1", True),
    ("stage1", "accuracy", "Stage 1 accuracy", True),
    ("stage1", "valid_bugs_accepted", "Stage 1 valid bugs accepted", True),
    ("stage1", "spam_rejected", "Stage 1 spam rejected", True),
    ("stage1", "missing_info_to_review", "Stage 1 missing info sent to review", True),
    ("stage2", "valid_reports_reached", "Stage 2 valid reports reached", True),
    ("stage2", "pair_f1", "Stage 2 pair F1", True),
    ("stage2", "bugs_split", "Stage 2 bugs split", False),
    ("stage3", "connected_together_of_all", "Stage 3 linked pairs together (of all 59)", True),
    ("stage3", "unrelated_wrongly_together", "Stage 3 unrelated pairs wrongly together", False),
    ("stage3", "right_root_cause", "Stage 3 right root cause (test catalog only)", True),
    ("stage3", "causes_used", "Stage 3 root causes used", None),
    ("stage3", "biggest_cause_share", "Stage 3 share of bugs in the biggest cause", False),
    ("stage4", "macro_f1", "Stage 4 macro-F1", True),
    ("stage4", "within_one_level", "Stage 4 within one level", True),
    ("stage5", "spearman", "Stage 5 Spearman", True),
]


def test_fingerprint() -> str:
    reports = read_csv(TEST / "test_reports.csv")
    return hashlib.sha256("".join(r["text"] for r in reports).encode()).hexdigest()[:12]


def compare(run_a: Path, run_b: Path):
    """Two runs side by side, written to runs/compare_<A>_vs_<B>.md."""
    a, b = (load_json(r / "evaluation.json") for r in (run_a, run_b))
    fmt = lambda v: "" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))
    md = [f"# {run_a.name} vs {run_b.name}", ""]
    fa, fb = a.get("meta", {}).get("test_set"), b.get("meta", {}).get("test_set")
    if fa != fb:
        md += [f"Note: the runs used different test sets ({fa or 'unknown'} and {fb or 'unknown'}), "
               "so the numbers are not a fair comparison.", ""]
    md += [f"| | {run_a.name} | {run_b.name} | Change |", "|---|---|---|---|"]
    for stage, key, label, higher in COMPARE_ROWS:
        va, vb = a.get(stage, {}).get(key), b.get(stage, {}).get(key)
        change = ""
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
            diff = vb - va
            better = None if higher is None else (diff > 0 if higher else diff < 0)
            shown = f"{diff:+d}" if isinstance(diff, int) else f"{diff:+.3f}"
            change = "same" if abs(diff) < 1e-9 else (shown if better is None else f"{shown} ({'better' if better else 'worse'})")
        md.append(f"| {label} | {fmt(va)} | {fmt(vb)} | {change} |")
    out = run_b.parent / f"compare_{run_a.name}_vs_{run_b.name}.md"
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\nSaved: {out}")


def main():
    parser = argparse.ArgumentParser(description="Test the whole pipeline on the end-to-end test set")
    parser.add_argument("--backend", choices=["ollama", "claude", "openai"], default=None)
    parser.add_argument("--game", default=None, help="Stage 3: the game whose trained classifier to use (default: minecraft)")
    parser.add_argument("--stage3-zero-shot", action="store_true",
                        help="Stage 3 without training, into the test set's own root causes (also scores the right name)")
    parser.add_argument("--stage1", default=None, help="Stage 1 classifier folder (default: best trained)")
    parser.add_argument("--stage2", default=None, help="Stage 2 embedder folder (default: best trained)")
    parser.add_argument("--stage4", default=None, help="Stage 4 classifier folder (default: best trained)")
    parser.add_argument("--name", default=None, help="Run folder name (default: date and time)")
    parser.add_argument("--score-only", default=None, help="Score an earlier run folder again, without running")
    parser.add_argument("--compare", nargs=2, metavar=("RUN_A", "RUN_B"), default=None,
                        help="Show two earlier runs side by side (folder names under test_dataset/runs, or paths)")
    args = parser.parse_args()

    if args.compare:
        runs = [Path(r) if Path(r).is_dir() else TEST / "runs" / r for r in args.compare]
        for r in runs:
            if not (r / "evaluation.json").exists():
                raise SystemExit(f"No evaluation.json in {r}")
        return compare(*runs)

    for name in ("test_reports.csv", "truth_bugs.csv", "root_cause_pairs.csv", "root_causes_catalog.json"):
        if not (TEST / name).exists():
            raise SystemExit(f"Missing test_dataset/{name}. Build the test set first (see test_dataset/README.md).")

    if args.score_only:
        run = Path(args.score_only).resolve()
    else:
        run = TEST / "runs" / (args.name or datetime.now().strftime("%Y-%m-%d_%H%M"))
        run.mkdir(parents=True, exist_ok=False)
        run_pipeline(run, read_csv(TEST / "test_reports.csv"), args)
    result, mistakes = score(run)
    meta = {"date": datetime.now().isoformat(timespec="seconds"), "run": str(run), "test_set": test_fingerprint()}
    if (run / "commands.json").exists():
        meta["commands"] = load_json(run / "commands.json")
    write_report(run, result, mistakes, meta)


if __name__ == "__main__":
    main()
