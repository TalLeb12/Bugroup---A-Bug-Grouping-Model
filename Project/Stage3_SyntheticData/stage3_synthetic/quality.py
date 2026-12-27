"""
Step 3: quality control for the synthetic data (proposal, slide 18).

    1. Near-identical filter: drop bugs whose reports copy another bug's report,
       and reports that copy another report of the same bug
    2. LLM check (ideally a different model from the generator):
       does the cause fit? do the reports match the bug? does a report leak the cause?
    3. Human review: a random sample is written to a CSV to check by hand
"""
import csv
import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import config
from .llm_json import LLMError, ask_json
from .prompts import CHECK_SYSTEM, check_messages
from .schema import QualityCheck

SAME_BUG_COPY_THRESHOLD = 0.95   # two reports of one bug this similar are a copy, not a rewrite


def drop_near_duplicates(bugs):
    """Returns (kept_bugs, dropped). Earlier bugs win."""
    texts = [r["report"] for bug in bugs for r in bug["reports"]]
    if len(texts) < 2:
        return bugs, []
    owner = [i for i, bug in enumerate(bugs) for _ in bug["reports"]]
    similarity = cosine_similarity(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform(texts))

    kept, dropped, kept_rows = [], [], []
    row = 0
    for i, bug in enumerate(bugs):
        rows = list(range(row, row + len(bug["reports"])))
        row += len(bug["reports"])

        # Another bug already has (almost) the same report -> this bug adds nothing.
        clash = next(((r, k) for r in rows for k in kept_rows
                      if similarity[r, k] >= config.NEAR_DUPLICATE_THRESHOLD), None)
        if clash:
            other = bugs[owner[clash[1]]]["bug_id"]
            dropped.append({"bug_id": bug["bug_id"], "title": bug["title"],
                            "why": f"near-identical to {other} (similarity {similarity[clash]:.2f})"})
            continue

        # Reports of this bug that copy each other: keep the first.
        unique = []
        for r in rows:
            if all(similarity[r, u] < SAME_BUG_COPY_THRESHOLD for u in unique):
                unique.append(r)
        bug = {**bug, "reports": [bug["reports"][r - rows[0]] for r in unique]}
        kept.append(bug)
        kept_rows += unique
    return kept, dropped


def check_bugs(client, root_causes, bugs, cache_file):
    """
    Ask the checker LLM about every bug. Answers are saved to `cache_file` as
    they come, so a stopped run continues where it was. Returns {bug_id: check dict or None}.
    """
    cache_file = Path(cache_file)
    checks = {}
    if cache_file.exists():
        for line in cache_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                checks[item["bug_id"]] = item["check"]

    todo = [bug for bug in bugs if bug["bug_id"] not in checks]
    with open(cache_file, "a", encoding="utf-8") as f:
        for n, bug in enumerate(todo, 1):
            print(f"\r  checking {n}/{len(todo)}", end="", flush=True)
            try:
                check = ask_json(client, CHECK_SYSTEM, check_messages(root_causes, bug), QualityCheck).model_dump()
            except LLMError:
                check = None   # could not check; kept, but marked
            checks[bug["bug_id"]] = check
            f.write(json.dumps({"bug_id": bug["bug_id"], "check": check}, ensure_ascii=False) + "\n")
    if todo:
        print()
    return checks


def cause_counts(bug) -> bool:
    """
    Is the "cause fits" answer used to drop this bug? Not for standalone bugs: with broad
    root causes ("Rendering and world generation") a checker can always imagine one that
    might explain a one-off bug, and every standalone bug got dropped. They are kept if the
    reports are fine; check them in review_sample.csv.
    """
    return bug["kind"] != "standalone"


def passes(check, bug) -> bool:
    cause_ok = check["cause_fits"] or not cause_counts(bug)
    return cause_ok and check["reports_match_bug"] and not check["reports_leak_cause"]


def apply_checks(bugs, checks):
    """Returns (kept_bugs, dropped). A bug the checker could not answer about is kept and marked."""
    kept, dropped = [], []
    for bug in bugs:
        check = checks.get(bug["bug_id"])
        if check is not None and not passes(check, bug):
            failed = [name for name, bad in [("cause does not fit", not check["cause_fits"] and cause_counts(bug)),
                                             ("reports do not match", not check["reports_match_bug"]),
                                             ("report leaks the cause", check["reports_leak_cause"])] if bad]
            dropped.append({"bug_id": bug["bug_id"], "title": bug["title"],
                            "why": f"{', '.join(failed)}: {check['reason']}"})
            continue
        kept.append({**bug, "quality_check": check})
    return kept, dropped


def write_review_sample(bugs, root_causes, path, size, rng):
    """A random sample, one row per report, with an empty column to fill in by hand."""
    names = {c["id"]: c["name"] for c in root_causes}
    sample = rng.sample(bugs, min(size, len(bugs)))
    with open(path, "w", newline="", encoding="utf-8-sig") as f:   # -sig so Excel opens it right
        writer = csv.writer(f)
        writer.writerow(["bug_id", "kind", "title", "root_causes", "evidence", "persona", "report",
                         "ok? (yes/no + note)"])
        for bug in sample:
            causes = " + ".join(names[c] for c in bug["root_causes"]) or "none (standalone)"
            for report in bug["reports"]:
                writer.writerow([bug["bug_id"], bug["kind"], bug["title"], causes, bug["evidence"],
                                 report["persona"], report["report"], ""])
