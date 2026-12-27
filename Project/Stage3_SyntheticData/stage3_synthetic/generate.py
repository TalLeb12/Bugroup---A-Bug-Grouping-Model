"""
Step 2: root causes -> bugs, each with player reports.

Three kinds of bugs, as in the proposal (slides 6 and 13):
    single      caused by one root cause
    multi       caused by two root causes together (a bug can belong to several)
    standalone  caused by none of them -> the expected Stage 3 answer is Unknown

We decide how many reports each bug gets and in which player voice, so the
variety does not depend on the LLM's mood.
"""
import config
from .llm_json import LLMError, ask_json
from .prompts import bug_system, multi_cause_messages, single_cause_messages, standalone_messages
from .schema import BugBatch

BATCH_SIZE = 5   # bugs per LLM call; bigger batches get long and sloppy


def make_plan(n_bugs, rng) -> list[list[str]]:
    """For each bug, the persona of each of its reports (no persona twice in one bug)."""
    low, high = config.REPORTS_PER_BUG
    return [rng.sample(config.PERSONAS, rng.randint(low, high)) for _ in range(n_bugs)]


def _batches(total):
    """Split `total` bugs into batch sizes: 12 -> [5, 5, 2]."""
    return [min(BATCH_SIZE, total - start) for start in range(0, total, BATCH_SIZE)]


def _fix_labels(kind, bug, cause_id, known_ids):
    """
    Make the root-cause labels match what was asked for. Returns the labels,
    or None if the bug cannot be trusted (then it is dropped).
    """
    labels = [c for c in dict.fromkeys(bug.root_causes) if c in known_ids]   # known ids, no repeats
    if kind == "single":
        return [cause_id]                   # asked for this cause alone
    if kind == "multi":
        return labels if len(labels) == 2 else None
    return []                               # standalone


def generate_bugs(client, game_id, description, root_causes, rng):
    """
    Returns (bugs, failures). Each bug:
        {"game", "bug_id", "kind", "title", "location", "root_causes", "evidence",
         "reports": [{"report", "persona", "structured"}, ...]}
    failures: what went wrong, so the run can go on and report it at the end.
    """
    system_prompt = bug_system(description, root_causes)
    known_ids = {c["id"] for c in root_causes}

    # Every request: (kind, cause id or None, plan, messages)
    requests = []
    for cause in root_causes:
        for size in _batches(config.BUGS_PER_ROOT_CAUSE):
            plan = make_plan(size, rng)
            requests.append(("single", cause["id"], plan, single_cause_messages(cause, plan)))
    if len(root_causes) >= 2:
        for size in _batches(config.MULTI_CAUSE_BUGS):
            plan = make_plan(size, rng)
            requests.append(("multi", None, plan, multi_cause_messages(plan)))
    for size in _batches(config.STANDALONE_BUGS):
        plan = make_plan(size, rng)
        requests.append(("standalone", None, plan, standalone_messages(plan)))

    bugs, failures = [], []
    for n, (kind, cause_id, plan, messages) in enumerate(requests, 1):
        label = f"{kind}" + (f" {cause_id}" if cause_id else "")
        print(f"  [{n}/{len(requests)}] {label}: {len(plan)} bugs", flush=True)
        try:
            batch = ask_json(client, system_prompt, messages, BugBatch)
        except LLMError as error:
            failures.append({"request": label, "error": str(error)})
            continue

        for bug, personas in zip(batch.bugs, plan + [[]] * len(batch.bugs)):
            labels = _fix_labels(kind, bug, cause_id, known_ids)
            if labels is None:
                failures.append({"request": label, "error": f"bad root-cause labels {bug.root_causes}",
                                 "title": bug.title})
                continue
            reports = [{"report": r.report,
                        "persona": personas[j] if j < len(personas) else None,
                        "structured": r.structured.model_dump()}
                       for j, r in enumerate(bug.reports)]
            if not reports:
                failures.append({"request": label, "error": "bug without reports", "title": bug.title})
                continue
            bugs.append({"game": game_id, "bug_id": f"{game_id}-B{len(bugs) + 1:03d}", "kind": kind,
                         "title": bug.title, "location": bug.location, "root_causes": labels,
                         "evidence": bug.evidence, "reports": reports})
    return bugs, failures
