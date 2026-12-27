"""
The game's catalog of root causes, and worked examples for the LLM, both from the
synthetic TRAIN part of the chosen game.

Each example is a bug and the answer we want for it, built from the planted truth:
    a bug with one or two root causes  -> those causes, "high"
    a standalone bug (no root cause)   -> an empty list, so it is Unknown
"""
import random

import config


def build_catalog(root_causes: dict, game: str, train_bugs: list[dict]) -> list[dict]:
    """
    Every root cause of the game, in the form the classifier uses. A few TRAIN bugs are
    listed under each one, so the LLM sees what its bugs look like in this game.
    """
    examples = {}
    for bug in train_bugs:
        for rc in bug["root_causes"]:
            examples.setdefault(rc, []).append(bug["title"])
    catalog = []
    for rc_id, cause in sorted(root_causes.items()):
        if cause.get("game", game) != game:
            continue
        catalog.append({"rc_id": rc_id, "name": cause["name"], "system": cause["system"],
                        "description": cause["description"],
                        "affected_areas": cause.get("affected_areas", []),
                        "typical_symptoms": cause.get("typical_symptoms", []),
                        "example_bugs": examples.get(rc_id, [])[:config.EXAMPLE_BUGS_PER_CAUSE]})
    return catalog


def example_answer(bug: dict) -> dict:
    if not bug["root_causes"]:
        return {"reason": "A one-off mistake; no root cause in the list explains it.", "matches": []}
    return {"reason": "The reports match " + " and ".join(bug["root_causes"]) + ".",
            "matches": [{"rc_id": rc, "evidence": bug["evidence"], "confidence": "high"}
                        for rc in bug["root_causes"]]}


def pick_examples(train_bugs: list[dict], wanted=config.FEW_SHOT_EXAMPLES) -> list[dict]:
    """
    Pick examples of each kind from the train bugs, spread over different root
    causes, preferring bugs with several reports (they show more voices).
    """
    rng = random.Random(config.RANDOM_SEED)
    bugs = list(train_bugs)
    rng.shuffle(bugs)
    bugs.sort(key=lambda b: -len(b["reports"]))   # stable sort: shuffled within the same report count

    examples, used_causes = [], set()
    for kind, count in wanted.items():
        chosen = 0
        for strict in (True, False):   # first try causes not used yet, then anything
            for bug in bugs:
                if chosen == count:
                    break
                if bug["kind"] != kind or any(e["bug"]["bug_id"] == bug["bug_id"] for e in examples):
                    continue
                if strict and used_causes & set(bug["root_causes"]):
                    continue
                examples.append({"bug": {k: bug.get(k) for k in ["bug_id", "game", "title", "location",
                                                                  "report_count", "reports"]},
                                 "answer": example_answer(bug)})
                used_causes |= set(bug["root_causes"])
                chosen += 1
        if chosen < count:
            print(f"note: only {chosen} {kind} example(s) available in the train part")
    return examples
