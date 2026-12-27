"""The instructions we give the LLM. Edit the wording here and re-run training."""
import json

import config
from .schema import Classification


def _schema(model) -> str:
    return json.dumps(model.model_json_schema(), indent=2)


def describe_bug(bug: dict) -> str:
    """A bug as the LLM sees it: title, place, and what the players wrote."""
    n = bug.get("report_count", len(bug["reports"]))
    reports = "\n".join(f'{i}. "{r["report"]}"'
                        for i, r in enumerate(bug["reports"][:config.REPORTS_SHOWN_PER_BUG], 1))
    return (f"Bug: {bug['title']}\nLocation: {bug.get('location') or 'not stated'}\n"
            f"Player reports ({n} in total):\n{reports}")


def describe_cause(cause: dict) -> str:
    """One root cause of the catalog: id, name, system, what is wrong, where, what players see, example bugs."""
    lines = [f"[{cause['rc_id']}] {cause['name']} (system: {cause['system']})", f"  What is wrong: {cause['description']}"]
    if cause.get("affected_areas"):
        lines.append(f"  Where: {', '.join(cause['affected_areas'])}")
    if cause.get("typical_symptoms"):
        lines.append(f"  Players see: {'; '.join(cause['typical_symptoms'])}")
    if cause.get("example_bugs"):
        lines.append(f"  Known bugs: {'; '.join(cause['example_bugs'][:config.EXAMPLE_BUGS_PER_CAUSE])}")
    return "\n".join(lines)


def classify_system(catalog: list[dict]) -> str:
    """The instructions, with the game's whole list of root causes in them."""
    causes = "\n\n".join(describe_cause(c) for c in catalog)
    return f"""You are a senior video game developer. The team already knows the ROOT CAUSES listed below: underlying
faults in this game's systems. Each can show up as several different bugs. You get one bug, with what players
reported about it. Decide which root causes in the list this bug comes from.

ROOT CAUSES:
{causes}

Rules:
- Choose only from the list, using the ids exactly as written. Never invent a new root cause.
- A bug usually comes from one root cause. Give a second one only if the reports show two different faults
  together. At most {config.MAX_CAUSES_PER_BUG}.
- A bug belongs to a root cause if it is the kind of thing that fault would cause: the same system, and a place,
  action or symptom that fits. The symptom does not have to be in the list of what players see.
- Sharing only a word or a place is not enough: a sound bug and a door bug in the same level are different.
- If no root cause in the list explains the bug (a one-off mistake such as one wrong text or one misplaced
  object, or reports that say too little), return an empty "matches" list. That bug is Unknown.
  Unknown is better than a wrong root cause.
- evidence: what in the reports matches the root cause. Use only what is written; never invent details.
- confidence: "high" = the reports clearly match it; "medium" = plausible; "low" = a guess.

Answer with JSON only, matching this schema:
{_schema(Classification)}"""


def classify_messages(bug: dict, examples: list[dict]) -> list[dict]:
    """
    The chat messages for one bug. The worked examples are bugs from the TRAIN part of
    the game's synthetic data, with the answer we want (chosen by train.py).
    """
    messages = []
    for example in examples:
        messages.append({"role": "user", "content": describe_bug(example["bug"])})
        messages.append({"role": "assistant", "content": json.dumps(example["answer"], ensure_ascii=False)})
    messages.append({"role": "user", "content": describe_bug(bug)})
    return messages
