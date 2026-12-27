"""The instructions we give the LLM. Edit the wording here and re-run the evaluation."""
import json

from .schema import MatchDecision

_RULES = """You decide whether a NEW bug report from a video game player describes exactly the same bug
as an EXISTING bug (shown through one or more of its reports).

"same" means one-to-one: the same visible problem (symptom), in the same place, under the same
conditions or trigger. Only the wording differs.

Answer "different" when:
- the symptom differs, even in the same place ("no sound in level 3" vs "lag in level 3")
- the place or trigger differs, even with the same symptom ("crash when opening the map" vs "crash when opening the inventory")
- the two are only related or might share a cause. Linking related bugs is a later stage, not your job.
Similar words alone are not evidence. Missing a merge is better than merging two different bugs.

Use only what the reports say. Never assume details that are not written."""

_UNSURE_RULE = """
Answer "unsure" when one report is much more general or vague than the other and could describe
several different bugs (for example "level 3 feels a bit laggy" vs "attacking in level 3 freezes the game"),
or when there is not enough information to tell. An "unsure" report is not merged."""

_NO_UNSURE_RULE = """
You must answer "same" or "different". If you are not sure, answer "different"."""


def build_system_prompt(allow_unsure: bool = True) -> str:
    return f"""{_RULES}
{_UNSURE_RULE if allow_unsure else _NO_UNSURE_RULE}

Answer with JSON only, matching this schema:
{json.dumps(MatchDecision.model_json_schema(), indent=2)}"""


def describe_report(item: dict) -> dict:
    """The parts of a report the LLM sees: the original text and the Stage 1B fields."""
    structured = item["structured"]
    return {
        "original_text": item["report"],
        "what_happened": structured.get("what_happened"),
        "location": structured.get("location"),
        "steps": structured.get("steps", []),
    }


def build_question(new_report: dict, bug_reports: list[dict], report_count: int) -> str:
    shown = "\n".join(json.dumps(describe_report(r), ensure_ascii=False) for r in bug_reports)
    return (f"NEW report:\n{json.dumps(describe_report(new_report), ensure_ascii=False)}\n\n"
            f"EXISTING bug ({report_count} report{'s' if report_count != 1 else ''}), example reports:\n{shown}")


# Worked examples help the model copy the format exactly.
# They must NOT appear in the evaluation data, or the scores would be inflated.
def _r(text, what, location, steps):
    return {"report": text, "structured": {"what_happened": what, "location": location, "steps": steps}}


_TORCH = _r("Torch goes out when I climb a ladder in the mines", "Torch goes out", "Mines", ["Climb a ladder"])
EXAMPLES = [
    (_r("climbing any ladder in the mine puts my torch out", "Torch is put out", "Mines", ["Climb a ladder"]),
     _TORCH, {"reason": "Same symptom (torch goes out), same place (mines), same trigger (climbing a ladder).",
              "decision": "same"}),
    (_r("Can't climb ladders in the mines while holding a torch", "Ladders cannot be climbed", "Mines",
        ["Hold a torch", "Try to climb a ladder"]),
     _TORCH, {"reason": "Same place, but a different symptom: here the ladder cannot be climbed at all.",
              "decision": "different"}),
]
UNSURE_EXAMPLE = (
    _r("Lighting is buggy in the mines", "Lighting is buggy", "Mines", []),
    _TORCH, {"reason": "The new report is too general: buggy lighting in the mines could be this bug or another.",
             "decision": "unsure"},
)


def build_messages(new_report: dict, bug_reports: list[dict], report_count: int,
                   allow_unsure: bool = True) -> list[dict]:
    """The chat messages (without the system prompt) for one comparison."""
    examples = EXAMPLES + ([UNSURE_EXAMPLE] if allow_unsure else [])
    messages = []
    for example_new, example_bug, answer in examples:
        messages.append({"role": "user", "content": build_question(example_new, [example_bug], 1)})
        messages.append({"role": "assistant", "content": json.dumps(answer)})
    messages.append({"role": "user", "content": build_question(new_report, bug_reports, report_count)})
    return messages
