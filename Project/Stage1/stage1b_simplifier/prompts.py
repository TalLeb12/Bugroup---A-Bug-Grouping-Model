"""The instructions we give the LLM. Edit the wording here and re-run the evaluation."""
import json

from .schema import StructuredReport

SYSTEM_PROMPT = f"""You turn free-text bug reports written by video game players into a fixed JSON format.

Rules:
- Use only information that is in the report. Never invent steps, places or details.
- steps: the short actions the player did before the bug, in order. [] if none are given.
- what_happened: the visible problem in one short sentence.
- location: where in the game (level, menu, screen, area). null if not stated.
- frequency: "once", "recurring" (happened several times), "always" (every time), or "unknown".
- missing_info: true if the report does not say what actually went wrong
  (for example "the game has problems" or "something is wrong with the sound").
  When missing_info is true, set what_happened to null.

Answer with JSON only, matching this schema:
{json.dumps(StructuredReport.model_json_schema(), indent=2)}"""

# One worked example helps the model copy the format exactly.
# It must NOT appear in the evaluation data, or the scores would be inflated.
EXAMPLE_REPORT = "every single time i finish a match and open the shop the game freezes for like 5 sec"
EXAMPLE_ANSWER = json.dumps({
    "missing_info": False,
    "steps": ["Finish a match", "Open the shop"],
    "what_happened": "Game freezes for about 5 seconds",
    "location": "Shop",
    "frequency": "always",
})


def build_messages(report_text: str) -> list[dict]:
    """The chat messages (without the system prompt) for one report."""
    return [
        {"role": "user", "content": f"Report: {EXAMPLE_REPORT}"},
        {"role": "assistant", "content": EXAMPLE_ANSWER},
        {"role": "user", "content": f"Report: {report_text}"},
    ]
