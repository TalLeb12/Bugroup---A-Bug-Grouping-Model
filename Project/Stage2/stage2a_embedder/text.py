"""How a structured report (the Stage 1B JSON) becomes one line of text for the embedder."""
import config

FIELD_NAMES = {"what_happened": "Problem", "location": "Location", "steps": "Steps"}


def report_to_text(structured: dict, fields=config.EMBED_FIELDS) -> str:
    """
    {"what_happened": "Game crashed to desktop", "location": "Map screen",
     "steps": ["Save the game", "Open the map"], ...}
    -> "Problem: Game crashed to desktop. Location: Map screen. Steps: Save the game; Open the map."
    Empty fields are skipped.
    """
    parts = []
    for field in fields:
        value = structured.get(field)
        if isinstance(value, list):
            value = "; ".join(value)
        if value:
            parts.append(f"{FIELD_NAMES.get(field, field)}: {value}.")
    return " ".join(parts)
