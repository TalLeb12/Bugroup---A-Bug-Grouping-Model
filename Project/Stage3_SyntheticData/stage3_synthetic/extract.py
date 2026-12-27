"""Step 1: a free-text game description -> the game's root causes."""
from .llm_json import ask_json
from .prompts import ROOT_CAUSES_SYSTEM, root_cause_messages
from .schema import RootCauseList


def extract_root_causes(client, game_id: str, description: str, count: int) -> list[dict]:
    """
    Ask the LLM for `count` root causes and give each a stable id: "<game>-RC01", "<game>-RC02", ...
    The ids are what bugs are labeled with, so they must be unique across games.
    """
    answer = ask_json(client, ROOT_CAUSES_SYSTEM, root_cause_messages(description, count), RootCauseList)
    if len(answer.root_causes) != count:
        print(f"  note: asked for {count} root causes, got {len(answer.root_causes)}")
    return [{"id": f"{game_id}-RC{i:02d}", "game": game_id, **cause.model_dump()}
            for i, cause in enumerate(answer.root_causes, 1)]
