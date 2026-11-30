"""Turn one free-text report into a StructuredReport using an LLM."""
import json
import re

from pydantic import ValidationError

import config
from .llm_clients import get_llm_client
from .prompts import SYSTEM_PROMPT, build_messages
from .schema import StructuredReport


class SimplifierError(Exception):
    """The LLM did not return valid JSON, even after retrying."""


def parse_llm_output(raw_text: str) -> StructuredReport:
    """
    Extract the JSON object from the model's answer and validate it.
    Some models wrap JSON in ```json ... ``` fences, so we look for the outer {...}.
    """
    match = re.search(r"\{.*\}", raw_text, flags=re.DOTALL)
    if not match:
        raise ValueError("no JSON object found in the answer")
    return StructuredReport.model_validate(json.loads(match.group(0)))


class Simplifier:
    def __init__(self, backend=config.LLM_BACKEND, model=None, client=None):
        # `client` lets you pass any object with a .complete() method (handy for tests).
        self.client = client or get_llm_client(
            backend, model, json_schema=StructuredReport.model_json_schema()
        )

    def simplify(self, report_text: str) -> StructuredReport:
        last_error = None
        for _attempt in range(1 + config.LLM_MAX_RETRIES):
            raw = self.client.complete(SYSTEM_PROMPT, build_messages(report_text))
            try:
                return parse_llm_output(raw)
            except (ValueError, ValidationError) as error:  # json errors are ValueErrors too
                last_error = error
        raise SimplifierError(f"invalid output after retries: {last_error}")
