"""Ask an LLM for JSON in a given format, and ask again if it comes back broken (as in Stage 1B)."""
import json
import re

from pydantic import ValidationError

import config


class LLMError(Exception):
    """The LLM did not return valid JSON, even after retrying."""


def parse_llm_output(raw_text: str, response_model):
    """
    Extract the JSON object from the model's answer and validate it.
    Some models wrap JSON in ```json ... ``` fences, so we look for the outer {...}.
    """
    match = re.search(r"\{.*\}", raw_text, flags=re.DOTALL)
    if not match:
        raise ValueError("no JSON object found in the answer")
    return response_model.model_validate(json.loads(match.group(0)))


def ask_json(client, system_prompt, messages, response_model):
    """Send the messages and return a validated `response_model` object."""
    last_error = None
    for _attempt in range(1 + config.LLM_MAX_RETRIES):
        raw = client.complete(system_prompt, messages, json_schema=response_model.model_json_schema())
        try:
            return parse_llm_output(raw, response_model)
        except (ValueError, ValidationError) as error:  # json errors are ValueErrors too
            last_error = error
    raise LLMError(f"invalid output after retries: {last_error}")
