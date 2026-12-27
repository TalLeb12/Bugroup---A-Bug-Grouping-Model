"""Ask an LLM whether a new report is exactly the same bug as an existing one."""
import json
import re

from pydantic import ValidationError

import config
from .llm_clients import get_llm_client
from .prompts import build_messages, build_system_prompt
from .schema import MatchDecision


class MatcherError(Exception):
    """The LLM did not return valid JSON, even after retrying."""


def parse_llm_output(raw_text: str) -> MatchDecision:
    """
    Extract the JSON object from the model's answer and validate it.
    Some models wrap JSON in ```json ... ``` fences, so we look for the outer {...}.
    """
    match = re.search(r"\{.*\}", raw_text, flags=re.DOTALL)
    if not match:
        raise ValueError("no JSON object found in the answer")
    return MatchDecision.model_validate(json.loads(match.group(0)))


class Matcher:
    def __init__(self, backend=config.LLM_BACKEND, model=None, client=None, allow_unsure=True):
        """
        allow_unsure=True  -> the "+ Abstain" version: the LLM may answer "unsure".
        allow_unsure=False -> the LLM must choose "same" or "different".
        `client` lets you pass any object with a .complete() method (handy for tests).
        """
        self.allow_unsure = allow_unsure
        self.system_prompt = build_system_prompt(allow_unsure)
        self.client = client or get_llm_client(backend, model, json_schema=MatchDecision.model_json_schema())

    def compare(self, new_report: dict, bug_reports: list[dict], report_count: int = None) -> MatchDecision:
        """
        new_report and bug_reports are items like {"report": "...", "structured": {...}}.
        bug_reports: a few reports of the existing bug; report_count: how many it has in total.
        """
        messages = build_messages(new_report, bug_reports, report_count or len(bug_reports), self.allow_unsure)
        last_error = None
        for _attempt in range(1 + config.LLM_MAX_RETRIES):
            raw = self.client.complete(self.system_prompt, messages)
            try:
                decision = parse_llm_output(raw)
            except (ValueError, ValidationError) as error:  # json errors are ValueErrors too
                last_error = error
                continue
            if decision.decision == "unsure" and not self.allow_unsure:
                # Told not to abstain but did anyway: "when in doubt, don't merge".
                decision = MatchDecision(reason=f"(answered unsure) {decision.reason}", decision="different")
            return decision
        raise MatcherError(f"invalid output after retries: {last_error}")
