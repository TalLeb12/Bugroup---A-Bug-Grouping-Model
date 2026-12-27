"""
Ask an LLM for JSON in a given format, ask again if it comes back broken (as in
Stages 1B and 2B), and remember every answer.

The memory (cache) matters for training: train.py tries many settings on the same
validation bugs, and the LLM is asked the same questions each time. With the cache
only the first time costs anything. The temperature is 0, so the answer would be
the same anyway.
"""
import hashlib
import json
import re

from pydantic import ValidationError

import config
from .llm_clients import get_llm_client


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


class CachedLLM:
    def __init__(self, backend=config.LLM_BACKEND, model=None, client=None, cache_file=config.LLM_CACHE):
        # `client` lets you pass any object with a .complete() method (handy for tests).
        self.backend = backend
        self.model = model or config.LLM_MODELS[backend]
        self.client = client or get_llm_client(backend, self.model, temperature=0.0)
        self.cache_file = cache_file
        self.calls = 0          # questions actually sent to the LLM
        self.cache_hits = 0     # questions answered from the cache
        self.cache = {}
        if cache_file and cache_file.exists():
            for line in cache_file.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    item = json.loads(line)
                    self.cache[item["key"]] = item["answer"]

    def _key(self, system_prompt, messages, response_model):
        text = json.dumps([self.backend, self.model, system_prompt, messages, response_model.__name__])
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def ask(self, system_prompt, messages, response_model):
        """Send the messages and return a validated `response_model` object."""
        key = self._key(system_prompt, messages, response_model)
        if key in self.cache:
            self.cache_hits += 1
            return response_model.model_validate(self.cache[key])

        last_error = None
        for _attempt in range(1 + config.LLM_MAX_RETRIES):
            self.calls += 1
            raw = self.client.complete(system_prompt, messages, json_schema=response_model.model_json_schema())
            try:
                answer = parse_llm_output(raw, response_model)
            except (ValueError, ValidationError) as error:  # json errors are ValueErrors too
                last_error = error
                continue
            self._remember(key, answer.model_dump())
            return answer
        raise LLMError(f"invalid output after retries: {last_error}")

    def _remember(self, key, answer):
        self.cache[key] = answer
        if self.cache_file:
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.cache_file, "a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "answer": answer}, ensure_ascii=False) + "\n")
