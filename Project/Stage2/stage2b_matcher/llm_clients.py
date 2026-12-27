"""
The same LLM clients as Stage 1B (copied, so Stage 2 runs on its own).

One small class per LLM provider, all with the same method:

    client.complete(system_prompt, messages) -> str   (the model's raw text answer)

The matcher never needs to know which provider it is talking to.
To add a provider, write one more class with `complete` and register it below.
"""
import os
from pathlib import Path

import requests

import config


def api_key(name: str) -> str:
    """
    An API key: from the environment if it is set there, otherwise from api_keys.env
    in the Project folder (next to the stage folders).
    """
    if os.environ.get(name):
        return os.environ[name]
    keys_file = Path(__file__).resolve().parents[2] / "api_keys.env"
    if keys_file.exists():
        for line in keys_file.read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition("=")
            if key.strip() == name and value.strip().strip('"').strip("'"):
                return value.strip().strip('"').strip("'")
    raise RuntimeError(f"No {name}: paste it into {keys_file}")


class OllamaClient:
    """Local open model (e.g. Qwen 2.5) served by Ollama on your machine."""

    def __init__(self, model, json_schema=None):
        self.model = model
        self.json_schema = json_schema  # Ollama can force output to match a schema

    def complete(self, system_prompt, messages):
        response = requests.post(
            f"{config.OLLAMA_URL}/api/chat",
            json={
                "model": self.model,
                "messages": [{"role": "system", "content": system_prompt}, *messages],
                "format": self.json_schema or "json",
                "stream": False,
                "options": {"temperature": 0},
            },
            timeout=300,
        )
        response.raise_for_status()
        return response.json()["message"]["content"]


class ClaudeClient:
    """Anthropic API. Needs ANTHROPIC_API_KEY (in api_keys.env or the environment)."""

    def __init__(self, model, json_schema=None):
        import anthropic  # imported here so it is only required if you use Claude
        self.client = anthropic.Anthropic(api_key=api_key("ANTHROPIC_API_KEY"))
        self.model = model

    def complete(self, system_prompt, messages):
        response = self.client.messages.create(
            model=self.model,
            system=system_prompt,
            messages=messages,
            max_tokens=1024,
            temperature=0,
        )
        return response.content[0].text


class OpenAIClient:
    """OpenAI API. Needs OPENAI_API_KEY (in api_keys.env or the environment)."""

    def __init__(self, model, json_schema=None):
        import openai  # imported here so it is only required if you use OpenAI
        self.client = openai.OpenAI(api_key=api_key("OPENAI_API_KEY"))
        self.model = model

    def complete(self, system_prompt, messages):
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system_prompt}, *messages],
            response_format={"type": "json_object"},
            temperature=0,
        )
        return response.choices[0].message.content


CLIENTS = {"ollama": OllamaClient, "claude": ClaudeClient, "openai": OpenAIClient}


def get_llm_client(backend=config.LLM_BACKEND, model=None, json_schema=None):
    """Create the client for 'ollama', 'claude' or 'openai'."""
    if backend not in CLIENTS:
        raise ValueError(f"Unknown LLM backend {backend!r}. Choose from {list(CLIENTS)}")
    return CLIENTS[backend](model or config.LLM_MODELS[backend], json_schema=json_schema)
