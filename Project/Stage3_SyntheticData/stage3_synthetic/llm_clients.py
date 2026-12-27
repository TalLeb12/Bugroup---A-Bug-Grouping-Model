"""
The LLM clients from Stages 1B and 2B, with three small changes for generating data:
  - the JSON schema is given per call (each step asks for a different format)
  - the temperature is a setting (some variety when generating, none when checking)
  - longer answers are allowed (a batch of bugs is long)

One small class per LLM provider, all with the same method:

    client.complete(system_prompt, messages, json_schema=None) -> str   (the model's raw text answer)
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

    def __init__(self, model, temperature=0.0):
        self.model = model
        self.temperature = temperature

    def complete(self, system_prompt, messages, json_schema=None):
        response = requests.post(
            f"{config.OLLAMA_URL}/api/chat",
            json={
                "model": self.model,
                "messages": [{"role": "system", "content": system_prompt}, *messages],
                "format": json_schema or "json",   # Ollama can force output to match a schema
                "stream": False,
                # Ollama's default context is short; the prompts and batches here are long.
                "options": {"temperature": self.temperature, "num_ctx": 16384},
            },
            timeout=600,
        )
        response.raise_for_status()
        return response.json()["message"]["content"]


class ClaudeClient:
    """Anthropic API. Needs ANTHROPIC_API_KEY (in api_keys.env or the environment)."""

    def __init__(self, model, temperature=0.0):
        import anthropic  # imported here so it is only required if you use Claude
        self.client = anthropic.Anthropic(api_key=api_key("ANTHROPIC_API_KEY"))
        self.model = model
        self.temperature = temperature

    def complete(self, system_prompt, messages, json_schema=None):
        response = self.client.messages.create(
            model=self.model,
            system=system_prompt,
            messages=messages,
            max_tokens=config.LLM_MAX_TOKENS,
            temperature=self.temperature,
        )
        return response.content[0].text


class OpenAIClient:
    """OpenAI API. Needs OPENAI_API_KEY (in api_keys.env or the environment)."""

    def __init__(self, model, temperature=0.0):
        import openai  # imported here so it is only required if you use OpenAI
        self.client = openai.OpenAI(api_key=api_key("OPENAI_API_KEY"))
        self.model = model
        self.temperature = temperature

    def complete(self, system_prompt, messages, json_schema=None):
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system_prompt}, *messages],
            response_format={"type": "json_object"},
            temperature=self.temperature,
            max_tokens=config.LLM_MAX_TOKENS,
        )
        return response.choices[0].message.content


CLIENTS = {"ollama": OllamaClient, "claude": ClaudeClient, "openai": OpenAIClient}


def get_llm_client(backend, model=None, temperature=0.0):
    """Create the client for 'ollama', 'claude' or 'openai'."""
    if backend not in CLIENTS:
        raise ValueError(f"Unknown LLM backend {backend!r}. Choose from {list(CLIENTS)}")
    return CLIENTS[backend](model or config.LLM_MODELS[backend], temperature=temperature)
