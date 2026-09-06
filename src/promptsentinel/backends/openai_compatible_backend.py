"""Stub for a future OpenAI-compatible backend (self-hosted vLLM, Azure
OpenAI, etc). Not implemented in Phase 4 - the MVP targets Bedrock only.
The interface already matches LLMBackend so this can be filled in and
swapped into get_backend() (api/routes_proxy.py) later without touching
the proxy route itself.
"""

from __future__ import annotations


class OpenAICompatibleBackend:
    def __init__(self, base_url: str, model_id: str, api_key: str | None = None):
        self._base_url = base_url
        self._model_id = model_id
        self._api_key = api_key

    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        raise NotImplementedError(
            "OpenAI-compatible backend not yet implemented - Phase 4 targets "
            "Bedrock only. The interface already matches LLMBackend, so "
            "implement this and swap it into get_backend() when needed."
        )
