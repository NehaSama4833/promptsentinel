"""Backend interface for the LLM the proxy forwards requests to.

Bedrock is the Phase 4 target (bedrock_backend.py). OpenAI-compatible APIs
(self-hosted vLLM, Azure OpenAI, etc.) are stubbed in
openai_compatible_backend.py for later - same interface, swap freely.
"""

from __future__ import annotations

from typing import Protocol


class LLMBackend(Protocol):
    def generate(self, prompt: str, system_prompt: str | None = None) -> str: ...
