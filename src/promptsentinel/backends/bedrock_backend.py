"""Amazon Bedrock backend - the target LLM backend for the MVP.

Uses the Converse API (bedrock-runtime), which works uniformly across
Bedrock's supported model families instead of each model's own
request/response shape. Requires real AWS credentials with Bedrock access
configured in the environment (not something Claude's sandbox can
exercise - test this on your own machine with your own AWS account).
"""

from __future__ import annotations

import boto3


class BedrockBackend:
    def __init__(self, region: str, model_id: str):
        self._client = boto3.client("bedrock-runtime", region_name=region)
        self._model_id = model_id

    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        messages = [{"role": "user", "content": [{"text": prompt}]}]
        kwargs: dict = {"modelId": self._model_id, "messages": messages}
        if system_prompt:
            kwargs["system"] = [{"text": system_prompt}]

        response = self._client.converse(**kwargs)
        return response["output"]["message"]["content"][0]["text"]
