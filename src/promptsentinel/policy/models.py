"""Policy configuration schema - the thresholds that govern the scorer's
allow/redact/block decision. Stored in DynamoDB (store.py) so they can be
changed without redeploying the service.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator


class Policy(BaseModel):
    policy_id: str = "default"
    redact_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    block_threshold: float = Field(default=0.85, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_threshold_order(self) -> "Policy":
        if self.redact_threshold > self.block_threshold:
            raise ValueError("redact_threshold must not exceed block_threshold")
        return self
