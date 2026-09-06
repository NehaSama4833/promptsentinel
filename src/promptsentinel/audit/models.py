"""Audit record schema - what gets persisted for every /v1/proxy decision.

The prompt itself is never stored, only a hash of it (see logger.py's
hash_prompt) - enough to correlate or deduplicate requests without
retaining potentially sensitive prompt content in the audit trail, per
the project's original "prompt hash, not prompt" logging requirement.
"""

from __future__ import annotations

from pydantic import BaseModel


class AuditRecord(BaseModel):
    request_id: str
    timestamp: str  # ISO 8601 UTC
    prompt_hash: str
    action: str
    risk_score: float
    reason: str
    documents_scanned: int = 0
    documents_flagged: int = 0
    response_leak_detected: bool = False
    latency_ms: float
