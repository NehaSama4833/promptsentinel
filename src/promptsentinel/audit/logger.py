"""DynamoDB-backed audit logger.

Persists one record per /v1/proxy decision: prompt hash (never the raw
prompt), classification scores, action taken, and latency - the
project's original audit requirement. Known MVP limitation: logging
happens synchronously and a DynamoDB failure will currently fail the
whole request; a production version would likely make this fire-and-
forget (e.g. queue + background writer) so audit-log outages can't take
the proxy down.
"""

from __future__ import annotations

import hashlib
from decimal import Decimal

import boto3

from promptsentinel.audit.models import AuditRecord


def hash_prompt(prompt: str) -> str:
    """SHA-256 hash of the prompt - stored instead of the prompt itself."""
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


class AuditLogger:
    def __init__(self, table_name: str, endpoint_url: str | None = None, region: str = "us-east-1"):
        self._table_name = table_name
        self._resource = boto3.resource("dynamodb", region_name=region, endpoint_url=endpoint_url)
        self._table = self._resource.Table(table_name)

    def ensure_table(self) -> None:
        """Creates the audit table if it doesn't already exist. Safe to
        call repeatedly."""
        existing_tables = [t.name for t in self._resource.tables.all()]
        if self._table_name in existing_tables:
            return

        table = self._resource.create_table(
            TableName=self._table_name,
            KeySchema=[{"AttributeName": "request_id", "KeyType": "HASH"}],
            AttributeDefinitions=[{"AttributeName": "request_id", "AttributeType": "S"}],
            BillingMode="PAY_PER_REQUEST",
        )
        table.wait_until_exists()

    def log_decision(self, record: AuditRecord) -> None:
        self._table.put_item(
            Item={
                "request_id": record.request_id,
                "timestamp": record.timestamp,
                "prompt_hash": record.prompt_hash,
                "action": record.action,
                "risk_score": Decimal(str(record.risk_score)),
                "reason": record.reason,
                "documents_scanned": record.documents_scanned,
                "documents_flagged": record.documents_flagged,
                "response_leak_detected": record.response_leak_detected,
                "latency_ms": Decimal(str(record.latency_ms)),
            }
        )

    def get_record(self, request_id: str) -> AuditRecord | None:
        response = self._table.get_item(Key={"request_id": request_id})
        item = response.get("Item")
        if item is None:
            return None
        return AuditRecord(
            request_id=item["request_id"],
            timestamp=item["timestamp"],
            prompt_hash=item["prompt_hash"],
            action=item["action"],
            risk_score=float(item["risk_score"]),
            reason=item["reason"],
            documents_scanned=int(item["documents_scanned"]),
            documents_flagged=int(item["documents_flagged"]),
            response_leak_detected=bool(item["response_leak_detected"]),
            latency_ms=float(item["latency_ms"]),
        )
