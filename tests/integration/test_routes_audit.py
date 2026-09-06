"""Tests the GET /v1/audit/{request_id} endpoint end-to-end via moto,
same pattern as test_routes_policy.py: override get_audit_logger with a
store that has no custom endpoint_url so moto can intercept it."""

from moto import mock_aws

from fastapi.testclient import TestClient

from promptsentinel.api.routes_audit import get_audit_logger
from promptsentinel.audit.logger import AuditLogger, hash_prompt
from promptsentinel.audit.models import AuditRecord
from promptsentinel.main import app


def _moto_friendly_logger() -> AuditLogger:
    logger = AuditLogger(table_name="test-audit", region="us-east-1")
    logger.ensure_table()
    return logger


def teardown_function() -> None:
    app.dependency_overrides.clear()


@mock_aws
def test_get_audit_record_returns_404_when_missing():
    app.dependency_overrides[get_audit_logger] = _moto_friendly_logger
    client = TestClient(app)

    resp = client.get("/v1/audit/does-not-exist")

    assert resp.status_code == 404


@mock_aws
def test_get_audit_record_returns_logged_record():
    logger = _moto_friendly_logger()
    app.dependency_overrides[get_audit_logger] = lambda: logger
    client = TestClient(app)

    logger.log_decision(
        AuditRecord(
            request_id="req-abc",
            timestamp="2026-01-01T00:00:00+00:00",
            prompt_hash=hash_prompt("hello"),
            action="allow",
            risk_score=0.02,
            reason="classifier only",
            latency_ms=15.0,
        )
    )

    resp = client.get("/v1/audit/req-abc")

    assert resp.status_code == 200
    body = resp.json()
    assert body["request_id"] == "req-abc"
    assert body["action"] == "allow"
