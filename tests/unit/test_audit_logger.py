from moto import mock_aws

from promptsentinel.audit.logger import AuditLogger, hash_prompt
from promptsentinel.audit.models import AuditRecord


def test_hash_prompt_never_contains_the_original_text():
    prompt = "this is a secret prompt"
    digest = hash_prompt(prompt)

    assert prompt not in digest
    assert len(digest) == 64  # sha256 hex digest length


def test_hash_prompt_is_deterministic():
    assert hash_prompt("same text") == hash_prompt("same text")


def test_hash_prompt_differs_for_different_text():
    assert hash_prompt("text one") != hash_prompt("text two")


@mock_aws
def test_log_and_get_record_round_trips():
    logger = AuditLogger(table_name="test-audit", region="us-east-1")
    logger.ensure_table()

    record = AuditRecord(
        request_id="req-123",
        timestamp="2026-01-01T00:00:00+00:00",
        prompt_hash=hash_prompt("some prompt"),
        action="allow",
        risk_score=0.1,
        reason="classifier only",
        documents_scanned=0,
        documents_flagged=0,
        response_leak_detected=False,
        latency_ms=42.5,
    )
    logger.log_decision(record)

    fetched = logger.get_record("req-123")

    assert fetched is not None
    assert fetched.request_id == "req-123"
    assert fetched.action == "allow"
    assert fetched.risk_score == 0.1
    assert fetched.latency_ms == 42.5


@mock_aws
def test_get_record_returns_none_when_missing():
    logger = AuditLogger(table_name="test-audit", region="us-east-1")
    logger.ensure_table()

    assert logger.get_record("does-not-exist") is None


@mock_aws
def test_ensure_table_is_idempotent():
    logger = AuditLogger(table_name="test-audit", region="us-east-1")
    logger.ensure_table()
    logger.ensure_table()  # must not raise
