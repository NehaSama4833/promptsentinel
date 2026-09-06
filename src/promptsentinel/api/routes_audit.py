"""Endpoint for looking up a past audit record by request_id. The audit
logger dependency here is also imported by api/routes_proxy.py, so every
proxy decision gets persisted through the same DynamoDB-backed logger.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from promptsentinel.audit.logger import AuditLogger
from promptsentinel.audit.models import AuditRecord
from promptsentinel.config import settings

router = APIRouter()


def get_audit_logger() -> AuditLogger:
    logger = AuditLogger(
        table_name=settings.audit_table_name,
        endpoint_url=settings.dynamodb_endpoint_url,
        region=settings.aws_region,
    )
    logger.ensure_table()
    return logger


@router.get("/v1/audit/{request_id}", response_model=AuditRecord)
def get_audit_record(request_id: str, logger: AuditLogger = Depends(get_audit_logger)) -> AuditRecord:
    record = logger.get_record(request_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Audit record not found")
    return record
