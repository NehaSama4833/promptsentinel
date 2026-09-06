"""CRUD endpoints for policy configuration - lets the allow/redact/block
thresholds be changed without redeploying the service. Backed by
DynamoDB (policy/store.py); get_policy_store is also imported by
api/routes_proxy.py so the proxy enforces whatever policy is current.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from promptsentinel.config import settings
from promptsentinel.policy.models import Policy
from promptsentinel.policy.store import PolicyStore

router = APIRouter()


def get_policy_store() -> PolicyStore:
    store = PolicyStore(
        table_name=settings.policy_table_name,
        endpoint_url=settings.dynamodb_endpoint_url,
        region=settings.aws_region,
    )
    store.ensure_table()
    return store


@router.get("/v1/policy", response_model=Policy)
def get_policy(policy_id: str = "default", store: PolicyStore = Depends(get_policy_store)) -> Policy:
    return store.get_policy(policy_id)


@router.put("/v1/policy", response_model=Policy)
def update_policy(policy: Policy, store: PolicyStore = Depends(get_policy_store)) -> Policy:
    store.save_policy(policy)
    return policy
