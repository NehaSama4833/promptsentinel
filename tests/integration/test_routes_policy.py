"""Tests the /v1/policy endpoints end-to-end, including the real DynamoDB
wiring via moto's mock_aws. Note: moto only intercepts calls to real AWS
regional endpoints, not a custom endpoint_url like LocalStack's
localhost:4566 (which is what Settings points at by default) - so here we
override get_policy_store with a PolicyStore that has no endpoint_url,
letting moto do its job. This still exercises the real PolicyStore code,
just via dependency injection instead of the settings-derived default."""

from moto import mock_aws

from fastapi.testclient import TestClient

from promptsentinel.api.routes_policy import get_policy_store
from promptsentinel.main import app
from promptsentinel.policy.store import PolicyStore


def _moto_friendly_store() -> PolicyStore:
    store = PolicyStore(table_name="test-policy", region="us-east-1")
    store.ensure_table()
    return store


def teardown_function() -> None:
    app.dependency_overrides.clear()


@mock_aws
def test_get_policy_returns_defaults_when_unset():
    app.dependency_overrides[get_policy_store] = _moto_friendly_store
    client = TestClient(app)

    resp = client.get("/v1/policy")

    assert resp.status_code == 200
    body = resp.json()
    assert body["policy_id"] == "default"
    assert 0.0 <= body["redact_threshold"] <= 1.0
    assert 0.0 <= body["block_threshold"] <= 1.0


@mock_aws
def test_put_then_get_policy_round_trips():
    app.dependency_overrides[get_policy_store] = _moto_friendly_store
    client = TestClient(app)

    put_resp = client.put(
        "/v1/policy",
        json={"policy_id": "default", "redact_threshold": 0.4, "block_threshold": 0.7},
    )
    assert put_resp.status_code == 200

    get_resp = client.get("/v1/policy")
    body = get_resp.json()
    assert body["redact_threshold"] == 0.4
    assert body["block_threshold"] == 0.7


@mock_aws
def test_invalid_policy_ordering_is_rejected():
    app.dependency_overrides[get_policy_store] = _moto_friendly_store
    client = TestClient(app)

    resp = client.put(
        "/v1/policy",
        json={"policy_id": "default", "redact_threshold": 0.9, "block_threshold": 0.5},
    )

    assert resp.status_code == 422  # pydantic validation error


@mock_aws
def test_out_of_range_threshold_is_rejected():
    app.dependency_overrides[get_policy_store] = _moto_friendly_store
    client = TestClient(app)

    resp = client.put(
        "/v1/policy",
        json={"policy_id": "default", "redact_threshold": 0.5, "block_threshold": 1.5},
    )

    assert resp.status_code == 422
