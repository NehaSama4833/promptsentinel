"""Tests PolicyStore's actual DynamoDB code path using moto's mock_aws -
this exercises the real boto3 calls (create_table, put_item, get_item)
against an in-memory fake AWS, so it's a genuine test of the DynamoDB
wiring, not just a fake standing in for it."""

from moto import mock_aws

from promptsentinel.policy.models import Policy
from promptsentinel.policy.store import PolicyStore


@mock_aws
def test_get_policy_returns_settings_defaults_when_none_saved():
    store = PolicyStore(table_name="test-policy", region="us-east-1")
    store.ensure_table()

    policy = store.get_policy("default")

    assert policy.policy_id == "default"
    assert 0.0 <= policy.redact_threshold <= 1.0
    assert 0.0 <= policy.block_threshold <= 1.0


@mock_aws
def test_save_and_get_policy_round_trips():
    store = PolicyStore(table_name="test-policy", region="us-east-1")
    store.ensure_table()

    saved = Policy(policy_id="strict", redact_threshold=0.3, block_threshold=0.6)
    store.save_policy(saved)

    fetched = store.get_policy("strict")

    assert fetched.policy_id == "strict"
    assert fetched.redact_threshold == 0.3
    assert fetched.block_threshold == 0.6


@mock_aws
def test_ensure_table_is_idempotent():
    store = PolicyStore(table_name="test-policy", region="us-east-1")
    store.ensure_table()
    store.ensure_table()  # must not raise on second call


@mock_aws
def test_different_policy_ids_are_independent():
    store = PolicyStore(table_name="test-policy", region="us-east-1")
    store.ensure_table()

    store.save_policy(Policy(policy_id="a", redact_threshold=0.2, block_threshold=0.4))
    store.save_policy(Policy(policy_id="b", redact_threshold=0.6, block_threshold=0.9))

    assert store.get_policy("a").redact_threshold == 0.2
    assert store.get_policy("b").redact_threshold == 0.6


@mock_aws
def test_overwriting_a_policy_updates_it():
    store = PolicyStore(table_name="test-policy", region="us-east-1")
    store.ensure_table()

    store.save_policy(Policy(policy_id="default", redact_threshold=0.5, block_threshold=0.85))
    store.save_policy(Policy(policy_id="default", redact_threshold=0.4, block_threshold=0.7))

    fetched = store.get_policy("default")
    assert fetched.redact_threshold == 0.4
    assert fetched.block_threshold == 0.7
