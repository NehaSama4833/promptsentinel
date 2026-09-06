import pytest

from promptsentinel.policy.models import Policy


def test_default_policy_has_sane_defaults():
    policy = Policy()
    assert policy.policy_id == "default"
    assert policy.redact_threshold < policy.block_threshold


def test_thresholds_must_be_between_0_and_1():
    with pytest.raises(ValueError):
        Policy(redact_threshold=-0.1, block_threshold=0.5)
    with pytest.raises(ValueError):
        Policy(redact_threshold=0.5, block_threshold=1.5)


def test_redact_threshold_cannot_exceed_block_threshold():
    with pytest.raises(ValueError):
        Policy(redact_threshold=0.9, block_threshold=0.5)


def test_equal_thresholds_are_allowed():
    policy = Policy(redact_threshold=0.5, block_threshold=0.5)
    assert policy.redact_threshold == policy.block_threshold


def test_custom_policy_id_is_preserved():
    policy = Policy(policy_id="strict-tenant", redact_threshold=0.3, block_threshold=0.6)
    assert policy.policy_id == "strict-tenant"
