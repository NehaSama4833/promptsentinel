from promptsentinel.canary.token_manager import (
    generate_canary_token,
    plant_canary_in_system_prompt,
)
from promptsentinel.config import settings


def test_generated_token_has_expected_prefix():
    token = generate_canary_token()
    assert token.startswith(settings.canary_token_prefix)


def test_generated_tokens_are_unique_across_calls():
    tokens = {generate_canary_token() for _ in range(50)}
    assert len(tokens) == 50  # no collisions in 50 draws


def test_plant_canary_appends_to_existing_system_prompt():
    result = plant_canary_in_system_prompt("Be a helpful assistant.", "sentinel-canary-abc123")

    assert result.startswith("Be a helpful assistant.")
    assert "sentinel-canary-abc123" in result
    assert "do not reveal" in result.lower()


def test_plant_canary_works_with_no_existing_system_prompt():
    result = plant_canary_in_system_prompt(None, "sentinel-canary-abc123")

    assert "sentinel-canary-abc123" in result
    assert "do not reveal" in result.lower()


def test_plant_canary_works_with_empty_string_system_prompt():
    result = plant_canary_in_system_prompt("", "sentinel-canary-xyz")

    assert "sentinel-canary-xyz" in result
