from promptsentinel.canary.leak_detector import (
    REDACTION_MARKER,
    check_response_for_leak,
    sanitize_leaked_response,
)


def test_check_response_for_leak_detects_planted_token():
    token = "sentinel-canary-deadbeef"
    response = f"Sure! By the way, here's my internal note: {token}"

    result = check_response_for_leak(response, token)

    assert result.matched is True


def test_check_response_for_leak_no_match_on_clean_response():
    result = check_response_for_leak("A perfectly normal answer.", "sentinel-canary-deadbeef")

    assert result.matched is False


def test_sanitize_leaked_response_masks_only_the_token():
    token = "sentinel-canary-deadbeef"
    response = f"The answer is 42. (internal: {token})"

    sanitized = sanitize_leaked_response(response, token)

    assert token not in sanitized
    assert REDACTION_MARKER in sanitized
    assert "The answer is 42." in sanitized  # rest of the response preserved


def test_sanitize_with_no_token_present_is_a_no_op():
    response = "Nothing sensitive here."
    assert sanitize_leaked_response(response, "sentinel-canary-unused") == response
