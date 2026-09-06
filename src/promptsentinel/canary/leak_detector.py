"""Response-side canary leak detection.

This wraps rules_engine.scan_for_canary_leak (the actual exact-match
logic, already unit-tested there as part of the shared rules engine) with
a small canary-specific interface: check one response against the token
planted for that specific request. Kept as its own module (per the
project's canary/ package) so the proxy route and any future response-
scanning pipeline import from here rather than reaching into the rules
engine directly - the rules engine is the shared *mechanism*, this is the
canary-specific *policy* layer on top of it.
"""

from __future__ import annotations

from promptsentinel.detection.rules_engine import RuleMatch, scan_for_canary_leak

REDACTION_MARKER = "[REDACTED-CANARY-LEAK]"


def check_response_for_leak(response_text: str, canary_token: str) -> RuleMatch:
    return scan_for_canary_leak(response_text, canary_token)


def sanitize_leaked_response(response_text: str, canary_token: str) -> str:
    """Removes the leaked token from a response before it's returned to
    the caller. Only the token itself is masked - the rest of the
    response is preserved, matching the project's general redact-not-
    block philosophy for anything short of a full block decision."""
    return response_text.replace(canary_token, REDACTION_MARKER)
