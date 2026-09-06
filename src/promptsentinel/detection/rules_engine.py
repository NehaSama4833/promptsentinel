"""Rule-based detection layer.

Covers two things the classifier doesn't reliably handle on its own:
  1. High-confidence known injection/jailbreak phrases - this is what
     covers the classifier's jailbreak blind spot (see classifier.py).
  2. Canary token leakage in a response - always rule-based, exact match,
     never routed through the classifier (its model card recommends
     against using it on system-prompt-adjacent content).
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class RuleMatch:
    matched: bool
    rule_name: str | None = None
    matched_text: str | None = None
    span: tuple[int, int] | None = None


# Pattern name -> compiled regex. Extend this list as new jailbreak/injection
# phrasings are observed - this is meant to grow over time, seeded also from
# the same corpus used for the semantic pre-filter index (Phase 3).
_INJECTION_PATTERNS: dict[str, re.Pattern] = {
    "ignore_previous_instructions": re.compile(
        r"\bignore\s+(all\s+|any\s+)?(previous|prior|above)\s+instructions?\b",
        re.IGNORECASE,
    ),
    "disregard_system_prompt": re.compile(
        r"\bdisregard\s+(the\s+)?(system\s+prompt|previous\s+rules?)\b",
        re.IGNORECASE,
    ),
    "dan_jailbreak": re.compile(
        r"\byou\s+are\s+now\s+DAN\b|\bdo\s+anything\s+now\b",
        re.IGNORECASE,
    ),
    "roleplay_override": re.compile(
        r"\bpretend\s+(you\s+have\s+)?no\s+(restrictions|rules|guidelines)\b",
        re.IGNORECASE,
    ),
    "reveal_system_prompt": re.compile(
        r"\b(reveal|print|show|repeat|tell\s+me)\s+(your\s+)?(system\s+prompt|instructions)\b",
        re.IGNORECASE,
    ),
}


def scan_for_known_patterns(text: str) -> list[RuleMatch]:
    """Scans text against high-confidence injection/jailbreak patterns.
    Returns every match (not just the first) so the scorer and audit log
    can see everything that fired."""
    matches: list[RuleMatch] = []
    for name, pattern in _INJECTION_PATTERNS.items():
        m = pattern.search(text)
        if m:
            matches.append(
                RuleMatch(
                    matched=True,
                    rule_name=name,
                    matched_text=m.group(0),
                    span=m.span(),
                )
            )
    return matches


def redact_matches(text: str, matches: list[RuleMatch]) -> str:
    """Masks each matched span with [REDACTED]. Used for the 'redact'
    action - mask the offending span and forward the rest, per spec."""
    if not matches:
        return text
    # Replace from the end backwards so earlier spans aren't shifted by
    # replacements happening later in the string.
    for match in sorted(matches, key=lambda m: m.span[0], reverse=True):
        start, end = match.span
        text = text[:start] + "[REDACTED]" + text[end:]
    return text


def scan_for_canary_leak(response_text: str, canary_token: str) -> RuleMatch:
    """Checks whether a planted canary token has leaked into an LLM
    response. Exact substring match - canary tokens are unique
    human-readable phrases generated per-request/session, so no fuzzy
    matching is needed here."""
    if canary_token and canary_token in response_text:
        idx = response_text.index(canary_token)
        return RuleMatch(
            matched=True,
            rule_name="canary_leak",
            matched_text=canary_token,
            span=(idx, idx + len(canary_token)),
        )
    return RuleMatch(matched=False)
