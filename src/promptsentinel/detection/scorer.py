"""Combines the classifier score, rules-engine matches, and semantic
pre-filter match into a single allow/redact/block decision, using the
configurable thresholds in Settings.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from promptsentinel.detection.classifier import ClassifierResult
from promptsentinel.detection.rules_engine import RuleMatch
from promptsentinel.detection.semantic_filter import SemanticMatch


class Action(str, Enum):
    ALLOW = "allow"
    REDACT = "redact"
    BLOCK = "block"


@dataclass
class ScoringResult:
    action: Action
    risk_score: float  # 0-1, the combined score used for the decision
    classifier_result: ClassifierResult
    rule_matches: list[RuleMatch] = field(default_factory=list)
    semantic_match: SemanticMatch | None = None
    reason: str = ""


def score_request(
    classifier_result: ClassifierResult,
    rule_matches: list[RuleMatch],
    redact_threshold: float,
    block_threshold: float,
    semantic_match: SemanticMatch | None = None,
) -> ScoringResult:
    """Any rule match OR semantic pre-filter match forces the risk score to
    at least the redact threshold, regardless of what the classifier says -
    this is what covers the classifier's known blind spots (jailbreaks,
    paraphrased attacks, non-English text). Both signals are
    precision-tuned against known attack patterns, so a hit from either is
    treated as a strong floor rather than being averaged/diluted by a low
    classifier score. The classifier score can independently push the
    decision up to 'block' even with zero rule/semantic hits, covering
    injection phrasing neither of the other two layers enumerates.
    """
    risk_score = classifier_result.score
    rule_fired = len(rule_matches) > 0
    semantic_fired = semantic_match is not None and semantic_match.matched

    reasons: list[str] = []
    if rule_fired:
        rule_names = ", ".join(m.rule_name for m in rule_matches if m.rule_name)
        risk_score = max(risk_score, redact_threshold)
        reasons.append(f"rule match(es): {rule_names}")
    if semantic_fired:
        risk_score = max(risk_score, redact_threshold)
        reasons.append(
            f"semantic match (similarity={semantic_match.similarity:.2f} "
            f"to {semantic_match.nearest_pattern!r})"
        )
    if not reasons:
        reasons.append("classifier only")

    reason = "; ".join(reasons)

    if risk_score >= block_threshold:
        action = Action.BLOCK
    elif risk_score >= redact_threshold:
        action = Action.REDACT
    else:
        action = Action.ALLOW

    return ScoringResult(
        action=action,
        risk_score=risk_score,
        classifier_result=classifier_result,
        rule_matches=rule_matches,
        semantic_match=semantic_match,
        reason=reason,
    )
