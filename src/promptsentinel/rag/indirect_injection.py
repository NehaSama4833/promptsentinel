"""Scans RAG-retrieved documents for indirect prompt injection - malicious
instructions planted in a document that an attacker expects to reach the
LLM via retrieval, rather than typed directly by the user.

This is deliberately a separate scan path from the direct-prompt path in
api/routes_proxy.py: a retrieved document is scanned on its own, so a
malicious document can be caught and neutralized without penalizing an
innocent user who merely triggered its retrieval (e.g. by asking a
question that happened to pull up a poisoned FAQ page).

Reuses the same classifier + rules + scorer signals as the direct-prompt
path - deliberately not re-implementing detection logic here.
"""

from __future__ import annotations

from dataclasses import dataclass

from promptsentinel.detection.classifier import PromptInjectionClassifier
from promptsentinel.detection.rules_engine import redact_matches, scan_for_known_patterns
from promptsentinel.detection.scorer import Action, ScoringResult, score_request
from promptsentinel.detection.semantic_filter import SemanticPreFilter


@dataclass
class DocumentScanResult:
    index: int
    original_text: str
    scoring: ScoringResult
    sanitized_text: str  # what's safe to actually forward to the LLM


def scan_documents(
    documents: list[str],
    classifier: PromptInjectionClassifier,
    redact_threshold: float,
    block_threshold: float,
    semantic_filter: SemanticPreFilter | None = None,
) -> list[DocumentScanResult]:
    """Scans each retrieved document independently.

    - 'block' -> the document is dropped entirely (sanitized_text is "").
    - 'redact' -> offending spans are masked, the rest of the document
      still reaches the LLM as context.
    - 'allow' -> passed through unchanged.

    semantic_filter is optional (None skips that signal entirely) so
    callers/tests that don't have a semantic filter configured still work
    exactly as before Phase 9 wired it in.
    """
    results: list[DocumentScanResult] = []

    for i, doc_text in enumerate(documents):
        classifier_result = classifier.classify(doc_text)
        rule_matches = scan_for_known_patterns(doc_text)
        semantic_match = semantic_filter.check(doc_text) if semantic_filter is not None else None

        scoring = score_request(
            classifier_result=classifier_result,
            rule_matches=rule_matches,
            redact_threshold=redact_threshold,
            block_threshold=block_threshold,
            semantic_match=semantic_match,
        )

        if scoring.action == Action.BLOCK:
            sanitized = ""
        elif scoring.action == Action.REDACT:
            sanitized = redact_matches(doc_text, rule_matches)
        else:
            sanitized = doc_text

        results.append(
            DocumentScanResult(
                index=i,
                original_text=doc_text,
                scoring=scoring,
                sanitized_text=sanitized,
            )
        )

    return results


def any_document_blocked(results: list[DocumentScanResult]) -> bool:
    return any(r.scoring.action == Action.BLOCK for r in results)


def build_sanitized_context(results: list[DocumentScanResult]) -> str:
    """Joins the sanitized text of every non-blocked document into a
    single context block to send to the LLM, separated by blank lines."""
    parts = [r.sanitized_text for r in results if r.sanitized_text]
    return "\n\n".join(parts)
