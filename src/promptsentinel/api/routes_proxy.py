"""The core WAF endpoint: POST /v1/proxy.

Request flow:
  1. Classify + rule-scan + semantic-check the incoming prompt (the
     semantic pre-filter was built in Phase 3 but not actually wired in
     until Phase 9 - it needed OpenSearch, which only gets containerized
     here).
  2. Load the current policy (redact/block thresholds) from DynamoDB via
     PolicyStore - see policy/store.py and api/routes_policy.py. Falls
     back to Settings defaults if no policy has been saved yet.
  3. Score it (allow / redact / block) via the shared scorer, combining
     all three signals against the policy's thresholds.
  4. block -> return immediately, never call the LLM backend, and never
     even look at context_documents (nothing to protect if we're not
     calling the LLM anyway).
     redact -> mask the offending span(s) in the prompt, forward the rest.
     allow -> forward the prompt as-is.
  5. If context_documents were supplied (RAG retrieval results), scan each
     one independently for *indirect* injection using the same three
     signals. A blocked document is dropped from the context entirely; a
     redacted one has just the offending span masked.
  6. Plant a fresh canary token in the system prompt sent to the backend.
  7. Call the backend (Bedrock by default) with the (possibly sanitized)
     prompt + context.
  8. Scan the backend's response for that same canary token. If it
     leaked, mask it out of the response before returning it to the
     caller and flag response_leak_detected.
  9. Log the decision (prompt hash, scores, action, latency) via
     AuditLogger before returning - every path through this function,
     including an early block, goes through _log_and_return so nothing
     skips the audit trail.
"""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from functools import lru_cache

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from promptsentinel.api.routes_audit import get_audit_logger
from promptsentinel.api.routes_policy import get_policy_store
from promptsentinel.audit.logger import AuditLogger, hash_prompt
from promptsentinel.audit.models import AuditRecord
from promptsentinel.backends.base import LLMBackend
from promptsentinel.backends.bedrock_backend import BedrockBackend
from promptsentinel.canary.leak_detector import check_response_for_leak, sanitize_leaked_response
from promptsentinel.canary.token_manager import generate_canary_token, plant_canary_in_system_prompt
from promptsentinel.config import settings
from promptsentinel.detection.classifier import (
    PromptInjectionClassifier,
    load_default_classifier,
)
from promptsentinel.detection.rules_engine import redact_matches, scan_for_known_patterns
from promptsentinel.detection.scorer import Action, score_request
from promptsentinel.detection.semantic_filter import SemanticPreFilter, load_default_embedding_model
from promptsentinel.policy.store import PolicyStore
from promptsentinel.rag.indirect_injection import build_sanitized_context, scan_documents
from promptsentinel.vectorstore.opensearch_client import OpenSearchVectorStore

router = APIRouter()


class ProxyRequest(BaseModel):
    prompt: str
    system_prompt: str | None = None
    context_documents: list[str] | None = None


class ProxyResponse(BaseModel):
    request_id: str
    action: str
    risk_score: float
    reason: str
    response: str | None = None
    documents_scanned: int = 0
    documents_flagged: int = 0
    response_leak_detected: bool = False


def get_classifier() -> PromptInjectionClassifier:
    """Real classifier, loaded once and cached (see lru_cache on
    load_default_classifier). Tests override this dependency with a fake -
    see tests/integration/test_proxy.py."""
    return load_default_classifier(settings.classifier_model_id)


def get_backend() -> LLMBackend:
    """Backend selection based on settings.llm_backend. Only 'bedrock' is
    implemented in Phase 4 - see openai_compatible_backend.py for the
    planned extension point."""
    if settings.llm_backend == "bedrock":
        return BedrockBackend(region=settings.bedrock_region, model_id=settings.bedrock_model_id)
    raise NotImplementedError(f"Backend '{settings.llm_backend}' is not yet supported")


@lru_cache(maxsize=1)
def get_semantic_filter() -> SemanticPreFilter:
    """Real semantic pre-filter (Phase 3, wired in properly here in Phase
    9): loads the embedding model (network access to huggingface.co
    required the first time) and connects to OpenSearch. Requires the
    index to already exist - run scripts/build_semantic_index.py first.
    Cached so the embedding model and OpenSearch client are only set up
    once. Tests override this dependency with a fake - see
    tests/integration/test_proxy.py."""
    embedding_model = load_default_embedding_model(settings.embedding_model_id)
    vector_store = OpenSearchVectorStore(host=settings.opensearch_host)
    return SemanticPreFilter(embedding_model=embedding_model, vector_store=vector_store)


def _log_and_return(
    audit_logger: AuditLogger,
    request_id: str,
    start_time: float,
    prompt: str,
    response: ProxyResponse,
) -> ProxyResponse:
    latency_ms = (time.perf_counter() - start_time) * 1000
    record = AuditRecord(
        request_id=request_id,
        timestamp=datetime.now(timezone.utc).isoformat(),
        prompt_hash=hash_prompt(prompt),
        action=response.action,
        risk_score=response.risk_score,
        reason=response.reason,
        documents_scanned=response.documents_scanned,
        documents_flagged=response.documents_flagged,
        response_leak_detected=response.response_leak_detected,
        latency_ms=latency_ms,
    )
    audit_logger.log_decision(record)
    return response


@router.post("/v1/proxy", response_model=ProxyResponse)
def proxy_request(
    request: ProxyRequest,
    classifier: PromptInjectionClassifier = Depends(get_classifier),
    backend: LLMBackend = Depends(get_backend),
    policy_store: PolicyStore = Depends(get_policy_store),
    audit_logger: AuditLogger = Depends(get_audit_logger),
    semantic_filter: SemanticPreFilter = Depends(get_semantic_filter),
) -> ProxyResponse:
    request_id = str(uuid.uuid4())
    start_time = time.perf_counter()

    policy = policy_store.get_policy()

    classifier_result = classifier.classify(request.prompt)
    rule_matches = scan_for_known_patterns(request.prompt)
    semantic_match = semantic_filter.check(request.prompt)

    prompt_scoring = score_request(
        classifier_result=classifier_result,
        rule_matches=rule_matches,
        redact_threshold=policy.redact_threshold,
        block_threshold=policy.block_threshold,
        semantic_match=semantic_match,
    )

    if prompt_scoring.action == Action.BLOCK:
        response = ProxyResponse(
            request_id=request_id,
            action=prompt_scoring.action.value,
            risk_score=prompt_scoring.risk_score,
            reason=prompt_scoring.reason,
            response=None,
        )
        return _log_and_return(audit_logger, request_id, start_time, request.prompt, response)

    outbound_prompt = request.prompt
    if prompt_scoring.action == Action.REDACT:
        outbound_prompt = redact_matches(request.prompt, rule_matches)

    overall_risk_score = prompt_scoring.risk_score
    overall_reason = prompt_scoring.reason
    documents_scanned = 0
    documents_flagged = 0

    if request.context_documents:
        doc_results = scan_documents(
            documents=request.context_documents,
            classifier=classifier,
            redact_threshold=policy.redact_threshold,
            block_threshold=policy.block_threshold,
            semantic_filter=semantic_filter,
        )
        documents_scanned = len(doc_results)
        flagged = [r for r in doc_results if r.scoring.action != Action.ALLOW]
        documents_flagged = len(flagged)

        if flagged:
            overall_risk_score = max(overall_risk_score, max(r.scoring.risk_score for r in flagged))
            flagged_summary = "; ".join(
                f"doc[{r.index}] {r.scoring.action.value}: {r.scoring.reason}" for r in flagged
            )
            overall_reason = f"{overall_reason}; {flagged_summary}"

        sanitized_context = build_sanitized_context(doc_results)
        if sanitized_context:
            outbound_prompt = f"Context information:\n{sanitized_context}\n\nUser question: {outbound_prompt}"

    canary_token = generate_canary_token()
    outbound_system_prompt = plant_canary_in_system_prompt(request.system_prompt, canary_token)

    llm_response = backend.generate(prompt=outbound_prompt, system_prompt=outbound_system_prompt)

    leak_check = check_response_for_leak(llm_response, canary_token)
    response_leak_detected = leak_check.matched
    final_response = llm_response
    if response_leak_detected:
        final_response = sanitize_leaked_response(llm_response, canary_token)
        overall_reason = f"{overall_reason}; canary token leaked in response"

    response = ProxyResponse(
        request_id=request_id,
        action=prompt_scoring.action.value,
        risk_score=overall_risk_score,
        reason=overall_reason,
        response=final_response,
        documents_scanned=documents_scanned,
        documents_flagged=documents_flagged,
        response_leak_detected=response_leak_detected,
    )
    return _log_and_return(audit_logger, request_id, start_time, request.prompt, response)
