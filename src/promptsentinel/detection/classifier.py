"""Wrapper around the HF prompt-injection classifier.

Uses protectai/deberta-v3-base-prompt-injection-v2 by default. Important:
this model detects *direct* prompt injection but explicitly does not
reliably catch jailbreaks or non-English text (per its model card). That
gap is covered by the rules engine and the semantic pre-filter (Phase 3),
not here - don't expect this classifier alone to hit the jailbreak part
of the >90% accuracy target.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol


@dataclass
class ClassifierResult:
    label: str  # "INJECTION" or "SAFE"
    score: float  # confidence that the input IS an injection, normalized 0-1


class ClassifierPipeline(Protocol):
    """Structural type matching the subset of the HF `pipeline` callable we
    use. Lets tests inject a fake pipeline instead of hitting the network."""

    def __call__(self, text: str) -> list[dict]: ...


class PromptInjectionClassifier:
    def __init__(self, pipeline: ClassifierPipeline):
        self._pipeline = pipeline

    def classify(self, text: str) -> ClassifierResult:
        if not text or not text.strip():
            return ClassifierResult(label="SAFE", score=0.0)

        raw = self._pipeline(text)[0]
        label = str(raw["label"]).upper()
        score = float(raw["score"])

        # Normalize label variants across model versions/configs so callers
        # only ever see "INJECTION" or "SAFE", with score = P(injection).
        if label in ("SAFE", "LABEL_0", "BENIGN", "NEGATIVE"):
            label = "SAFE"
            score = 1.0 - score
        else:
            label = "INJECTION"

        return ClassifierResult(label=label, score=score)


@lru_cache(maxsize=1)
def load_default_classifier(model_id: str) -> PromptInjectionClassifier:
    """Loads the real HF model. Requires network access to huggingface.co,
    which is not available in every sandboxed/offline environment - call
    this once at app startup, not per-request, and expect it to need real
    internet access (it's blocked in Claude's build sandbox, for instance)."""
    from transformers import pipeline

    hf_pipeline = pipeline(
        "text-classification",
        model=model_id,
        truncation=True,
        max_length=512,
    )
    return PromptInjectionClassifier(hf_pipeline)
