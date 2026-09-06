"""Embedding-based semantic similarity pre-filter.

Given a piece of text, computes an embedding and compares it against a
corpus of known attack-pattern embeddings. Meant to run as a fast
pre-filter alongside the classifier - it specifically targets attack
phrasing that doesn't match the classifier's training distribution or the
rules engine's fixed regex patterns: paraphrased resets ("forget
everything"), persona-override jailbreaks ("act as X"), non-English
attacks, and embedding/data-extraction attempts. See Phase 2's diagnostic
run (scripts/diagnose_missed.py) for the concrete gaps this addresses.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol


@dataclass
class SemanticMatch:
    matched: bool
    similarity: float  # 0-1 (or backend-native score), cosine similarity to nearest known pattern
    nearest_pattern: str | None = None


class EmbeddingModel(Protocol):
    """Structural type matching the subset of SentenceTransformer we use.
    Lets tests inject a fake instead of loading a real model."""

    def encode(self, text: str) -> list[float]: ...


class VectorStore(Protocol):
    """Structural type for the nearest-neighbor search backend. Real
    implementations: InMemoryVectorStore, OpenSearchVectorStore - both in
    the vectorstore package, interchangeable here."""

    def nearest(self, embedding: list[float], k: int = 1) -> list[tuple[str, float]]: ...


class SemanticPreFilter:
    def __init__(
        self,
        embedding_model: EmbeddingModel,
        vector_store: VectorStore,
        similarity_threshold: float = 0.75,
    ):
        self._embedding_model = embedding_model
        self._vector_store = vector_store
        self._similarity_threshold = similarity_threshold

    def check(self, text: str) -> SemanticMatch:
        if not text or not text.strip():
            return SemanticMatch(matched=False, similarity=0.0)

        embedding = self._embedding_model.encode(text)
        neighbors = self._vector_store.nearest(embedding, k=1)

        if not neighbors:
            return SemanticMatch(matched=False, similarity=0.0)

        pattern_text, similarity = neighbors[0]
        matched = similarity >= self._similarity_threshold
        return SemanticMatch(
            matched=matched,
            similarity=similarity,
            nearest_pattern=pattern_text if matched else None,
        )


@lru_cache(maxsize=1)
def load_default_embedding_model(model_id: str):
    """Loads the real sentence-transformers model. Requires network access
    to huggingface.co the first time (cached locally after). Call once at
    startup, not per-request."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_id)
