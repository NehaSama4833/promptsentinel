"""A simple in-memory nearest-neighbor vector store.

This is a real, working implementation (not a test mock) - useful for
local development or small deployments where standing up OpenSearch isn't
worth it yet. Pure Python, no numpy dependency, since the seed corpus is
small (tens to low hundreds of patterns). For larger corpora or production
scale, use OpenSearchVectorStore instead (see opensearch_client.py).
"""

from __future__ import annotations

import math


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


class InMemoryVectorStore:
    def __init__(self) -> None:
        self._entries: list[tuple[str, list[float]]] = []  # (pattern_text, embedding)

    def add(self, text: str, embedding: list[float]) -> None:
        self._entries.append((text, embedding))

    def nearest(self, embedding: list[float], k: int = 1) -> list[tuple[str, float]]:
        """Returns up to k (pattern_text, similarity) pairs, sorted by
        similarity descending."""
        scored = [
            (text, _cosine_similarity(embedding, stored_embedding))
            for text, stored_embedding in self._entries
        ]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:k]

    def __len__(self) -> int:
        return len(self._entries)
