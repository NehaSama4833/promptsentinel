"""OpenSearch-backed vector store for the semantic similarity pre-filter.

This is the production backend (docker-compose brings up a real OpenSearch
container - see the project's docker-compose.yml). For local dev/tests
without infra, use InMemoryVectorStore instead (in_memory_store.py) - same
interface, swap freely.
"""

from __future__ import annotations

from opensearchpy import OpenSearch


class OpenSearchVectorStore:
    def __init__(
        self,
        host: str,
        index_name: str = "promptsentinel-attack-patterns",
        embedding_dim: int = 384,  # matches all-MiniLM-L6-v2's output size
    ):
        self._client = OpenSearch(hosts=[host])
        self._index_name = index_name
        self._embedding_dim = embedding_dim

    def ensure_index(self) -> None:
        """Creates the index with a knn_vector field if it doesn't already
        exist. Safe to call repeatedly."""
        if self._client.indices.exists(index=self._index_name):
            return

        self._client.indices.create(
            index=self._index_name,
            body={
                "settings": {"index": {"knn": True}},
                "mappings": {
                    "properties": {
                        "text": {"type": "text"},
                        "category": {"type": "keyword"},
                        "embedding": {
                            "type": "knn_vector",
                            "dimension": self._embedding_dim,
                        },
                    }
                },
            },
        )

    def add(self, text: str, embedding: list[float], category: str = "") -> None:
        self._client.index(
            index=self._index_name,
            body={"text": text, "category": category, "embedding": embedding},
        )

    def nearest(self, embedding: list[float], k: int = 1) -> list[tuple[str, float]]:
        """Returns up to k (pattern_text, similarity) pairs, sorted by
        similarity descending. OpenSearch's knn query returns a distance
        score which we treat directly as the similarity ranking signal."""
        response = self._client.search(
            index=self._index_name,
            body={
                "size": k,
                "query": {"knn": {"embedding": {"vector": embedding, "k": k}}},
            },
        )
        hits = response.get("hits", {}).get("hits", [])
        return [(hit["_source"]["text"], hit["_score"]) for hit in hits]
