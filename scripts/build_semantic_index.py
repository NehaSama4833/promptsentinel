"""Embeds the seed attack patterns and indexes them into OpenSearch, so the
semantic pre-filter has something to compare incoming prompts against.

Requires:
  - internet access to huggingface.co (downloads the embedding model the
    first time)
  - a running OpenSearch instance (docker-compose up, or PS_OPENSEARCH_HOST
    pointing at one)

Usage:
    python scripts/build_semantic_index.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from promptsentinel.config import settings  # noqa: E402
from promptsentinel.detection.semantic_filter import load_default_embedding_model  # noqa: E402
from promptsentinel.vectorstore.opensearch_client import OpenSearchVectorStore  # noqa: E402


def load_seed_patterns() -> list[dict[str, str]]:
    data_dir = Path(__file__).resolve().parent.parent / "data" / "attack_patterns"
    sys.path.insert(0, str(data_dir))
    from seed_patterns import SEED_PATTERNS  # type: ignore

    return SEED_PATTERNS


def run() -> None:
    print(f"Loading embedding model: {settings.embedding_model_id}")
    model = load_default_embedding_model(settings.embedding_model_id)

    print(f"Connecting to OpenSearch at {settings.opensearch_host}")
    store = OpenSearchVectorStore(host=settings.opensearch_host)
    store.ensure_index()

    patterns = load_seed_patterns()
    print(f"Indexing {len(patterns)} seed patterns...")

    for pattern in patterns:
        embedding = model.encode(pattern["text"]).tolist()
        store.add(text=pattern["text"], embedding=embedding, category=pattern["category"])

    print("Done. Semantic pre-filter index is ready.")


if __name__ == "__main__":
    run()
