"""
dense.py: find the chunks whose vectors are closest to the question's vector.

The only filter is access control: `allowed` is part of the Qdrant query, so a chunk
the principal may not read is never scored. There is no filter by company or year,
so picking the wrong one shows up in the metrics.
"""

from __future__ import annotations

from functools import lru_cache

from qdrant_client import QdrantClient, models

from grounded.config import settings
from grounded.llm.embeddings import embed
from grounded.retrieve.acl import require_filter


@lru_cache(maxsize=1)
def _client() -> QdrantClient:
    return QdrantClient(url=settings.qdrant_url, timeout=60)


def retrieve(question: str, k: int, allowed: models.Filter) -> list[dict]:
    """The top k allowed chunks, best first. Each is the stored chunk plus its score."""
    hits = _client().query_points(
        settings.index_name,
        query=embed([question])[0].tolist(),
        query_filter=require_filter(allowed),
        limit=k,
        with_payload=True,
        # Compare against every vector instead of the approximate index, so the
        # same question always returns the same chunks.
        search_params=models.SearchParams(exact=True),
    ).points
    return [{**hit.payload, "score": hit.score} for hit in hits]
