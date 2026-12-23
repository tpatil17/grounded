"""
dense.py: find the chunks whose vectors are closest to the question's vector.

There is no filter by company or year: every question searches all filings, so
picking the wrong company or the wrong year shows up in the metrics.
"""

from __future__ import annotations

from functools import lru_cache

from qdrant_client import QdrantClient, models

from grounded.config import settings
from grounded.llm.embeddings import embed


@lru_cache(maxsize=1)
def _client() -> QdrantClient:
    return QdrantClient(url=settings.qdrant_url, timeout=60)


def retrieve(question: str, k: int) -> list[dict]:
    """The top k chunks, best first. Each is the stored chunk plus its score."""
    hits = _client().query_points(
        settings.index_name,
        query=embed([question])[0].tolist(),
        limit=k,
        with_payload=True,
        # Compare against every vector instead of the approximate index, so the
        # same question always returns the same chunks.
        search_params=models.SearchParams(exact=True),
    ).points
    return [{**hit.payload, "score": hit.score} for hit in hits]
