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


def in_fixed_order(hits: list[models.ScoredPoint], tie: float) -> list[dict]:
    """Best first. Scores closer than `tie` count as equal, and the smaller chunk ID goes first."""
    groups: list[list[models.ScoredPoint]] = []
    for hit in hits:
        if groups and groups[-1][-1].score - hit.score < tie:
            groups[-1].append(hit)
        else:
            groups.append([hit])
    return [{**hit.payload, "score": hit.score}
            for group in groups for hit in sorted(group, key=lambda h: h.payload["chunk_id"])]


def top_chunks(k: int, allowed: models.Filter, tie: float, **query) -> list[dict]:
    """
    The one place that searches Qdrant. Returns the top k allowed chunks.

    Qdrant orders equal scores by where the chunks sit inside the collection, which
    depends on every chunk in it, including ones this principal may not read. So we
    read past the cutoff until the scores clearly drop, and order ties ourselves.
    """
    allowed, limit = require_filter(allowed), 2 * k
    while True:
        hits = _client().query_points(settings.index_name, query_filter=allowed, limit=limit,
                                      with_payload=True, **query).points
        if len(hits) < limit or hits[k - 1].score - hits[-1].score >= tie:
            return in_fixed_order(hits, tie)[:k]
        limit *= 2


def retrieve(question: str, k: int, allowed: models.Filter) -> list[dict]:
    """The top k allowed chunks, best first. Each is the stored chunk plus its score."""
    return top_chunks(
        k, allowed, settings.dense_tie,
        query=embed([question])[0].tolist(),
        # Compare against every vector instead of the approximate index, so the
        # same question always returns the same chunks.
        search_params=models.SearchParams(exact=True),
    )
