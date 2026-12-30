"""
hybrid.py: merge rankings with reciprocal rank fusion (RRF).

A chunk earns 1 / (k + rank) from every ranking it appears in. Only the rank is
used, so cosine similarities and BM25 scores never have to share a scale. A large
k flattens the curve: agreeing in both rankings beats being first in just one.
"""

from __future__ import annotations


def rrf(rankings: list[list[dict]], k: int) -> list[dict]:
    """One merged ranking, best first. Ties go to the smaller chunk ID, so the order is repeatable."""
    scores: dict[str, float] = {}
    chunks: dict[str, dict] = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, 1):
            cid = chunk["chunk_id"]
            scores[cid] = scores.get(cid, 0.0) + 1 / (k + rank)
            chunks[cid] = chunk
    order = sorted(scores, key=lambda cid: (-scores[cid], cid))
    return [{**chunks[cid], "score": scores[cid]} for cid in order]
