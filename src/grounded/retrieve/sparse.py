"""sparse.py: find the chunks that share the most telling words with the question (BM25)."""

from __future__ import annotations

from qdrant_client import models

from grounded.config import settings
from grounded.retrieve.bm25 import question_vector
from grounded.retrieve.dense import _client


def retrieve(question: str, k: int) -> list[dict]:
    """The top k chunks, best first. Fewer than k if few chunks share a word with the question."""
    vector = question_vector(question)
    hits = _client().query_points(
        settings.index_name,
        query=models.SparseVector(indices=list(vector), values=list(vector.values())),
        using=settings.sparse_vector_name,
        limit=k,
        with_payload=True,
        search_params=models.SearchParams(exact=True),
    ).points
    return [{**hit.payload, "score": hit.score} for hit in hits]
