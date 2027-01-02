"""sparse.py: find the chunks that share the most telling words with the question (BM25)."""

from __future__ import annotations

from qdrant_client import models

from grounded.config import settings
from grounded.retrieve.acl import require_filter
from grounded.retrieve.bm25 import question_vector
from grounded.retrieve.dense import _client


def retrieve(question: str, k: int, allowed: models.Filter) -> list[dict]:
    """
    The top k allowed chunks, best first. Fewer than k if few chunks share a word
    with the question.

    The filter is used twice. `query_filter` decides which chunks can be returned.
    `idf.corpus` decides which chunks are counted to tell how rare a word is: without
    it, words in another team's notes would change this principal's scores.
    """
    vector = question_vector(question)
    hits = _client().query_points(
        settings.index_name,
        query=models.SparseVector(indices=list(vector), values=list(vector.values())),
        using=settings.sparse_vector_name,
        query_filter=require_filter(allowed),
        limit=k,
        with_payload=True,
        search_params=models.SearchParams(exact=True, idf=models.IdfCorpusParams(corpus=allowed)),
    ).points
    return [{**hit.payload, "score": hit.score} for hit in hits]
