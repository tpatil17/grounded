"""sparse.py: find the chunks that share the most telling words with the question (BM25)."""

from __future__ import annotations

from qdrant_client import models

from grounded.config import settings
from grounded.retrieve.acl import require_filter
from grounded.retrieve.bm25 import question_vector
from grounded.retrieve.dense import top_chunks


def retrieve(question: str, k: int, allowed: models.Filter) -> list[dict]:
    """
    The top k allowed chunks, best first. Fewer than k if few chunks share a word
    with the question.

    The filter is used twice. In `top_chunks` it decides which chunks can be returned.
    As `idf.corpus` it decides which chunks are counted to tell how rare a word is: without
    it, words in another team's notes would change this principal's scores.
    """
    vector = question_vector(question)
    return top_chunks(
        k, allowed, settings.sparse_tie,
        query=models.SparseVector(indices=list(vector), values=list(vector.values())),
        using=settings.sparse_vector_name,
        search_params=models.SearchParams(exact=True, idf=models.IdfCorpusParams(corpus=require_filter(allowed))),
    )
