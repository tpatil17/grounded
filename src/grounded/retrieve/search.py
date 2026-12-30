"""
search.py: the one entry point for retrieval. Reads the flags and runs the stages.

  RETRIEVAL_MODE = dense | sparse | hybrid      which ranking to build
  RERANK         = on | off                     whether a cross encoder reorders it

With RETRIEVAL_MODE=dense and RERANK=off this is exactly the Phase 1 retrieval.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from grounded.config import settings
from grounded.retrieve import dense, hybrid, rerank, sparse


@dataclass
class Found:
    chunks: list[dict]                      # the top k, best first
    candidates: list[dict] | None = None    # what the reranker had to choose from; None if off
    seconds: dict[str, float] = field(default_factory=dict)    # per stage


def search(question: str, k: int) -> Found:
    seconds: dict[str, float] = {}

    def timed(stage, function, *args):
        start = time.perf_counter()
        result = function(*args)
        seconds[stage] = time.perf_counter() - start
        return result

    depth = settings.candidate_k if settings.rerank else k
    if settings.retrieval_mode == "hybrid":
        # Fuse deep rankings even when only k are kept: agreement often sits further down.
        rankings = [timed("dense", dense.retrieve, question, settings.candidate_k),
                    timed("sparse", sparse.retrieve, question, settings.candidate_k)]
        ranked = timed("fuse", hybrid.rrf, rankings, settings.rrf_k)[:depth]
    elif settings.retrieval_mode == "sparse":
        ranked = timed("sparse", sparse.retrieve, question, depth)
    else:
        ranked = timed("dense", dense.retrieve, question, depth)

    if not settings.rerank:
        return Found(ranked, None, seconds)
    return Found(timed("rerank", rerank.rerank, question, ranked)[:k], ranked, seconds)
