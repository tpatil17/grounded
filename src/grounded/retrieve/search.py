"""
search.py: the one entry point for retrieval. Reads the flags and runs the stages.

  RETRIEVAL_MODE = dense | sparse | hybrid      which ranking to build
  RERANK         = on | off                     whether a cross encoder reorders it

With RETRIEVAL_MODE=dense and RERANK=off this is exactly the Phase 1 retrieval.

Every search needs a principal. Its groups become a filter inside each Qdrant
query, so fusion and the reranker only ever see chunks the principal may read.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from grounded.config import settings
from grounded.retrieve import dense, hybrid, rerank, sparse
from grounded.retrieve.acl import Principal, acl_filter, allowed_groups, check_readable

log = logging.getLogger(__name__)


@dataclass
class Found:
    chunks: list[dict]                      # the top k, best first
    candidates: list[dict] | None = None    # what the reranker had to choose from; None if off
    seconds: dict[str, float] = field(default_factory=dict)    # per stage


def search(principal: Principal, question: str, k: int) -> Found:
    """The top k chunks this principal may read. Nothing at all for an invalid principal."""
    groups = allowed_groups(principal)
    if not groups:
        log.warning("search refused: missing, malformed or unknown principal")
        return Found([], [] if settings.rerank else None)
    allowed = acl_filter(groups)
    seconds: dict[str, float] = {}

    def timed(stage, function, *args):
        start = time.perf_counter()
        result = function(*args)
        seconds[stage] = time.perf_counter() - start
        return result

    depth = settings.candidate_k if settings.rerank else k
    if settings.retrieval_mode == "hybrid":
        # Fuse deep rankings even when only k are kept: agreement often sits further down.
        rankings = [timed("dense", dense.retrieve, question, settings.candidate_k, allowed),
                    timed("sparse", sparse.retrieve, question, settings.candidate_k, allowed)]
        ranked = timed("fuse", hybrid.rrf, rankings, settings.rrf_k)[:depth]
    elif settings.retrieval_mode == "sparse":
        ranked = timed("sparse", sparse.retrieve, question, depth, allowed)
    else:
        ranked = timed("dense", dense.retrieve, question, depth, allowed)

    check_readable(ranked, groups)
    if not settings.rerank:
        return Found(ranked, None, seconds)
    return Found(timed("rerank", rerank.rerank, question, ranked)[:k], ranked, seconds)
