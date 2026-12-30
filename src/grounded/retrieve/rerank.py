"""
rerank.py: reorder candidates with a cross encoder.

Dense and sparse search compare a question with chunks that were encoded long
before the question existed. A cross encoder reads the question and one chunk
together, which is more accurate but needs one model pass per chunk, so it only
sees a short list of candidates.
"""

from __future__ import annotations

from functools import lru_cache

from grounded.config import settings
from grounded.generate.prompt import format_passages, full_text


@lru_cache(maxsize=1)
def _model():
    # Imported here so torch is only loaded when RERANK=on.
    import torch
    from sentence_transformers import CrossEncoder
    # Identity keeps the raw score: a sigmoid could round two good chunks to the same 1.0.
    return CrossEncoder(settings.rerank_model, revision=settings.rerank_revision,
                        device=settings.rerank_device, activation_fn=torch.nn.Identity())


def passage(chunk: dict) -> str:
    """With the ID, the same text the answer model sees. The ID names the company and year."""
    return format_passages([chunk]) if settings.rerank_show_id else full_text(chunk)


def rerank(question: str, candidates: list[dict]) -> list[dict]:
    """The same chunks, best first, with the cross encoder's score."""
    if not candidates:
        return []
    scores = _model().predict([(question, passage(c)) for c in candidates],
                              batch_size=settings.rerank_batch, show_progress_bar=False)
    scored = [{**c, "score": float(s)} for c, s in zip(candidates, scores)]
    return sorted(scored, key=lambda c: (-c["score"], c["chunk_id"]))
