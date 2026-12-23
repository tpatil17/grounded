"""answer.py: one LLM call that answers a question from the retrieved chunks."""

from __future__ import annotations

from grounded.config import settings
from grounded.generate.prompt import SYSTEM, build_user_prompt
from grounded.llm.client import LLMResult, complete


def answer(question: str, chunks: list[dict]) -> LLMResult:
    return complete(
        settings.answer_model, SYSTEM,
        build_user_prompt(question, chunks[:settings.generation_k]),
        effort=settings.answer_effort,
        max_tokens=settings.answer_max_tokens,
        tier=settings.answer_service_tier,
    )
