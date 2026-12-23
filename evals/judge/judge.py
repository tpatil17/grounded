"""judge.py: ask a second model to grade one answer. Uncalibrated until Phase 5."""

from __future__ import annotations

import json

from grounded.config import settings
from grounded.generate.prompt import format_passages
from grounded.llm.client import LLMResult, complete

SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string"},
        "correctness": {"type": "string", "enum": ["correct", "partial", "incorrect"]},
        "faithful": {"type": "boolean"},
    },
    "required": ["reason", "correctness", "faithful"],
    "additionalProperties": False,
}


def judge(item: dict, shown: list[dict], answer: str) -> tuple[dict | None, LLMResult]:
    """Return (verdict, raw result). The verdict is None if the judge gave no usable reply."""
    user = (f"Question: {item['question']}\n\nReference answer: {item['answer']}\n\n"
            f"Passages:\n\n{format_passages(shown)}\n\nSystem's answer: {answer}")
    result = complete(settings.judge_model, settings.judge_prompt_path.read_text(), user,
                      effort=settings.judge_effort, max_tokens=settings.judge_max_tokens,
                      schema=SCHEMA)
    return (json.loads(result.text) if result.complete else None), result
