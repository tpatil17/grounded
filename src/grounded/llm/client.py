"""
client.py: one function, complete(), in front of OpenAI and Anthropic.

The provider is picked from the model name. Every finished response is cached on
disk under a hash of the full request, so repeating an eval costs nothing and
gives identical text. These models do not accept a temperature, so the cache is
also what makes a run repeatable.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from functools import lru_cache

import anthropic
import openai

from grounded.config import settings


@dataclass
class LLMResult:
    text: str
    model: str              # the model name the API reports, logged with each run
    input_tokens: int
    output_tokens: int      # includes hidden reasoning tokens
    latency_s: float        # of the original call, even when served from the cache
    complete: bool          # False if refused or cut off by max_tokens
    cached: bool = False


def complete(model: str, system: str, user: str, *, effort: str, max_tokens: int,
             tier: str = "default", schema: dict | None = None) -> LLMResult:
    """Send one prompt. With a schema, the reply is JSON that follows it."""
    request = dict(model=model, system=system, user=user, effort=effort,
                   max_tokens=max_tokens, tier=tier, schema=schema)
    key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
    path = settings.cache_dir / "llm" / f"{key}.json"
    if path.exists():
        return LLMResult(**{**json.loads(path.read_text()), "cached": True})

    call = _anthropic if model.startswith("claude") else _openai
    start = time.perf_counter()
    result = call(**request)
    result.latency_s = round(time.perf_counter() - start, 3)
    if result.complete:     # a refused or truncated reply should be retried next time
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(result)))
    return result


@lru_cache(maxsize=1)
def _openai_client() -> openai.OpenAI:
    if settings.openai_api_key is None:
        raise RuntimeError("OPENAI_API_KEY is not set")
    return openai.OpenAI(api_key=settings.openai_api_key.get_secret_value(),
                         timeout=settings.llm_timeout_s, max_retries=settings.llm_max_retries)


@lru_cache(maxsize=1)
def _anthropic_client() -> anthropic.Anthropic:
    if settings.anthropic_api_key is None:
        raise RuntimeError("ANTHROPIC_API_KEY is not set")
    return anthropic.Anthropic(api_key=settings.anthropic_api_key.get_secret_value(),
                               timeout=settings.llm_timeout_s, max_retries=settings.llm_max_retries)


def _openai(model, system, user, effort, max_tokens, tier, schema) -> LLMResult:
    extra = {}
    if schema:
        extra["text"] = {"format": {"type": "json_schema", "name": "reply",
                                    "schema": schema, "strict": True}}
    resp = _openai_client().responses.create(
        model=model, instructions=system, input=user, reasoning={"effort": effort},
        max_output_tokens=max_tokens, service_tier=tier, store=False, **extra)
    return LLMResult(resp.output_text, resp.model, resp.usage.input_tokens,
                     resp.usage.output_tokens, 0.0, resp.status == "completed")


def _anthropic(model, system, user, effort, max_tokens, tier, schema) -> LLMResult:
    output_config = {"effort": effort}
    if schema:
        output_config["format"] = {"type": "json_schema", "schema": schema}
    resp = _anthropic_client().messages.create(
        model=model, system=system, messages=[{"role": "user", "content": user}],
        max_tokens=max_tokens, output_config=output_config)
    text = "".join(block.text for block in resp.content if block.type == "text")
    return LLMResult(text, resp.model, resp.usage.input_tokens,
                     resp.usage.output_tokens, 0.0, resp.stop_reason == "end_turn")
