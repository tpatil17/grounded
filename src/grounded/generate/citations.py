"""citations.py: read chunk IDs, and "I don't know", back out of an answer."""

from __future__ import annotations

import re

from grounded.generate.prompt import NOT_FOUND

# "[AAPL_2026:0042]", and also "[AAPL_2026:0042, AAPL_2026:0043]" if the model groups them.
_BRACKETS = re.compile(r"\[([^\[\]]+)\]")
_CHUNK_ID = re.compile(r"[A-Za-z0-9_]+:\d{4}")


def cited_ids(answer: str) -> list[str]:
    """Distinct chunk IDs cited in the answer, in order of first appearance."""
    found = [cid for group in _BRACKETS.findall(answer) for cid in _CHUNK_ID.findall(group)]
    return list(dict.fromkeys(found))


def abstained(answer: str) -> bool:
    return NOT_FOUND in answer.upper()
