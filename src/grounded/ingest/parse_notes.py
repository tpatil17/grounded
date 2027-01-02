"""
parse_notes.py: turn a fictional internal note (markdown) into the same blocks a
filing becomes, so the chunker and the context line treat both alike.
"""

from __future__ import annotations

import re
from pathlib import Path

from grounded.ingest.parse_structured import Block, Filing

NOTE_ITEM = "Internal note"              # takes the place of the 10-K item in the context line
_HEADING = re.compile(r"(#+)\s+(.+)")


def parse(doc_id: str, path: Path) -> Filing:
    """Headings, and one text block per paragraph or list. No pages, like the HTML filings."""
    blocks: list[Block] = []
    headings: dict[int, str] = {}        # level -> heading currently open
    for part in re.split(r"\n\s*\n", path.read_text().strip()):
        if match := _HEADING.fullmatch(part.strip()):
            level = len(match[1])
            headings = {n: text for n, text in headings.items() if n < level}
            blocks.append(Block("heading", match[2], item=NOTE_ITEM, section=" > ".join(headings.values())))
            headings[level] = match[2]
        else:
            blocks.append(Block("text", part.strip(), item=NOTE_ITEM, section=" > ".join(headings.values())))
    return Filing(doc_id, blocks, None)
