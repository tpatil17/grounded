"""
chunk.py: cut a document into fixed size, overlapping windows of tokens.

The windows ignore sentences, tables and sections. The overlap means a short
passage cut by one window boundary is still whole in the neighbouring chunk.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass

import tiktoken

from grounded.ingest.parse_naive import ParsedDoc


@dataclass
class Chunk:
    chunk_id: str                 # "<doc_id>:<number>", for example AAPL_2026:0042
    doc_id: str
    text: str
    n_tokens: int
    page_start: int | None        # first and last page touched, counted from 0; None for HTML
    page_end: int | None


def chunk_document(doc: ParsedDoc, size: int, overlap: int, tokenizer: str) -> list[Chunk]:
    if not 0 <= overlap < size:
        raise ValueError("overlap must be at least 0 and smaller than the chunk size")
    enc = tiktoken.get_encoding(tokenizer)
    tokens = enc.encode(doc.text, disallowed_special=())
    if not tokens:
        return []
    # offsets[i] is the character position in doc.text where token i starts.
    _, offsets = enc.decode_with_offsets(tokens)
    offsets.append(len(doc.text))

    chunks: list[Chunk] = []
    for first in range(0, len(tokens), size - overlap):
        last = min(first + size, len(tokens))
        start, end = offsets[first], offsets[last]
        # Trim blank edges, so a stray newline never counts as touching a page.
        while start < end and doc.text[start].isspace():
            start += 1
        while end > start and doc.text[end - 1].isspace():
            end -= 1
        if start < end:
            chunks.append(Chunk(
                chunk_id=f"{doc.doc_id}:{len(chunks):04d}",
                doc_id=doc.doc_id,
                text=doc.text[start:end],
                n_tokens=last - first,
                page_start=page_of(start, doc.page_starts),
                page_end=page_of(end - 1, doc.page_starts),
            ))
        if last == len(tokens):
            break
    return chunks


def page_of(offset: int, page_starts: list[int] | None) -> int | None:
    """The page that contains this character: the last page starting at or before it."""
    return None if page_starts is None else bisect_right(page_starts, offset) - 1
