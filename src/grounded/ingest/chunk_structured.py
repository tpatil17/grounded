"""
chunk_structured.py: cut a filing where its structure changes.

  Text    a chunk starts at a heading, never crosses a 10-K item, and holds at
          most chunk_tokens. Short sections join the next one.
  Tables  one chunk each, under the headings and the sentence above it. A table
          over table_max_tokens is split by rows, and every part repeats them
          together with the header row.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import tiktoken

from grounded.config import settings
from grounded.generate.prompt import full_text
from grounded.ingest.chunk import Chunk, chunk_document
from grounded.ingest.parse_naive import ParsedDoc
from grounded.ingest.parse_structured import Block, Filing

CAPTION_CHARS = 300            # a longer paragraph above a table is not its caption
SECTION_CHARS = 200            # some risk factor headings are whole sentences


@dataclass
class StructuredChunk(Chunk):
    context: str = ""          # shown to every model, never read by the evidence matcher
    company: str = ""
    fiscal_year: int = 0
    section: str = ""
    is_table: bool = False


@lru_cache(maxsize=1)
def _encoding() -> tiktoken.Encoding:
    return tiktoken.get_encoding(settings.chunk_tokenizer)


def count(text: str) -> int:
    return len(_encoding().encode(text, disallowed_special=()))


def split_rows(prefix: str, header: str, rows: list[str], limit: int) -> list[str]:
    """Tables as text, each within the limit unless a single row is larger than that."""
    if count(header) > limit // 2:                 # too long to repeat: treat it as a row
        header, rows = "", [header, *rows]
    top = "\n".join(filter(None, [prefix, header]))
    parts, part, used = [], [], count(top)
    for row in rows:
        size = count(row) + 1                      # +1 for the line break
        if part and used + size > limit:
            parts.append(part)
            part, used = [], count(top)
        part.append(row)
        used += size
    return ["\n".join(filter(None, [top, *part])) for part in [*parts, part] if part]


def table_texts(block: Block, before: Block | None) -> list[str]:
    caption = ""
    if before and before.kind == "text" and len(before.text) <= CAPTION_CHARS:
        caption = before.text
    prefix = "\n".join(filter(None, [block.section.replace(" > ", "\n") or block.item, caption]))
    if count(prefix) > settings.table_max_tokens // 3:
        prefix = caption or block.item
    return split_rows(prefix, block.header, block.rows, settings.table_max_tokens)


def chunk_filing(filing: Filing, record: dict) -> list[StructuredChunk]:
    company = record.get("company_name") or record["company"]
    chunks: list[StructuredChunk] = []
    open_blocks: list[Block] = []                  # the text chunk being filled

    def add(text: str, blocks: list[Block], is_table: bool) -> None:
        first, pages = blocks[0], [b.page for b in blocks if b.page is not None]
        section = " > ".join(filter(None, [first.item, first.section]))
        context = ""
        if settings.chunk_context:
            # Headings that already open the chunk are not repeated.
            above = first.section if first.section.split(" > ")[0] not in text else ""
            parts = [company, f"fiscal {record['fiscal_year']}", first.item, above]
            context = " | ".join(p[:SECTION_CHARS] for p in parts if p)
        chunk = StructuredChunk(
            chunk_id=f"{filing.doc_id}:{len(chunks):04d}", doc_id=filing.doc_id, text=text, n_tokens=0,
            page_start=min(pages) if pages else None, page_end=max(pages) if pages else None,
            context=context, company=company, fiscal_year=record["fiscal_year"],
            section=section, is_table=is_table)
        chunk.n_tokens = count(full_text(vars(chunk)))
        chunks.append(chunk)

    def close() -> None:
        if open_blocks:
            add("\n".join(b.text for b in open_blocks), open_blocks, False)
            open_blocks.clear()

    before: Block | None = None
    for block in filing.blocks:
        if block.kind == "table":
            # Headings waiting for text go to the table, which repeats them. Any others are kept.
            if all(b.kind == "heading" and b.text in block.section.split(" > ") for b in open_blocks):
                open_blocks.clear()
            elif all(b.kind == "heading" for b in open_blocks):
                close()
            for text in table_texts(block, before):
                add(text, [block], True)           # the page is the table's, not its heading's
        else:
            filled = count("\n".join(b.text for b in open_blocks)) if open_blocks else 0
            size = count(block.text)
            after_text = bool(open_blocks) and open_blocks[-1].kind != "heading"
            if open_blocks and (
                    block.item != open_blocks[-1].item
                    or (block.kind == "heading" and after_text and filled >= settings.section_min_tokens)
                    or filled + size + 1 > settings.chunk_tokens
                    # A gap means only tables in between; spanning them would claim their pages.
                    or (block.page is not None and block.page > open_blocks[-1].page + 1)):
                close()
            if size > settings.chunk_tokens:
                close()
                for window in chunk_document(ParsedDoc(filing.doc_id, block.text, None), settings.chunk_tokens,
                                             settings.chunk_overlap, settings.chunk_tokenizer):
                    add(window.text, [block], False)
            else:
                open_blocks.append(block)
        before = block
    close()
    return chunks
