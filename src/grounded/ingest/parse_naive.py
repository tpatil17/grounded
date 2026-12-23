"""
parse_naive.py: turn a filing into plain text, ignoring all structure.

This is the deliberately naive baseline. Table cells become words separated by
spaces, so a number loses its row and column. Phase 3 is meant to fix that.

  HTML (EDGAR)        -> one long text, no page numbers
  PDF (FinanceBench)  -> the text of each page, joined, remembering where in the
                         joined text each page starts
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from bs4 import BeautifulSoup
from pypdf import PdfReader

_SPACES = re.compile(r"[^\S\n]+")        # any whitespace except newlines
_NEWLINES = re.compile(r"\s*\n\s*")


@dataclass
class ParsedDoc:
    doc_id: str
    text: str
    page_starts: list[int] | None        # character offset of each page; None for HTML


def squeeze(text: str) -> str:
    """Collapse runs of spaces to one space and runs of blank lines to one newline."""
    text = text.encode("utf-8", "replace").decode("utf-8")   # PDFs can hold broken characters
    return _NEWLINES.sub("\n", _SPACES.sub(" ", text)).strip()


def parse_html(path: Path) -> str:
    """Visible text. Drops the same tags as evals/golden/build_golden.py, but keeps case."""
    soup = BeautifulSoup(path.read_bytes(), "html.parser")
    for tag in soup.find_all(["script", "style", "ix:header"]):
        tag.decompose()
    return squeeze(soup.get_text(" "))


def parse_pdf(path: Path) -> list[str]:
    """One text per page. Index 0 is the first page, matching FinanceBench's page_index."""
    return [squeeze(page.extract_text() or "") for page in PdfReader(path).pages]


def join_pages(doc_id: str, pages: list[str]) -> ParsedDoc:
    starts, offset = [], 0
    for page in pages:
        starts.append(offset)
        offset += len(page) + 1          # +1 for the newline between pages
    return ParsedDoc(doc_id, "\n".join(pages), starts)


def parse(doc_id: str, path: Path) -> ParsedDoc:
    if path.suffix.lower() == ".pdf":
        return join_pages(doc_id, parse_pdf(path))
    return ParsedDoc(doc_id, parse_html(path), None)
