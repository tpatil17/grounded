"""
check_docling.py: did Docling keep the numbers that pypdf sees on each page?

A page where many are missing usually holds a table that was mistaken for a
picture or lost cells. Only numbers with 3 or more digits count, and they are
compared without spaces and commas, because pypdf sometimes spaces digits out.

  python -m grounded.ingest.check_docling
"""

from __future__ import annotations

import json
import logging
import re
from multiprocessing import Pool
from pathlib import Path

from pypdf import PdfReader

from grounded.config import settings
from grounded.ingest.index import load_filings
from grounded.ingest.parse_structured import as_plain_doc, parse

_NUMBER = re.compile(r"\d[\d,.]*\d")


def check(filing: dict) -> list[dict]:
    """One row per page: how many numbers pypdf found, and which are missing from ours."""
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    doc = as_plain_doc(parse(filing["doc_id"], Path(filing["local_path"])))
    reader, rows = PdfReader(filing["local_path"]), []
    if len(reader.pages) != len(doc.page_starts):
        raise RuntimeError(f"{filing['doc_id']}: {len(doc.page_starts)} pages, the PDF has {len(reader.pages)}")
    ends = [*doc.page_starts[1:], len(doc.text) + 1]
    for page, (start, end) in enumerate(zip(doc.page_starts, ends)):
        ours = re.sub(r"[\s,|]", "", doc.text[start:end])
        numbers = [n.replace(",", "") for n in _NUMBER.findall(reader.pages[page].extract_text() or "")]
        numbers = [n for n in numbers if sum(c.isdigit() for c in n) >= 3]
        rows.append({"doc_id": filing["doc_id"], "page": page, "numbers": len(numbers),
                     "missing": [n for n in numbers if n not in ours]})
    return rows


def main() -> None:
    filings = [f for f in load_filings() if (settings.docling_dir / f"{f['doc_id']}.json").exists()]
    with Pool(settings.parse_workers) as pool:
        pages = [row for rows in pool.imap(check, filings) for row in rows]
    evidence = {(e["doc_id"], e["page_index"]) for line in settings.suite_path.open()
                for e in json.loads(line)["evidence"] if e["match"] == "page"}
    total, lost = sum(p["numbers"] for p in pages), sum(len(p["missing"]) for p in pages)
    print(f"{len(filings)} PDFs, {len(pages)} pages, {total:,} numbers, {lost:,} missing ({lost / total:.2%})")
    bad = sorted((p for p in pages if len(p["missing"]) >= 5 and len(p["missing"]) > 0.1 * p["numbers"]),
                 key=lambda p: -len(p["missing"]))
    print(f"{len(bad)} pages lost 5 or more numbers and over 10% of them:")
    for p in bad[:40]:
        mark = "  <- EVIDENCE PAGE" if (p["doc_id"], p["page"]) in evidence else ""
        print(f"  {p['doc_id']} page {p['page']}: {len(p['missing'])} of {p['numbers']}, e.g. {p['missing'][:4]}{mark}")
    hit = [p for p in pages if (p["doc_id"], p["page"]) in evidence]
    print(f"Evidence pages: {len(hit)} checked, {sum(bool(p['missing']) for p in hit)} with any number missing")


if __name__ == "__main__":
    main()
