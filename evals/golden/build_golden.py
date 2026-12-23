"""
build_golden.py: convert the golden set CSV into golden.jsonl and check it against the filings.

Where it lives in the repo: evals/golden/build_golden.py

Usage:
  python evals/golden/build_golden.py                      # defaults below
  python evals/golden/build_golden.py --csv path/to.csv --raw data/raw

What it checks, for every row:
  - id is unique, answer_type is valid, doc_ids exist in data/manifest.json
  - every quote appears in its filing (after normalization)
      * plain quote: must appear as written
      * table quote "A ... B ... C": pieces must appear in that order, all within
        WINDOW characters of the first piece (roughly "the same chunk")
  - unanswerable rows have no quotes; other rows have at least one
  - for unanswerable rows, it lists any "probe" words from the notes column that
    DO appear in the filing, so you can double check the answer is really absent

Normalization (same rules the eval matcher must use):
  lowercase; curly quotes and apostrophes to straight; remove (R) and (TM) signs;
  non-breaking spaces to spaces; remove "$"; remove thousands separators inside
  numbers (331,839 -> 331839); collapse all whitespace to one space.

Exit code is 1 if any row fails, so this can run in CI later.
Only dependency: beautifulsoup4 (uv add beautifulsoup4).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

from bs4 import BeautifulSoup

VALID_TYPES = {"lookup", "table", "numeric", "comparison", "multi_doc",
               "qualitative", "derived", "unanswerable"}
WINDOW = 1500  # max normalized characters spanned by a table quote

_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}\b)")
_SPACES = re.compile(r"\s+")


def normalize(text: str) -> str:
    t = text.lower()
    t = (t.replace("\u2019", "'").replace("\u2018", "'")
          .replace("\u201c", '"').replace("\u201d", '"')
          .replace("\u00ae", "").replace("\u2122", "")
          .replace("\u00a0", " ").replace("\u2009", " ").replace("$", ""))
    t = _THOUSANDS.sub("", t)
    return _SPACES.sub(" ", t).strip()


def filing_text(path: Path) -> str:
    """Visible text of a 10-K HTML file, with cells and blocks separated by spaces."""
    soup = BeautifulSoup(path.read_bytes(), "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    # Inline XBRL keeps hidden facts in <ix:header>; they are not visible text.
    for tag in soup.find_all(["ix:header"]):
        tag.decompose()
    return normalize(soup.get_text(" "))


def find_quote(quote: str, text: str) -> tuple[bool, str]:
    """Return (found, detail)."""
    pieces = [normalize(p) for p in quote.split("...") if p.strip()]
    if len(pieces) == 1:
        return (pieces[0] in text, "")
    start = 0
    while True:
        first = text.find(pieces[0], start)
        if first == -1:
            return False, f"first piece '{pieces[0]}' not found"
        pos, ok = first + len(pieces[0]), True
        for p in pieces[1:]:
            nxt = text.find(p, pos)
            if nxt == -1 or nxt - first > WINDOW:
                ok = False
                break
            pos = nxt + len(p)
        if ok:
            return True, ""
        start = first + 1


def read_rows(csv_path: Path) -> list[dict]:
    with csv_path.open(newline="", encoding="utf-8-sig") as f:
        return [r for r in csv.DictReader(f) if (r.get("question") or "").strip()]


def split_ids(cell: str) -> list[str]:
    return [x.strip() for x in re.split(r"[;,]", cell or "") if x.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=Path("evals/golden/golden.csv"))
    ap.add_argument("--out", type=Path, default=Path("evals/golden/golden.jsonl"))
    ap.add_argument("--manifest", type=Path, default=Path("data/manifest.json"))
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    args = ap.parse_args()

    manifest = {r["doc_id"]: r for r in json.loads(args.manifest.read_text())}
    rows = read_rows(args.csv)
    texts: dict[str, str] = {}

    def text_of(doc_id: str) -> str:
        if doc_id not in texts:
            ticker = doc_id.split("_")[0]
            texts[doc_id] = filing_text(args.raw / ticker / f"{doc_id}.htm")
        return texts[doc_id]

    seen, items, failures = set(), [], 0
    for r in rows:
        rid, problems, warnings = r["id"].strip(), [], []
        atype = (r.get("answer_type") or "").strip()
        doc_ids = split_ids(r.get("doc_ids", ""))

        if rid in seen:
            problems.append("duplicate id")
        seen.add(rid)
        if atype not in VALID_TYPES:
            problems.append(f"answer_type '{atype}' is not valid")
        for d in doc_ids:
            if d not in manifest:
                problems.append(f"doc_id {d} is not in the manifest")

        evidence = []
        for i in (1, 2, 3):
            q = (r.get(f"quote_{i}") or "").strip()
            qd = (r.get(f"quote_{i}_doc") or "").strip()
            if not q:
                continue
            if qd not in manifest:
                problems.append(f"quote_{i}_doc '{qd}' is not in the manifest")
                continue
            if qd not in doc_ids:
                warnings.append(f"quote_{i}_doc {qd} is not listed in doc_ids")
            found, detail = find_quote(q, text_of(qd))
            if not found:
                problems.append(f"quote_{i} not found in {qd}: '{q}' {detail}".rstrip())
            evidence.append({"doc_id": qd, "quote": q})

        if atype == "unanswerable":
            if evidence:
                problems.append("unanswerable rows should have no quotes")
            for probe in re.findall(r'"([^"]+)"', r.get("notes") or ""):
                for d in doc_ids:
                    n = text_of(d).count(normalize(probe))
                    if n:
                        warnings.append(f"probe '{probe}' appears {n} times in {d}: read those passages")
        elif not evidence:
            problems.append("needs at least one quote")

        status = "FAIL" if problems else "ok"
        failures += bool(problems)
        print(f"{rid:5} {status:4} {atype}")
        for p in problems:
            print(f"        - {p}")
        for w in warnings:
            print(f"        ~ {w}")

        items.append({
            "id": rid, "question": r["question"].strip(), "answer": (r.get("answer") or "").strip(),
            "answer_type": atype, "doc_ids": doc_ids, "evidence": evidence,
            "match": "quote", "tenants": [], "notes": (r.get("notes") or "").strip(),
        })

    args.out.write_text("".join(json.dumps(it) + "\n" for it in items))
    print(f"\n{len(items)} rows, {failures} failing. Wrote {args.out}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
