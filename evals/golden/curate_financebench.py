"""
curate_financebench.py: turn the FinanceBench open sample into Grounded's 10-K benchmark.

Where it lives in the repo: evals/golden/curate_financebench.py

What it does:
  1. Loads the 150 open source FinanceBench questions and their document metadata
     (downloads them from the public GitHub repo if they are not on disk yet).
  2. Keeps only questions about 10-K filings (drops 10-Q, 8-K and earnings reports).
  3. Maps FinanceBench's labels onto Grounded's answer types and splits them into:
       core    : answerable by retrieval plus reading (Phases 1 to 7)
       derived : need a calculation or a judgment built on one (Phase 8)
     Questions whose type cannot be decided by rule are flagged for your review.
  4. Applies your review decisions from financebench_overrides.csv, if it exists.
  5. Writes evals/golden/financebench_10k.jsonl and a review sheet
     evals/golden/financebench_10k_review.csv.
  6. Optionally downloads the PDFs those questions need (--download-pdfs),
     with a sha256 manifest, skipping files already on disk.

Evidence matching for these items is by PAGE, not by quote. FinanceBench gives
the page each piece of evidence is on, counted from 0 (page_index 59 is the
60th page). PDF text extraction mangles words ("Cash Flow s"), so exact quote
matching would fail for reasons that have nothing to do with retrieval quality.
A retrieved chunk counts as relevant if it comes from the evidence document and
its page range includes the evidence page. Your parser must therefore record
the page range of every chunk.

FinanceBench: Islam et al. 2023, "FinanceBench: A New Benchmark for Financial
Question Answering", https://github.com/patronus-ai/financebench. Check the
repo's license and credit it in the README.

Usage:
  python curate_financebench.py                    # curate, write jsonl + review csv
  python curate_financebench.py --download-pdfs    # also fetch the 10-K PDFs
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

REPO_RAW = "https://raw.githubusercontent.com/patronus-ai/financebench/main"
QUESTIONS_FILE = "financebench_open_source.jsonl"
DOCS_FILE = "financebench_document_information.jsonl"

# Words that show an evidence page is a financial statement or table.
STATEMENT_HINTS = (
    "consolidated", "statement of", "statements of", "balance sheet",
    "(in millions", "(millions", "(in thousands", "cash flow",
)


def fetch(url: str, retries: int = 6) -> bytes:
    """GET with backoff. GitHub answers 429 when downloads come too fast."""
    for attempt in range(retries):
        req = Request(url, headers={"User-Agent": "grounded-curation-script"})
        try:
            with urlopen(req, timeout=60) as resp:
                return resp.read()
        except HTTPError as exc:
            if exc.code not in (429, 500, 502, 503) or attempt == retries - 1:
                raise
            wait = int(exc.headers.get("Retry-After") or 0) or 15 * 2 ** attempt
            print(f"  HTTP {exc.code}, waiting {wait}s before retrying")
            time.sleep(wait)
    raise RuntimeError(f"gave up on {url}")


def load_jsonl(path: Path, url: str) -> list[dict]:
    if not path.exists():
        print(f"downloading {url}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(fetch(url))
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def looks_like_statement(evidence: list[dict]) -> bool:
    text = " ".join(e["evidence_text"] for e in evidence).lower()
    return any(hint in text for hint in STATEMENT_HINTS)


def classify(q: dict) -> tuple[str, str, bool, str]:
    """
    Return (answer_type, split, needs_review, rule) for one FinanceBench question.

    FinanceBench labels each question with a question_reasoning string such as
    "Information extraction" or "Numerical reasoning OR Logical reasoning".
    The 14 "novel-generated" 10-K questions have no label, so they go to review.
    """
    reasoning = (q.get("question_reasoning") or "").lower()

    if "numerical reasoning" in reasoning:
        # Any calculation, including yes/no judgments built on one
        # ("is this a capital intensive business?").
        return "derived", "derived", False, "numerical reasoning"

    if reasoning.strip() == "information extraction":
        if looks_like_statement(q["evidence"]):
            return "table", "core", False, "extraction from a statement page"
        return "lookup", "core", False, "extraction from text"

    if "logical reasoning" in reasoning:
        return "qualitative", "core", True, "logical reasoning without a calculation"

    return "unreviewed", "core", True, "no reasoning label (novel-generated)"


def load_overrides(path: Path) -> dict[str, dict]:
    """
    Optional file with your decisions. Columns: id, answer_type, keep
      answer_type: one of lookup, table, numeric, comparison, qualitative, derived (blank = keep proposed)
      keep:        yes or no (blank = yes)
    """
    if not path.exists():
        return {}
    with path.open(newline="") as f:
        return {row["id"].strip(): row for row in csv.DictReader(f) if row.get("id")}


VALID_TYPES = {"lookup", "table", "numeric", "comparison", "qualitative", "derived"}


def curate(questions: list[dict], docs: dict[str, dict], overrides: dict[str, dict]) -> list[dict]:
    items = []
    for q in questions:
        doc = docs[q["doc_name"]]
        if doc["doc_type"].lower() != "10k":
            continue

        answer_type, split, needs_review, rule = classify(q)
        item_id = "fb_" + q["financebench_id"].rsplit("_", 1)[-1]

        ov = overrides.get(item_id)
        if ov:
            if (ov.get("keep") or "yes").strip().lower() == "no":
                continue
            new_type = (ov.get("answer_type") or "").strip().lower()
            if new_type:
                if new_type not in VALID_TYPES:
                    raise ValueError(f"{item_id}: answer_type '{new_type}' is not one of {sorted(VALID_TYPES)}")
                answer_type = new_type
                split = "derived" if new_type == "derived" else "core"
                needs_review = False
                rule = "your review"

        items.append({
            "id": item_id,
            "source": "financebench",
            "financebench_id": q["financebench_id"],
            "question": q["question"],
            "answer": q["answer"],
            "answer_type": answer_type,
            "split": split,
            "doc_ids": [q["doc_name"]],
            "evidence": [
                {
                    "doc_id": e["doc_name"],
                    "page_index": int(e["evidence_page_num"]),  # counted from 0
                    "text": e["evidence_text"],
                }
                for e in q["evidence"]
            ],
            "match": "page",
            "company": q["company"],
            "fiscal_year": doc["doc_period"],
            "fb_question_type": q["question_type"],
            "fb_reasoning": q.get("question_reasoning"),
            "justification": q.get("justification"),
            "needs_review": needs_review,
            "classified_by": rule,
            "tenants": [],
        })
    return items


def write_review_csv(items: list[dict], path: Path) -> None:
    cols = ["id", "needs_review", "proposed_type", "split", "company", "fiscal_year",
            "question", "answer", "fb_reasoning", "classified_by", "answer_type", "keep"]
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for it in sorted(items, key=lambda x: (not x["needs_review"], x["split"], x["id"])):
            w.writerow([it["id"], "yes" if it["needs_review"] else "", it["answer_type"], it["split"],
                        it["company"], it["fiscal_year"], it["question"], it["answer"],
                        it["fb_reasoning"] or "", it["classified_by"], "", ""])


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_pdfs(items: list[dict], docs: dict[str, dict], out_dir: Path, manifest_path: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {}
    if manifest_path.exists():
        manifest = {r["doc_id"]: r for r in json.loads(manifest_path.read_text())}

    needed = sorted({d for it in items for d in it["doc_ids"]})
    for doc_id in needed:
        local = out_dir / f"{doc_id}.pdf"
        prev = manifest.get(doc_id)
        if local.exists() and prev and prev.get("sha256") == sha256_of(local):
            print(f"  [cached]  {doc_id}")
            continue
        url = f"{REPO_RAW}/pdfs/{doc_id}.pdf"
        fetched = not (local.exists() and local.stat().st_size > 0 and prev is None)
        if fetched:
            data = fetch(url)
            tmp = local.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(local)  # never leave a half written PDF under the real name
        meta = docs[doc_id]
        manifest[doc_id] = {
            "doc_id": doc_id,
            "source": "financebench",
            "company": meta["company"],
            "fiscal_year": meta["doc_period"],
            "form": "10-K",
            "url": url,
            "original_link": meta["doc_link"],
            "local_path": str(local),
            "sha256": sha256_of(local),
            "bytes": local.stat().st_size,
        }
        label = "fetched" if fetched else "on disk"
        print(f"  [{label}] {doc_id}  {manifest[doc_id]['bytes'] / 1e6:.1f} MB")
        # Save after every file so an interrupted run loses nothing.
        manifest_path.write_text(json.dumps(sorted(manifest.values(), key=lambda r: r["doc_id"]), indent=2) + "\n")
        if fetched:
            time.sleep(1.0)

    manifest_path.write_text(json.dumps(sorted(manifest.values(), key=lambda r: r["doc_id"]), indent=2) + "\n")
    print(f"PDF manifest: {manifest_path} ({len(manifest)} documents)")


def main() -> int:
    p = argparse.ArgumentParser(description="Curate FinanceBench into a 10-K only benchmark for Grounded.")
    p.add_argument("--cache", type=Path, default=Path("data/financebench"), help="where the raw FinanceBench files go")
    p.add_argument("--out", type=Path, default=Path("evals/golden/financebench_10k.jsonl"))
    p.add_argument("--review", type=Path, default=Path("evals/golden/financebench_10k_review.csv"))
    p.add_argument("--overrides", type=Path, default=Path("evals/golden/financebench_overrides.csv"))
    p.add_argument("--download-pdfs", action="store_true")
    p.add_argument("--pdf-dir", type=Path, default=Path("data/raw/financebench"))
    p.add_argument("--pdf-manifest", type=Path, default=Path("data/manifest_financebench.json"))
    args = p.parse_args()

    questions = load_jsonl(args.cache / QUESTIONS_FILE, f"{REPO_RAW}/data/{QUESTIONS_FILE}")
    docs = {d["doc_name"]: d for d in load_jsonl(args.cache / DOCS_FILE, f"{REPO_RAW}/data/{DOCS_FILE}")}

    items = curate(questions, docs, load_overrides(args.overrides))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(it) + "\n" for it in items))
    write_review_csv(items, args.review)

    print(f"FinanceBench open sample: {len(questions)} questions")
    print(f"10-K questions kept: {len(items)} across {len({d for it in items for d in it['doc_ids']})} filings, "
          f"{len({it['company'] for it in items})} companies")
    print("By split:      ", dict(Counter(it["split"] for it in items)))
    print("By answer type:", dict(Counter(it["answer_type"] for it in items)))
    print(f"Need your review: {sum(it['needs_review'] for it in items)}  (see {args.review})")
    print(f"Wrote {args.out}")

    if args.download_pdfs:
        download_pdfs(items, docs, args.pdf_dir, args.pdf_manifest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
