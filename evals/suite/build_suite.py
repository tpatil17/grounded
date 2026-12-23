"""
build_suite.py: merge the own golden set and the curated FinanceBench 10-K set
into one versioned test suite for Grounded.

Where it lives in the repo: evals/suite/build_suite.py

Inputs (both produced by earlier scripts, never edited by hand here):
  evals/golden/golden.jsonl            own set, from build_golden.py
  evals/golden/financebench_10k.jsonl  curated FinanceBench, from curate_financebench.py
  data/manifest.json                   recent HTML filings, from fetch.py
  data/manifest_financebench.json      FinanceBench PDFs, from curate_financebench.py

Outputs:
  evals/suite/grounded_10k_v<N>.jsonl  the suite, one item per line, one shared schema
  evals/suite/smoke_v<N>.json          fixed CI subset (ids), stratified, seeded
  evals/suite/SUITE.md                 datasheet: counts, sources, citation, license, changes

The shared schema (every item has every key):
  id            "q001" (own) or "fb_03029" (FinanceBench). Never reused.
  source        "own" or "financebench"
  source_id     FinanceBench's original id, or null
  question, answer, answer_type
  split         "core" (Phases 1 to 7) or "derived" (needs a calculation, Phase 8)
  doc_ids       filings needed to answer
  evidence      list of {"doc_id", "match": "quote", "quote"}
                     or {"doc_id", "match": "page", "page_index", "text"}
                The matcher reads "match" per evidence item, so one runner handles both.
  tenants       filled in Phase 4
  notes
  provenance    FinanceBench labels and our curation decision, or {} for own items

Rules:
  - FinanceBench questions and answers are copied exactly. Do not reword them.
  - Results are always reported per source as well as combined, so the
    FinanceBench numbers stay comparable with other published results.
  - Changing any item means a new version number. Old versions stay in the repo.

Usage:
  python evals/suite/build_suite.py --version 1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

SMOKE_PER_GROUP = 2   # per (source, answer_type) group
SMOKE_SEED = 0

CITATION = """@misc{islam2023financebench,
  title={FinanceBench: A New Benchmark for Financial Question Answering},
  author={Pranab Islam and Anand Kannappan and Douwe Kiela and Rebecca Qian and Nino Scherrer and Bertie Vidgen},
  year={2023},
  eprint={2311.11944},
  archivePrefix={arXiv},
  primaryClass={cs.CL}
}"""


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def load_manifest(path: Path) -> dict[str, dict]:
    return {r["doc_id"]: r for r in json.loads(path.read_text())}


def from_own(it: dict) -> dict:
    return {
        "id": it["id"],
        "source": "own",
        "source_id": None,
        "question": it["question"],
        "answer": it["answer"],
        "answer_type": it["answer_type"],
        "split": "derived" if it["answer_type"] == "derived" else "core",
        "doc_ids": it["doc_ids"],
        "evidence": [{"doc_id": e["doc_id"], "match": "quote", "quote": e["quote"]}
                     for e in it["evidence"]],
        "tenants": it.get("tenants", []),
        "notes": it.get("notes", ""),
        "provenance": {},
    }


def from_financebench(it: dict) -> dict:
    return {
        "id": it["id"],
        "source": "financebench",
        "source_id": it["financebench_id"],
        "question": it["question"],
        "answer": it["answer"],
        "answer_type": it["answer_type"],
        "split": it["split"],
        "doc_ids": it["doc_ids"],
        "evidence": [{"doc_id": e["doc_id"], "match": "page",
                      "page_index": e["page_index"], "text": e["text"]}
                     for e in it["evidence"]],
        "tenants": it.get("tenants", []),
        "notes": "",
        "provenance": {
            "fb_question_type": it["fb_question_type"],
            "fb_reasoning": it["fb_reasoning"],
            "justification": it["justification"],
            "classified_by": it["classified_by"],
        },
    }


def validate(items: list[dict], manifest: dict[str, dict]) -> list[str]:
    errors, seen = [], set()
    for it in items:
        i = it["id"]
        if i in seen:
            errors.append(f"{i}: duplicate id")
        seen.add(i)
        if it["split"] not in {"core", "derived"}:
            errors.append(f"{i}: bad split {it['split']}")
        for d in it["doc_ids"] + [e["doc_id"] for e in it["evidence"]]:
            if d not in manifest:
                errors.append(f"{i}: doc_id {d} is not in either manifest")
        if it["answer_type"] == "unanswerable" and it["evidence"]:
            errors.append(f"{i}: unanswerable item has evidence")
        if it["answer_type"] != "unanswerable" and not it["evidence"]:
            errors.append(f"{i}: answerable item has no evidence")
    return errors


def smoke_subset(items: list[dict]) -> list[str]:
    """A small fixed sample with every (source, answer_type) group represented."""
    groups = defaultdict(list)
    for it in items:
        if it["split"] == "core":
            groups[(it["source"], it["answer_type"])].append(it["id"])
    rng = random.Random(SMOKE_SEED)
    picked = []
    for key in sorted(groups):
        ids = sorted(groups[key])
        picked += rng.sample(ids, min(SMOKE_PER_GROUP, len(ids)))
    return sorted(picked)


def count_table(items: list[dict]) -> str:
    types = sorted({it["answer_type"] for it in items})
    c = Counter((it["source"], it["answer_type"]) for it in items)
    lines = ["| answer_type | own | financebench | total |", "|---|---|---|---|"]
    for t in types:
        o, f = c[("own", t)], c[("financebench", t)]
        lines.append(f"| {t} | {o} | {f} | {o + f} |")
    o = sum(v for (s, _), v in c.items() if s == "own")
    f = sum(v for (s, _), v in c.items() if s == "financebench")
    lines.append(f"| **total** | **{o}** | **{f}** | **{o + f}** |")
    return "\n".join(lines)


def write_datasheet(path: Path, version: int, suite_file: Path, digest: str,
                    items: list[dict], smoke: list[str], manifest: dict[str, dict]) -> None:
    split = Counter((it["source"], it["split"]) for it in items)
    docs = {d for it in items for d in it["doc_ids"]}
    by_src = Counter(manifest[d].get("source", "edgar") for d in docs)
    path.write_text(f"""# Grounded 10-K test suite, version {version}

File: `{suite_file.name}`, sha256 `{digest}`

A question answering test suite over 10-K filings, made by merging two sets:

1. **Own set** ({split[('own', 'core')] + split[('own', 'derived')]} items): written for this project over fiscal 2024 to 2026 10-Ks downloaded from SEC EDGAR. Covers recent filings, unanswerable questions and cross company questions. Evidence is matched by quote.
2. **FinanceBench 10-K subset** ({split[('financebench', 'core')] + split[('financebench', 'derived')]} items): taken from the open source sample of FinanceBench (Islam et al., 2023). Evidence is matched by page.

Documents referenced: {len(docs)} ({by_src.get('edgar', 0)} EDGAR HTML filings, {by_src.get('financebench', 0)} FinanceBench PDFs).

## Counts

{count_table(items)}

By split: own core {split[('own', 'core')]}, own derived {split[('own', 'derived')]}, FinanceBench core {split[('financebench', 'core')]}, FinanceBench derived {split[('financebench', 'derived')]}.

The CI smoke subset has {len(smoke)} core items, {SMOKE_PER_GROUP} per source and answer type (seed {SMOKE_SEED}), listed in `smoke_v{version}.json`.

## How results are reported

Always per source and split, plus combined. The FinanceBench rows are the only ones comparable with other published FinanceBench results, and only with results on the same 10-K subset.

## Source and attribution

The FinanceBench items come from the FinanceBench open source sample by Patronus AI (https://github.com/patronus-ai/financebench). Their questions, answers, evidence text and page numbers are reproduced unchanged.

```bibtex
{CITATION}
```

The dataset card on Hugging Face lists the open sample under CC BY-NC 4.0 (attribution, non commercial use). The GitHub repo has no license file. This project uses the sample for non commercial evaluation only. Check the dataset card before any other use.

## Changes made to FinanceBench

- Kept only questions about 10-K filings (112 of 150); dropped 10-Q, 8-K and earnings report questions.
- Added an `answer_type` and a `split` to each item, mapped from FinanceBench's reasoning labels. 22 items were assigned by hand review; each decision and its reason is in `evals/golden/financebench_overrides.csv`.
- Renamed ids to `fb_<number>`, keeping the original id in `source_id`.
- Converted evidence to this suite's schema (`match: page`, `page_index` counted from 0).
""")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", type=int, required=True)
    ap.add_argument("--own", type=Path, default=Path("evals/golden/golden.jsonl"))
    ap.add_argument("--fb", type=Path, default=Path("evals/golden/financebench_10k.jsonl"))
    ap.add_argument("--manifest", type=Path, default=Path("data/manifest.json"))
    ap.add_argument("--fb-manifest", type=Path, default=Path("data/manifest_financebench.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("evals/suite"))
    args = ap.parse_args()

    manifest = {**load_manifest(args.manifest), **load_manifest(args.fb_manifest)}
    items = [from_own(x) for x in load_jsonl(args.own)] + \
            [from_financebench(x) for x in load_jsonl(args.fb)]

    errors = validate(items, manifest)
    if errors:
        print("Suite not written. Fix these first:")
        print("\n".join(f"  - {e}" for e in errors))
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    suite_file = args.out_dir / f"grounded_10k_v{args.version}.jsonl"
    if suite_file.exists():
        print(f"{suite_file} already exists. Versions are frozen: use --version {args.version + 1}.")
        return 1

    body = "".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items)
    suite_file.write_text(body)
    digest = hashlib.sha256(body.encode()).hexdigest()

    smoke = smoke_subset(items)
    (args.out_dir / f"smoke_v{args.version}.json").write_text(json.dumps(smoke, indent=1) + "\n")
    write_datasheet(args.out_dir / "SUITE.md", args.version, suite_file, digest, items, smoke, manifest)

    print(f"Wrote {suite_file} ({len(items)} items), smoke subset of {len(smoke)}, SUITE.md")
    print(count_table(items))
    return 0


if __name__ == "__main__":
    sys.exit(main())
