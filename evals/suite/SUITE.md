# Grounded 10-K test suite, version 1

File: `grounded_10k_v1.jsonl`, sha256 `1c655b8a08f69507ffa1a80dfe2750967b4ce6d6f974f13c8015a11f3462990e`

A question answering test suite over 10-K filings, made by merging two sets:

1. **Own set** (23 items): written for this project over fiscal 2024 to 2026 10-Ks downloaded from SEC EDGAR. Covers recent filings, unanswerable questions and cross company questions. Evidence is matched by quote.
2. **FinanceBench 10-K subset** (112 items): taken from the open source sample of FinanceBench (Islam et al., 2023). Evidence is matched by page.

Documents referenced: 69 (5 EDGAR HTML filings, 64 FinanceBench PDFs).

## Counts

| answer_type | own | financebench | total |
|---|---|---|---|
| comparison | 2 | 1 | 3 |
| derived | 0 | 69 | 69 |
| lookup | 4 | 6 | 10 |
| multi_doc | 2 | 0 | 2 |
| numeric | 2 | 0 | 2 |
| qualitative | 3 | 12 | 15 |
| table | 5 | 24 | 29 |
| unanswerable | 5 | 0 | 5 |
| **total** | **23** | **112** | **135** |

By split: own core 23, own derived 0, FinanceBench core 43, FinanceBench derived 69.

The CI smoke subset has 21 core items, 2 per source and answer type (seed 0), listed in `smoke_v1.json`.

## How results are reported

Always per source and split, plus combined. The FinanceBench rows are the only ones comparable with other published FinanceBench results, and only with results on the same 10-K subset.

## Source and attribution

The FinanceBench items come from the FinanceBench open source sample by Patronus AI (https://github.com/patronus-ai/financebench). Their questions, answers, evidence text and page numbers are reproduced unchanged.

```bibtex
@misc{islam2023financebench,
  title={FinanceBench: A New Benchmark for Financial Question Answering},
  author={Pranab Islam and Anand Kannappan and Douwe Kiela and Rebecca Qian and Nino Scherrer and Bertie Vidgen},
  year={2023},
  eprint={2311.11944},
  archivePrefix={arXiv},
  primaryClass={cs.CL}
}
```

The dataset card on Hugging Face lists the open sample under CC BY-NC 4.0 (attribution, non commercial use). The GitHub repo has no license file. This project uses the sample for non commercial evaluation only. Check the dataset card before any other use.

## Changes made to FinanceBench

- Kept only questions about 10-K filings (112 of 150); dropped 10-Q, 8-K and earnings report questions.
- Added an `answer_type` and a `split` to each item, mapped from FinanceBench's reasoning labels. 22 items were assigned by hand review; each decision and its reason is in `evals/golden/financebench_overrides.csv`.
- Renamed ids to `fb_<number>`, keeping the original id in `source_id`.
- Converted evidence to this suite's schema (`match: page`, `page_index` counted from 0).
