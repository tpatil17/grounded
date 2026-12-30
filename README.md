# Grounded

A RAG system that answers questions over SEC 10-K filings with passage level citations. Each component is measured against a naive baseline. The full plan is in [docs/SPEC.md](docs/SPEC.md).

## Phase 2: hybrid retrieval and reranking

Suite `grounded_10k_v1`, 130 answerable questions, 19,708 chunks. Retrieval metrics only, no LLM calls.

| configuration | recall@1 | recall@5 | recall@10 | MRR | questions gained / lost at 5 | p50 / p95 latency |
|---|---|---|---|---|---|---|
| dense (baseline) | 0.108 | 0.377 | 0.546 | 0.215 | - | 8 / 10 ms |
| sparse (BM25) | 0.100 | 0.208 | 0.285 | 0.144 | +9 / -31 | 4 / 6 ms |
| hybrid (RRF, k = 60) | 0.115 | 0.346 | 0.431 | 0.209 | +14 / -18 | 16 / 20 ms |
| **dense + rerank** | 0.285 | **0.585** | 0.715 | **0.423** | +37 / -10 | 2,981 / 3,238 ms |
| hybrid + rerank | 0.292 | 0.569 | 0.685 | 0.416 | +38 / -13 | 3,023 / 3,270 ms |
| dense + rerank, without chunk IDs | 0.200 | 0.508 | 0.646 | 0.327 | +32 / -15 | 2,904 / 3,160 ms |

recall@5 by source and split. Own set and FinanceBench use different evidence matching, so do not compare across columns.

| configuration | own core (18) | FinanceBench core (43) | FinanceBench derived (69) |
|---|---|---|---|
| dense (baseline) | 0.667 | 0.442 | 0.261 |
| sparse (BM25) | 0.722 | 0.186 | 0.087 |
| hybrid (RRF, k = 60) | 0.667 | 0.465 | 0.188 |
| dense + rerank | 0.778 | 0.628 | 0.507 |
| hybrid + rerank | 0.889 | 0.558 | 0.493 |
| dense + rerank, without chunk IDs | 0.722 | 0.581 | 0.406 |

What this shows:

- **The reranker made the difference.** It reads the top 50 candidates and lifts recall@5 by 21 points over dense alone.
- **BM25 did not help overall.** No question contains a figure to match exactly, and many chunks never name their company, so BM25 often returns the wrong one. It did help on the small own set.
- **Dense + rerank and hybrid + rerank are close to tied:** they differ by 2 questions out of 130.
- **Showing the reranker the chunk ID,** which names the company and year, accounts for about 8 of the 21 points.
- **The cost is latency:** about 3 seconds per question on an Apple M1 Pro.

### Answers: baseline against dense + rerank

One full run on the winning configuration, all 135 questions. The judge is not calibrated until Phase 5.

| metric | baseline | dense + rerank | change |
|---|---|---|---|
| recall@5 | 0.377 | 0.585 | +0.208 |
| MRR | 0.215 | 0.423 | +0.208 |
| correct | 0.363 | 0.511 | +0.148 |
| partially correct | 0.044 | 0.096 | +0.052 |
| faithful | 0.964 | 0.940 | -0.025 |
| citation accuracy | 0.466 | 0.539 | +0.073 |
| declined an answerable question | 0.569 | 0.362 | -0.208 |
| declined an unanswerable question | 1.000 | 1.000 | 0.000 |

25 questions became correct and 5 stopped being correct. Faithfulness is measured on answered questions only: 5 of 83 answers were judged unfaithful, against 2 of 56 before. Four of the five are derived questions, which need a calculation.

One question is worth 0.8 points, and the best configuration was picked on the same questions reported here. Latency excludes the API call that embeds a new question.

Dense + rerank is the default. Reproduce any row by setting the flags, for example `RETRIEVAL_MODE=dense RERANK=off make eval-retrieval NAME=my_run` for the baseline, and build the table with `make ablation RUNS="run_a run_b"`.
