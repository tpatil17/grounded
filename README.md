# Grounded

A RAG system that answers questions over SEC 10-K filings with passage level citations. Each component is measured against a naive baseline. The full plan is in [docs/SPEC.md](docs/SPEC.md).

## Phase 3: structure aware parsing

Same suite, 130 answerable questions. Retrieval is dense + rerank in every row; only the parsing and chunking change, one step at a time.

- **A, parser:** Docling for the PDFs and our own BeautifulSoup walk for the HTML. Tables become compact markdown. Same 512 token chunks as before.
- **B, chunks:** A, but chunks follow sections, and each table is its own chunk with its heading and caption. Long tables are split by rows and repeat the header row.
- **C, context:** B, plus a first line on each chunk with the company, fiscal year and section. The embedding, BM25, the reranker and the answer model see it. The evidence matcher does not.

| configuration | recall@1 | recall@5 | recall@10 | MRR | recall within 2,560 tokens | gained / lost at 5 | chunks (mean tokens) | p50 / p95 latency |
|---|---|---|---|---|---|---|---|---|
| naive (reference) | 0.285 | 0.585 | 0.715 | 0.423 | 0.585 | - | 19,708 (511) | 2,962 / 3,229 ms |
| A: structured parser | 0.292 | 0.623 | 0.777 | 0.428 | 0.623 | +20 / -15 | 19,815 (511) | 3,031 / 3,352 ms |
| B: A + section and table chunks | **0.338** | 0.608 | 0.738 | **0.453** | 0.662 | +19 / -16 | 31,288 (292) | 2,480 / 3,106 ms |
| **C: B + context line** | 0.285 | **0.654** | **0.823** | 0.447 | **0.762** | +25 / -16 | 31,288 (317) | 2,614 / 3,151 ms |

"Recall within 2,560 tokens" gives every configuration the same amount of text to read (5 chunks of 512), because recall@5 favours larger chunks.

recall@5 by group:

| configuration | table (29) | derived (69) | qualitative (15) | own core (18) | FinanceBench core (43) |
|---|---|---|---|---|---|
| naive (reference) | 0.690 | 0.507 | 0.667 | 0.778 | 0.628 |
| A | 0.724 | 0.536 | 0.733 | 0.889 | 0.651 |
| B | 0.690 | 0.565 | 0.667 | 0.611 | 0.674 |
| C | 0.897 | 0.536 | 0.800 | 0.722 | 0.814 |

What this shows:

- **The context line did most of the work.** Without it, a small table chunk does not say whose table it is or which year it covers. It raised the share of questions whose evidence reaches the reranker from 0.79 (B) to 0.94 (C).
- **Table questions gained most:** recall@5 went from 0.690 to 0.897, with no table question lost.
- **Parsing alone was not a clear win.** 20 questions gained and 15 lost at 5 is within noise.
- **C's lead at recall@5 is not conclusive either** (sign test p = 0.21). It is firmer at recall@10 (p = 0.02) and within 2,560 tokens (+33 / -10, p < 0.01).
- **Derived questions are still weak.** Their evidence is found more often but tends to land at ranks 6 to 10, and recall@1 fell from 0.203 to 0.159.

### Answers: naive against C

One full run on C, all 135 questions, with 5 chunks shown to the answer model as before.

| metric | naive | C | change |
|---|---|---|---|
| correct | 0.511 | 0.556 | +0.044 |
| partially correct | 0.096 | 0.141 | +0.044 |
| faithful | 0.940 | 0.990 | +0.050 |
| citation accuracy | 0.539 | 0.600 | +0.061 |
| declined an answerable question | 0.362 | 0.262 | -0.100 |
| declined an unanswerable question | 1.000 | 1.000 | 0.000 |

18 questions became correct and 12 stopped being correct, so the gain in correct answers could be chance (p = 0.36). The answer model read about 1,660 tokens per question instead of 2,560, because C's chunks are smaller.

C's parsing and chunking are the default. To build the index, run `make parse` (about 90 minutes on an M1 Pro, resumable) and then `make ingest`. The naive path needs all three flags: `PARSER=naive CHUNKER=fixed CHUNK_CONTEXT=off`.

### Hybrid again, on the new chunks

In Phase 2, hybrid + rerank was 2 questions behind dense + rerank. Many chunks did not name their company, so BM25 often returned the wrong one. The context line now names it, so both were measured again on C's chunks.

| metric | dense + rerank | hybrid + rerank | change |
|---|---|---|---|
| recall@1 | 0.285 | 0.292 | +0.008 |
| recall@5 | 0.654 | 0.715 | +0.062 |
| recall@10 | 0.823 | 0.808 | -0.015 |
| MRR | 0.447 | 0.461 | +0.014 |
| evidence reached the reranker | 0.938 | 0.892 | -0.046 |
| correct | 0.556 | 0.600 | +0.044 |
| partially correct | 0.141 | 0.096 | -0.044 |
| faithful | 0.990 | 1.000 | +0.010 |
| citation accuracy | 0.600 | 0.631 | +0.031 |
| declined an answerable question | 0.262 | 0.262 | 0.000 |

- **Derived questions gained most:** recall@5 went from 0.536 to 0.652, and correct from 0.406 to 0.493.
- **Neither gain is conclusive alone:** +11 / -3 at recall@5 (p = 0.06), and +9 / -3 correct answers (p = 0.15).
- **It is not better everywhere.** Hybrid gets the evidence to the reranker slightly less often, and has one fewer correct answer on the own set.
- **Known gap:** when a question names no year ("Who is Nike's CFO?"), an older filing can win.

Hybrid + rerank is the default, and its full run is `evals/baseline.json`. `RETRIEVAL_MODE=dense` gives the dense path.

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

Dense + rerank won this phase. Reproduce any row by setting the flags, for example `PARSER=naive CHUNKER=fixed CHUNK_CONTEXT=off RETRIEVAL_MODE=dense RERANK=off make eval-retrieval NAME=my_run` for the baseline of this phase, and build the table with `make ablation RUNS="run_a run_b"`.
