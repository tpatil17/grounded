# Decisions

Written by me, not by Claude Code. One entry per real choice. Keep each one short.

## How to write an entry

- **Decision** says what I chose, specifically enough that someone could check the code against it.
- **Evidence** points at something that can be checked: a results file, a number, a test, a script output. "It seemed better" is not evidence. If there is no evidence yet, write "none yet" and what would produce it.
- **Tradeoff** says what the choice costs: money, latency, complexity, or what it makes harder later.
- **Would revisit if** names a concrete trigger, not "if things change".
- When a later phase overturns a decision, do not delete the old entry. Add a new one that says which entry it replaces and why.

## Template

### D000: Title of the decision
- **Phase:**
- **Decision:** what I chose
- **Alternatives considered:** what else I could have done, and why not
- **Evidence:** the eval numbers or test results that backed it (link the results file)
- **Tradeoff:** what this costs (latency, complexity, money)
- **Would revisit if:**

---

## Entries

### D001: Corpus and evaluation suite
- **Phase:** 0
- **Decision:** Evaluate on a merged, versioned suite (`evals/suite/grounded_10k_v1.jsonl`, 135 questions): the 112 FinanceBench questions about 10-K filings, plus 23 questions I wrote on recent 10-Ks (Apple, Microsoft, NVIDIA, Costco, Nike, fiscal 2024 to 2026). 10-Ks only; 10-Q, 8-K and earnings report questions are out of scope.
- **Alternatives considered:**
  - Write all of it myself (about 80 questions across 8 types). Too slow, and a set I wrote alone has no outside credibility.
  - Use all 150 FinanceBench questions. Would bring in 10-Qs, 8-Ks and earnings reports, which this product does not cover.
  - Use only FinanceBench. It has no unanswerable, numeric or multi-company questions and nothing after 2023, which my own questions cover.
- **Evidence:**
  - `curate_financebench.py`: 150 questions down to 112 about 10-Ks, 64 filings, 31 companies; 22 type decisions made by hand, each with a reason in `financebench_overrides.csv`; 0 left needing review.
  - `build_golden.py`: all 23 of my questions pass (every quote found in its filing); every answer was checked against the filing, and the 5 unanswerable ones were confirmed absent.
  - `SUITE.md` records the counts, the suite's sha256, the FinanceBench citation and every change I made to their data.
- **Tradeoff:**
  - Two formats (HTML and PDF) and two kinds of evidence matching (quote and page), so own set and FinanceBench recall are not directly comparable. Results are always reported per source.
  - Several answer types have only 2 or 3 questions in my set, so their numbers are noisy. Read them as examples, not as rates.
  - FinanceBench filings are older (2015 to 2023), and their PDFs make up about 90% of the index.
- **Would revisit if:** a per-type result I want to claim rests on fewer than about 5 questions (then add questions as suite v2), or I need to evaluate 10-Qs.

### D002: Models for embeddings, answers and judging
- **Phase:** 1
- **Decision:** Use API models instead of local ones: OpenAI `text-embedding-3-small` for embeddings, OpenAI `gpt-6-luna` (reasoning effort low) for answers, and Anthropic `claude-haiku-5-5` (effort low) as the judge. All three are the low cost tier of their family. The judge comes from a different provider than the answer model.
- **Alternatives considered:** Local open source models through Ollama (for example Qwen 3.5) for embeddings and answers, and the local `bge-small-en-v1.5` embeddings the original spec named. I did not want to download and run models, and my laptop is the constraint for running them at a useful speed.
- **Evidence:**
  - Embedding the whole corpus once: 19,708 chunks, about 10.1M tokens, about $0.20. Cached, so re-ingesting the same chunks is free.
  - Baseline full eval (`evals/results/20261223T221044Z_baseline.json`): answers $0.04 (135 calls), judge $0.03 (56 calls), about $0.07 per full run.
  - The flex tier (half price) was often unavailable, so the default tier is used.
- **Tradeoff:**
  - Every new question and every full run costs money, and results depend on two outside providers.
  - Providers retire older models, which would break exact reproducibility. The response cache keeps old runs reproducible, but a retired model means a new baseline.
  - The filings are public, so sending them to an API is fine now. Phase 4's internal notes are fictional, so that stays fine too.
- **Would revisit if:** a provider retires one of these models, a full eval costs more than about $1, or the project needs to handle private documents.

### D003: Baseline retrieval settings
- **Phase:** 1
- **Decision:** A deliberately naive baseline: plain text parsing (tables flattened), fixed 512 token chunks with 64 token overlap, dense retrieval only with exact search, `retrieval_k` = 10 chunks ranked and scored, `generation_k` = 5 chunks shown to the answer model.
- **Alternatives considered:** Starting with structure aware parsing, hybrid search or a reranker. Rejected for now: the point of Phase 1 is a weak, honest starting line, so each later phase shows what it adds.
- **Evidence:** `evals/baseline.json`, combined: recall@5 0.38, recall@10 0.55, MRR 0.22, correct 0.36, faithful 0.96, abstained on 57% of answerable questions. By source: own core recall@5 0.67, FinanceBench core 0.44, FinanceBench derived 0.26.
- **Tradeoff:** Only 5 of the 10 retrieved chunks reach the model, so a relevant chunk at ranks 6 to 10 is counted by recall@10 but never seen. This is the gap Phase 2 targets.
- **Would revisit if:** Phase 2 shows the gap is better closed by raising `generation_k` than by reranking (weighed against the extra prompt tokens).

### D004: Reranker
- **Phase:** 2
- **Decision:** A local reranker gte-reranker-modernbert-base pinned revision, reads the top 50 and sees chunk IDs; on by default. The local model size is small enough to run locally avoiding extra costs.
- **Alternatives:** Voyage rerank-3 API, bge-reranker-v2-m3 (neither tested); no reranker
- **Evidence:** recall@5 0.377 → 0.585 (0.508 without IDs); correct 0.363 → 0.511
- **Tradeoffs:** About 3 s per question on an M1 Pro, and adds torch
- **Revisit if:** Latency matters (Phase 7), or CI on CPU is too slow (Phase 6)

### D005: Dense, not hybrid
- **Phase:** 2
- **Decision:** Dense candidates feed the reranker; BM25 and RRF stay behind flags
- **Alternatives:** Rerank + Hybrid
- **Evidence:** recall@5 0.585 vs 0.569, only 2 questions apart; without reranking, hybrid 0.346 vs dense 0.377
- **Tradeoffs:** Hybrid did better on the self written 18 questions (0.889 vs 0.778)
- **Revisit if:** Phase 3 adds company and year to chunks
- **Status:** Replaced by D010 in Phase 3

### D006: BM25 inside Qdrant
- **Phase:** 2
- **Decision:** Sparse vectors on the same points as dense, with our own tokenizer
- **Alternatives:** rank_bm25 in memory (not tested)
- **Evidence:** Qdrant's scores match BM25 computed in Python; 0 hash collisions
- **Tradeoffs:** A tokenizer change means a new index
- **Revisit if:** Phase 4 needs word statistics kept separate per team

### D007: Docling for PDFs, our own parser for HTML
- **Phase:** 3
- **Decision:** Docling 2.159.2 parses the PDFs (accurate table mode, OCR off, pinned model revisions). A small BeautifulSoup parser handles the EDGAR HTML. Both write tables as compact markdown
- **Alternatives:** Docling for everything (not tested); Docling's fast table mode, about half the time but it put some numbers in the wrong rows
- **Evidence:** 0.84% of the numbers pypdf sees are missing across 10,757 pages; 96.2% of 57,067 table rows have their numbers in the same order as pypdf. The HTML filings have no header or heading tags, so Docling would have to guess too
- **Tradeoffs:** 86 minutes to parse on an M1 Pro, a large dependency, and two parsers to maintain. A few table cells are still merged or blank
- **Revisit if:** New filings are scanned (OCR needed), or parsing has to run often

### D008: Section and table chunks with a context line
- **Phase:** 3
- **Decision:** Chunks follow sections, each table is its own chunk (long ones split by rows, header repeated), and every chunk starts with company, fiscal year and section
- **Alternatives:** Structured parser with the old 512 token chunks (A); the new chunks without the context line (B)
- **Evidence:** With dense + rerank, recall@5 0.585 → 0.654 (A 0.623, B 0.608), recall@10 0.715 → 0.823, table questions recall@5 0.690 → 0.897, correct 0.511 → 0.556
- **Tradeoffs:** 58% more chunks. Recall@1 on derived questions fell from 0.203 to 0.159. The gains at recall@5 (p = 0.21) and in correct answers (p = 0.36) could be chance; recall@10 is firmer (p = 0.02)
- **Revisit if:** Derived questions stay weak because the two statements they need are now in separate chunks

### D009: Recall at a fixed token budget
- **Phase:** 3
- **Decision:** Report recall within 2,560 tokens (5 chunks of 512) next to recall@5
- **Alternatives:** recall@5 alone
- **Evidence:** recall@5 favours big chunks, which show more text. B looks worse than A at recall@5 (0.608 vs 0.623) but better at equal tokens (0.662 vs 0.623)
- **Tradeoffs:** One more number to explain, and the answer model still reads 5 chunks, not 2,560 tokens (about 1,660 with the new chunks)
- **Revisit if:** `generation_k` changes. 8 chunks would roughly match the old reading budget (not tested)

### D010: Hybrid, not dense (replaces D005)
- **Phase:** 3
- **Decision:** BM25 and dense, combined with RRF, feed the reranker by default. Dense stays behind `RETRIEVAL_MODE=dense`
- **Alternatives:** Keep dense + rerank
- **Evidence:** On the new chunks, recall@5 0.654 → 0.715 (+11 / -3 questions, p = 0.06) and correct 0.556 → 0.600 (+9 / -3, p = 0.15). Derived questions gained most: correct 0.406 → 0.493. In Phase 2, before chunks named their company, hybrid was 2 questions behind
- **Tradeoffs:** Less evidence reaches the reranker (0.892 vs 0.938), one fewer correct answer on my own set, and it was chosen on the same questions it is reported on
- **Revisit if:** Phase 4 needs BM25 word statistics kept separate per team (see D006), or new questions do not show the gain