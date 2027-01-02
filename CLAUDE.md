# CLAUDE.md

Guidance for Claude Code when working in this repository.

## What this project is

Grounded is a production style RAG system that answers questions over SEC 10-K filings with passage level citations, access control enforced at retrieval time, and an evaluation suite that gates every change.

The point of the project is not the chatbot. It is showing measurable, explainable improvement over a naive baseline, one component at a time. Every feature must come with numbers that prove it helped (or honest numbers showing it did not).

The full plan lives in `docs/SPEC.md`. Read it before starting any phase. Work on one phase at a time, in order.

## Project status

Update this section at the end of every phase.

- **Phase 0 (done):** corpus and evaluation suite. 15 EDGAR 10-Ks (5 companies, fiscal 2024 to 2026, HTML) plus 64 FinanceBench 10-Ks (31 companies, 2015 to 2023, PDF). Suite `grounded_10k_v1.jsonl`: 135 items (23 own, 112 FinanceBench), see `evals/suite/SUITE.md`.
- **Phase 1 (done):** naive baseline and eval harness. 19,708 chunks (2,027 from HTML, 17,681 from PDFs). Dense only, combined: recall@5 0.38, recall@10 0.55, MRR 0.22, correct 0.36, faithful 0.96, declined 57% of answerable questions. Run: `evals/baseline.json` (made before the Phase 1 commit, so `git_dirty` is true; `dense_gate` reproduced its retrieval numbers exactly on a clean commit).
- **Phase 2 (done):** BM25, RRF fusion and cross encoder reranking, all behind flags. Default is now **dense + rerank**. Combined: recall@5 0.58, recall@10 0.72, MRR 0.42, correct 0.51, faithful 0.94, declined 36% of answerable questions. BM25 alone and hybrid without reranking were worse than dense; hybrid + rerank tied dense + rerank within 2 questions. Showing the reranker the chunk ID (company and year) was worth about 8 of the 21 recall@5 points. Cost: about 3 s of reranking per question on an M1 Pro. Reference run for Phase 3: `evals/results/20261230T005700Z_phase2_dense_rerank.json`. Full table in `README.md`.
- **Phase 3 (done):** structure aware parsing, then hybrid retrieval, all behind flags. Docling 2.159.2 for PDFs, own BeautifulSoup parser for HTML, section and table chunks, and a context line with company, fiscal year and section (31,288 chunks, mean 317 tokens). Default is now **structured chunks with context + hybrid + rerank**. Combined: recall@5 0.72, recall@10 0.81, MRR 0.46, correct 0.60, faithful 1.00, declined 26% of answerable questions. The parser alone was not a clear win; the context line did most of the work. Weak spots: derived questions (recall@5 0.65, correct 0.49), and questions that name no year, where an older filing can win. Baseline run: `evals/results/20261230T194802Z_p3_c_hybrid_full.json`. Full tables in `README.md`.
- **Phase 4 (next):** access control enforced at retrieval time. Decide whether BM25 word statistics must be kept separate per team (see D006).
## Working rules

1. **Evals first.** Before building a feature, make sure the eval harness can measure it. If a metric for the feature does not exist yet, add it first.
2. **No silent regressions.** After any change to ingestion, retrieval or generation, run `make eval` and compare against `evals/baseline.json`. Report the before and after table in your summary.
3. **Ablations, not vibes.** When adding a component (hybrid search, reranker, structured parsing), keep the old path behind a config flag so the eval can run both. Never delete the baseline path.
4. **Never edit the evaluation data** (`evals/golden/`, and `evals/suite/` including every `grounded_10k_v*.jsonl`) to make a test pass. If you think an item is wrong, stop and tell me which item and why. I own those files. Suite versions are frozen; a fix means a new version, built by me.
5. **Never edit DECISIONS.md.** I write it. You may suggest entries in your summary at the end of a phase.
6. **Plan before code.** At the start of each phase, propose a plan (files to create or change, approach, how it will be measured) and wait for approval.
7. **Small, explainable code.** Prefer plain Python and readable functions over clever abstractions or heavy frameworks. I need to be able to explain every module in an interview. Do not add LangChain or LlamaIndex.
8. **Config over constants.** Model names, k values, chunk sizes, fusion weights and feature flags go in `src/grounded/config.py` (pydantic settings, overridable by env vars), not hardcoded.
9. **Determinism where possible.** Fix random seeds, pin model names and versions, and log them in every eval run so results are reproducible.
10. **Secrets.** API keys come from environment variables only. Never write keys into code, config files, logs or eval results.
11. **EDGAR etiquette.** Every request to sec.gov or data.sec.gov sends the User-Agent from the `EDGAR_USER_AGENT` env var (name plus email), stays under 10 requests per second, and is cached on disk so no file is downloaded twice. Tests and CI never call EDGAR.
12. **No `eval()` or `exec()`** anywhere, including the Phase 8 calculator. Use a safe expression parser.
13. **Paid steps need my approval.** Ingestion and full eval runs print their cost and stop. Never add `--yes` or `YES=1` yourself: show me the estimate and wait. Use `make eval-retrieval` (free) for iteration and ablations; do one paid full run per phase, on the configuration we pick.
14. **Never delete the caches** (`data/cache/embeddings.db` and `data/cache/llm/`). They make reruns free and identical. If a cache entry looks wrong, tell me instead of clearing it.
15. **Baselines come from a clean commit.** Commit first, then run with `--save-baseline`, and check that the run records `git_dirty: false`.
16. **One variable at a time.** Each phase changes only what that phase is about. Hold the parser, chunking, embedding model, `generation_k`, prompt and judge constant unless the phase is about them. If you think something else should change, say so instead of changing it.
17. **Reproduce before comparing.** After adding a new path behind a flag, run the old configuration first and confirm it reproduces the previous retrieval numbers exactly. If it does not, stop and explain why.
18. **All retrieval goes through `retrieve/search.py`.** It reads `RETRIEVAL_MODE` and `RERANK` and runs the stages. Do not call `dense`, `sparse` or `rerank` directly from new code.
19. **The BM25 tokenizer is part of the index.** Changing `bm25.tokenize`, `bm25_k1` or `bm25_b` means a new `sparse_version` and a new `make ingest`, so old and new indexes never mix.
20. **Pin every downloaded model by revision** (like `rerank_revision`) and record it in config, so a run can be reproduced months later.

## Stack

What is actually in use. Change a line here only when a DECISIONS.md entry changes it.

- Python 3.11+, managed with `uv`. Main libraries: openai, anthropic, qdrant-client, pydantic-settings, tiktoken, beautifulsoup4, pypdf, sentence-transformers (pulls in torch), snowballstemmer
- Qdrant 1.21 in Docker (`docker-compose.yml`, localhost only). One collection per ingestion config (`settings.index_name`, which includes `sparse_version`), so ablations never overwrite each other. Each point holds a chunk, its dense vector and its BM25 sparse vector. Exact search everywhere, so results are repeatable.
- Parsing (naive, Phase 1): BeautifulSoup for EDGAR HTML (drops `script`, `style`, `ix:header`); pypdf for FinanceBench PDFs, page by page, recording where each page starts
- Chunking: fixed windows of 512 tokens with 64 overlap, tiktoken `cl100k_base`. Each chunk records `page_start` and `page_end` (counted from 0) for PDFs, `None` for HTML
- Embeddings: OpenAI `text-embedding-3-small` (1536 dimensions) through the API, cached in SQLite (D002)
- Retrieval (Phase 2), selected by flags in `retrieve/search.py`:
  - `RETRIEVAL_MODE=dense` (default): cosine search on the dense vectors
  - `RETRIEVAL_MODE=sparse`: BM25 stored as Qdrant sparse vectors. Our own tokenizer (`retrieve/bm25.py`): lowercase, possessives and thousands separators removed, FY22 and FY2022 rewritten to "fiscal 2022", English Snowball stemming except for tokens with digits, a short stopword list, terms hashed to 32 bit ids. Qdrant multiplies in IDF at query time. k1 = 1.2, b = 0.75
  - `RETRIEVAL_MODE=hybrid`: reciprocal rank fusion of the top `candidate_k` = 50 from dense and sparse, `rrf_k` = 60
  - `RERANK=on` (default): local cross encoder `Alibaba-NLP/gte-reranker-modernbert-base`, pinned revision, reads the top 50 candidates and keeps the top `retrieval_k` = 10. Runs on the Apple GPU (`rerank_device = "mps"`); set `RERANK_DEVICE=cpu` anywhere else, including CI. Sees each chunk with its ID (`rerank_show_id`), which names the company and year
- Answer model: OpenAI `gpt-6-luna`, reasoning effort low, default tier; reads the top `generation_k` = 5 chunks (D002)
- Judge: Anthropic `claude-haiku-5-5`, effort low, JSON schema output, prompt `evals/judge/judge_prompt_v1.md`. Uncalibrated until Phase 5 (D002)
- LLM client: `src/grounded/llm/client.py`, one `complete()` for both providers, every finished reply cached on disk by a hash of the full request
- Later phases: Docling for structure aware parsing (Phase 3), FastAPI (Phase 7), OpenTelemetry with Arize Phoenix (Phase 7)
- Tests: pytest (`test_ingest`, `test_metrics`, `test_generate`, `test_retrieve`). CI: GitHub Actions (Phase 6)
- Parsing (default): Docling 2.159.2 for PDFs (`make parse`, OCR off, output saved per filing), own BeautifulSoup parser for EDGAR HTML. Tables become compact markdown. The naive parser stays behind `PARSER=naive CHUNKER=fixed CHUNK_CONTEXT=off`
- Chunking (default): split on sections, up to 512 tokens; each table is its own chunk, split by rows with the header repeated; first line names company, fiscal year and section
- `RETRIEVAL_MODE=hybrid` is the default; `dense` and `sparse` stay behind the flag

## Commands

Keep the Makefile current. Paid steps print their cost and stop unless approved with `YES=1`.

- `make setup`: install dependencies, start Qdrant
- `make fetch`: download both corpora into `data/raw/` (cached, gitignored)
- `make ingest`: parse, chunk, embed and index (paid: embeddings; free when cached)
- `make eval-retrieval NAME=<run>`: retrieval metrics only, no LLM calls. Use this for every ablation
- `make eval NAME=<run>`: full run (retrieve, answer, judge); prints the cost, runs only with `YES=1`
- `make eval-smoke`: retrieval metrics on the CI subset
- `make compare A=evals/baseline.json B=<run>`: diff table between two runs
- `make ablation RUNS="run_a run_b ..."`: one table across several runs, the first is the reference (questions gained and lost, latency)
- Flags go in front of any command, for example `RETRIEVAL_MODE=hybrid RERANK=off make eval-retrieval NAME=p2_hybrid`. `RETRIEVAL_MODE=dense RERANK=off` is the Phase 1 baseline
- `make test`: pytest
- To replace the baseline (clean commit only): `uv run python -m evals.run_eval --run-name <name> --yes --save-baseline`
- `make parse`: run Docling on the PDFs (about 90 minutes, resumable). Needed before `make ingest`
- Phase 1 baseline: `PARSER=naive CHUNKER=fixed CHUNK_CONTEXT=off RETRIEVAL_MODE=dense RERANK=off`

Results go to `evals/results/<timestamp>_<run_name>.json` with the git commit, dirty flag, suite hash, chunks hash and full config.

## Repository layout

```
src/grounded/
  config.py                every setting (pydantic settings, env vars, .env)
  ingest/                  fetch, parse_naive, chunk, index   (later: parse_structured)
  retrieve/                search (entry point), dense, sparse, bm25, hybrid, rerank   (Phase 4: acl)
  generate/                prompt, answer, citations
  llm/                     client, embeddings
  api/, observability/     Phase 7
evals/
  golden/                  own set, FinanceBench curation, checkers (owned by me, do not edit)
  suite/                   merged, versioned test suite plus SUITE.md (owned by me, do not edit)
  judge/                   judge.py and versioned judge prompts (calibration labels in Phase 5)
  metrics.py               relevance (quote or page match) and every score built on it
  run_eval.py              runs the suite, saves one JSON per run
  report.py, compare.py    summary table, diff between two runs
  ablation.py              one table across several runs
  results/                 one JSON per run
  baseline.json            the scores later phases and CI compare against
tests/                     test_ingest, test_metrics, test_generate, test_retrieve
data/                      manifests and FinanceBench metadata committed; raw/, processed/, cache/ gitignored
docs/SPEC.md
DECISIONS.md               (owned by me, do not edit)
```

## End of phase checklist

At the end of every phase, give me:

1. What changed (files and one line each)
2. The eval comparison table against the previous phase
3. Anything that got worse, and your best explanation of why
4. Two or three suggested DECISIONS.md entries (the choice made, the alternative, the evidence)
5. Five questions an interviewer might ask me about this phase
6. A proposed update to the Project status section above (I apply it)
7. The cost of the phase: paid runs made and their total in USD
