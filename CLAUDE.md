# CLAUDE.md

Guidance for Claude Code when working in this repository.

## What this project is

Grounded is a production style RAG system that answers questions over SEC 10-K filings with passage level citations, access control enforced at retrieval time, and an evaluation suite that gates every change.

The point of the project is not the chatbot. It is showing measurable, explainable improvement over a naive baseline, one component at a time. Every feature must come with numbers that prove it helped (or honest numbers showing it did not).

The full plan lives in `docs/SPEC.md`. Read it before starting any phase. Work on one phase at a time, in order.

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

## Stack

- Python 3.11+, managed with `uv`
- Qdrant (Docker) for dense and sparse vectors plus payload filtering
- Embeddings: `BAAI/bge-small-en-v1.5` via sentence-transformers (local, free), swappable in config
- Reranker: `BAAI/bge-reranker-base` cross-encoder (local), swappable in config
- Sparse retrieval: BM25 (via Qdrant sparse vectors or `rank_bm25`, decided in Phase 2)
- Parsing: naive HTML to text for the baseline; Docling for structure aware parsing in Phase 3
- LLM: thin provider agnostic client in `src/grounded/llm/client.py` (Anthropic and OpenAI behind one interface)
- API: FastAPI
- Tracing: OpenTelemetry, viewed locally in Arize Phoenix (Docker)
- Tests: pytest
- CI: GitHub Actions

## Commands

Keep the Makefile current with these targets:

- `make setup`: install dependencies, start Docker services
- `make fetch`: download the corpus into `data/raw/` (gitignored)
- `make ingest`: parse, chunk, embed and index the corpus
- `make eval`: run the full eval suite, write results to `evals/results/<timestamp>_<run_name>.json` and print a markdown summary table
- `make eval-smoke`: run the fast subset used in CI
- `make compare A=<run> B=<run>`: print a diff table between two eval runs
- `make test`: run pytest (unit, ACL leak and injection tests)
- `make serve`: start the API

## Repository layout

```
src/grounded/
  config.py
  ingest/        fetch, parse_naive, parse_structured, chunk, index
  retrieve/      dense, sparse, hybrid, rerank, acl
  generate/      prompt, answer, citations
  llm/           client
  api/           app
  observability/ tracing
evals/
  golden/                  own set, FinanceBench curation, checkers (owned by me, do not edit)
  suite/                   merged, versioned test suite plus SUITE.md (owned by me, do not edit)
  judge/                   versioned judge prompts and calibration labels
  metrics.py, run_eval.py, compare.py
  results/                 one JSON per run
  baseline.json            the scores CI compares against
tests/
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
