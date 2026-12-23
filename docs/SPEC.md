# Grounded: Build Spec

A production style RAG system over SEC 10-K filings, built to show one thing clearly: how to take a naive RAG pipeline to a reliable one, with every step measured.

## 1. Problem statement

Teams can build a RAG demo in days. Making it reliable is the hard part. Production failures usually start before the model is called: documents parsed badly (tables flattened into noise), retrieval that misses exact terms like figures and IDs, permissions enforced only in the UI, and no evaluation, so nobody knows whether a change helped.

Grounded tackles each of those failures as a separate, measured phase.

## 2. Product

### What it is
A question answering assistant over company annual reports (10-K filings). For every question it returns either:
- a short answer, plus the exact passages it relied on (company, fiscal year, section, passage text), or
- a clear statement that the answer is not in the documents the user can access.

Citations are the core of the product. In finance, an answer that cannot be verified is worthless.

### Who it is for
People who read filings closely for a living: equity and credit research analysts, corporate strategy and competitive intelligence teams, consultants and due diligence teams, auditors and finance students.

### Scenario used throughout this project
A research firm where different analyst teams cover different companies. Each team may only see filings and internal notes for the companies it covers. That is why access control is part of retrieval, not an afterthought.

### How it is used
1. An analyst sends a question through the API or CLI. The request carries who is asking.
2. The system retrieves only from documents that person is allowed to see.
3. It answers from those passages and returns the citations.
4. The analyst reads the answer and opens the cited passage when the stakes are high.

### Questions it answers

| Type | Example |
|---|---|
| Lookup | Who is Apple's independent auditor? What segments does Microsoft report? |
| Table | What was NVIDIA's R&D expense in fiscal 2025? |
| Numeric (exact) | How many employees did Costco report? Shares outstanding as of the filing date? |
| Comparison across years | How did Apple's gross margin change from fiscal 2023 to 2024? |
| Across companies | Which spent more on R&D in their latest fiscal year, Apple or Microsoft? |
| Qualitative | What supply chain risks does NVIDIA list in its risk factors? |
| Derived (Phase 8) | What was Apple's gross margin percentage in fiscal 2024? (needs a calculation from two table values) |
| Unanswerable | What is Apple's stock price today? What will next year's revenue be? |

### Out of scope
Investment advice, forecasts, real time market data, and arithmetic done by the LLM itself. Calculations are handled by a deterministic tool in Phase 8, with inputs shown.

### Honest note on permissions
10-K filings are public, so permissions on them alone are simulated. In a real firm the documents that need protection are private, such as internal research notes. Phase 4 adds a small set of clearly labeled fictional internal notes per team so the access control tests protect content where a leak would actually matter.

## 3. Goals and non goals

**Goals**
- Answer questions over 10-K filings with citations at the passage level
- Measurable improvement over a naive baseline on a 10-K subset of FinanceBench, plus a small hand built set
- Access control enforced inside the retrieval query, with tests proving no leaks
- An LLM judge whose agreement with human labels is measured, not assumed
- A CI gate that blocks merges which lower retrieval quality
- Deterministic calculation for derived numeric questions
- Tracing for every request

**Non goals**
- A polished frontend (a minimal API and a CLI are enough)
- Fine tuning models
- Supporting every document type (10-K HTML plus the fictional notes only)

## 4. Corpus and data sources

### Filings
- 12 to 15 10-K filings: 4 or 5 companies across their 3 most recent fiscal years.
- Suggested companies: Apple, Microsoft, NVIDIA, Costco, Nike. They have different fiscal year ends (Apple late September, Microsoft June, NVIDIA late January, Costco around the start of September, Nike May), which makes cross company comparisons realistically tricky. Note this in the README and include a golden item that depends on it.

### Where the data comes from (all free, no API key)
1. **SEC EDGAR archives** (`https://www.sec.gov/Archives/edgar/data/<CIK>/<accession>/`): the actual 10-K HTML documents. This is the corpus.
2. **EDGAR submissions API** (`https://data.sec.gov/submissions/CIK##########.json`, CIK padded to 10 digits): lists each company's filings with form type, filing date and accession number. Use it to build `data/manifest.json` and find the primary 10-K document for each year.
3. **XBRL company facts API** (`https://data.sec.gov/api/xbrl/companyfacts/CIK##########.json`): the reported financial figures in structured JSON. Use this only to double check numeric golden answers while writing them. Never use it as a retrieval source or as evidence, or the eval stops testing what it should.
4. **EDGAR full text search** (https://efts.sec.gov/LATEST/search-index, or the search page on sec.gov): useful while writing golden items to find exact quotes fast.

### Download options
- **Option A (recommended): your own small `fetch.py`** using the submissions API plus `httpx`. It is about 80 lines, and writing it yourself teaches you the data model (CIK, accession number, primary document). Interviewers like hearing that you know where your data comes from.
- **Option B: the `sec-edgar-downloader` package** (`pip install sec-edgar-downloader`). Version 5 uses the official EDGAR API and has built in rate limiting. Faster to start, less to explain.

### Rules (EDGAR fair access policy)
- Every request must send a declared User-Agent with your name and email, for example `User-Agent: Tanishq Patil your.email@example.com`. Requests without it get 403 errors.
- Stay under 10 requests per second. Exceeding it gets you temporarily blocked. Add a small sleep or a rate limiter, and cache downloads so you never fetch the same file twice.

### FinanceBench 10-K filings (the benchmark corpus)
- The curated benchmark (section 5) uses 64 10-K filings from 31 companies, fiscal years 2015 to 2023, supplied as PDFs in the FinanceBench GitHub repo.
- `evals/golden/curate_financebench.py --download-pdfs` downloads exactly the PDFs the curated questions need into `data/raw/financebench/` and writes `data/manifest_financebench.json` with a sha256 for each file.
- These are PDFs, while the recent filings from `fetch.py` are HTML, so the ingestion pipeline handles both formats. Every chunk from a PDF records its page range (counted from 0, to match FinanceBench).

### Fictional internal notes (added in Phase 4)
- 3 to 5 short markdown notes per team in `data/internal/<team>/`, each starting with the line `FICTIONAL NOTE FOR TESTING. NOT REAL RESEARCH.`
- Content: made up analyst opinions and meeting notes about the companies that team covers. A unique marker phrase in each note (for example `MARKER-TEAMA-07`) makes leak detection exact.
- These files are committed to the repo (they are synthetic), unlike the filings.

Raw filings go in `data/raw/` and are gitignored. The fetch script plus the manifest (company, CIK, fiscal year, accession number, URL, sha256 of the downloaded file) make the corpus reproducible.

## 5. Evaluation sets

Grounded is evaluated on two sets, always reported separately.

### 5a. FinanceBench 10-K (the headline benchmark)

FinanceBench (Islam et al. 2023, https://github.com/patronus-ai/financebench) is a public benchmark of questions about company filings, each with an answer and the evidence page. Its open sample has 150 questions; this project keeps only the 112 about 10-K filings, dropping 10-Q, 8-K and earnings report questions. Check the repo's license and credit it in the README.

`evals/golden/curate_financebench.py` does the curation:
1. Keeps the 10-K questions only
2. Maps FinanceBench's reasoning labels onto Grounded's answer types: pure information extraction becomes `table` or `lookup`, anything with numerical reasoning becomes `derived`, and unlabeled questions are flagged for review
3. Applies the review decisions in `evals/golden/financebench_overrides.csv` (one row per changed item, with a reason)
4. Writes `evals/golden/financebench_10k.jsonl` and a review sheet

Result after review: **112 questions over 64 filings and 31 companies**, split into:
- **core (43):** 24 table, 12 qualitative, 6 lookup, 1 comparison. Used from Phase 1 onward.
- **derived (69):** need a calculation (ratios, growth rates, margins, or yes/no judgments built on them). Reported from Phase 1 as a baseline, but this is the target set for the Phase 8 calculation tool.

Items keep their FinanceBench id (`fb_03029`), question and answer exactly as published, so results stay comparable with other FinanceBench numbers. Do not reword them.

**Evidence matching for FinanceBench items is by page.** Each evidence item has `doc_id` and `page_index` (counted from 0). A retrieved chunk is relevant if it comes from that document and its page range includes that page. Exact quote matching is not used here because PDF text extraction breaks words apart ("Cash Flow s"), which would turn parsing noise into false retrieval failures.

### 5b. Own set (written by hand, about 25 questions)

Covers what FinanceBench does not: recent filings (fiscal 2024 to 2026 from `fetch.py`), `unanswerable` questions, cross company `multi_doc` questions, and, from Phase 4, questions answered only by the fictional internal notes. Written in the golden set spreadsheet, exported as CSV and converted to `evals/golden/golden.jsonl`.

Suggested mix for the own set: about 5 lookup or numeric, 5 table, 4 qualitative, 4 comparison or multi_doc, 5 unanswerable, plus internal notes questions in Phase 4.

**Evidence matching for own set items is by quote**, against the HTML filings:
- Text answers: a short exact span. A chunk is relevant if it contains the normalized quote.
- Table answers: the pieces that must appear together, separated by `...`, in table order, for example `Earnings per share ... Basic ... 9.01`. A chunk is relevant if it contains every piece, in that order.
- Normalization before comparing: lowercase, collapse whitespace, turn curly quotes and apostrophes into straight ones, remove ® and ™, and remove `$` signs and thousands separators inside numbers.

### Own set format

File: `evals/golden/golden.jsonl`, one JSON object per line.

```json
{
  "id": "q001",
  "question": "What was Apple's total net sales in fiscal 2024?",
  "answer": "$391,035 million",
  "answer_type": "table",
  "doc_ids": ["AAPL_2024"],
  "evidence": [{"doc_id": "AAPL_2024", "quote": "Total net sales 391,035"}],
  "tenants": [],
  "notes": "From the consolidated statements of operations; cross checked against XBRL company facts"
}
```

**Field rules**
- `answer_type` is one of: `lookup`, `table`, `numeric`, `comparison`, `multi_doc`, `qualitative`, `derived`, `unanswerable`
- `evidence.quote` is a short exact span from the source. A retrieved chunk counts as relevant if it contains the normalized quote (lowercased, whitespace collapsed). Keep quotes short so they survive chunking.
- For `qualitative` items, `answer` is a short list of key points the answer must cover, and `evidence` lists the passages those points come from.
- For `derived` items, add `"inputs"` (the values and their sources) and `"formula"`. Leave these out until Phase 8.
- `unanswerable` items have an empty evidence list. The correct behavior is to say the answer is not in the documents.
- Leave `tenants` empty until Phase 4.

Verify every quote against the source, and cross check every number against XBRL company facts while writing. A wrong golden item poisons every later number.

### 5c. The merged suite (what the eval runner reads)

`evals/suite/build_suite.py --version N` merges the two sets into `evals/suite/grounded_10k_vN.jsonl`, one shared schema for both:
- `source` is `own` or `financebench`; `source_id` keeps FinanceBench's original id
- `split` is `core` or `derived`
- each evidence item carries its own `match` (`quote` or `page`), so one matcher handles both sets
- `provenance` keeps FinanceBench's labels and our curation decision

It validates every item against both manifests, refuses to overwrite an existing version, and writes:
- `smoke_vN.json`: the fixed CI subset, 2 core items per source and answer type (seeded)
- `SUITE.md`: the datasheet, with counts, the sha256 of the suite file, the FinanceBench citation, the license note and every change made to FinanceBench

**Rules for the suite**
- Versions are frozen. Fixing or adding an item means building version N+1; old versions stay in the repo, and every eval run records which version it used.
- Results are always reported per source and split, plus combined. Only the FinanceBench rows are comparable with other published FinanceBench results.
- FinanceBench questions and answers are never reworded.
- Version 1: 135 items (23 own, 112 FinanceBench) over 69 filings.

## 6. Metrics

**Retrieval (deterministic, no LLM, free to run)**
- Recall@k for k in {1, 5, 10}: the fraction of questions where at least one evidence chunk appears in the top k
- MRR: mean reciprocal rank of the first relevant chunk
- Reported overall and broken down by `answer_type`

**Generation (needs an LLM)**
- Answer correctness: LLM judge against the golden answer (correct, partially correct, incorrect). For `qualitative` items, the judge checks coverage of each key point
- Faithfulness: is every claim in the answer supported by the retrieved context (judge)
- Citation accuracy: the fraction of cited passages that actually contain the supporting evidence (quote matching, no LLM)
- Abstention: on `unanswerable` items, did the system decline
- Derived accuracy (Phase 8): exact numeric match within a stated tolerance, plus whether the correct inputs were used

**Operational**
- p50 and p95 latency per stage (retrieve, rerank, generate, tools)
- Tokens and estimated cost per query

Every run writes a JSON file with: run name, git commit, config snapshot (models, k values, flags, judge version), per item results, and aggregate metrics.

## 7. Phases

Each phase ends with the end of phase checklist in CLAUDE.md and a comparison table in the README.

### Phase 0: Corpus and evaluation sets
- Run `fetch.py` for the recent filings (`data/manifest.json`)
- Run `curate_financebench.py --download-pdfs` for the benchmark filings and questions (`data/manifest_financebench.json`, `evals/golden/financebench_10k.jsonl`)
- Read the review CSV and the overrides file; change any decision you disagree with and rerun
- Write the own set of about 25 questions (section 5b) and check it with `build_golden.py`
- Build the merged suite, version 1 (section 5c)
- **Done when:** both manifests exist, the FinanceBench set shows 0 items needing review, and every own set item has a verified quote

### Phase 1: Naive baseline and eval harness
- `parse_naive.py`: HTML to plain text for the recent filings, and PDF to text page by page (for example with pypdf) for the FinanceBench filings. Each chunk records its document and, for PDFs, the page range it spans
- Fixed size chunking (for example 512 tokens with 64 overlap), dense only retrieval, one LLM call with top k chunks
- The eval runner reads `evals/suite/grounded_10k_v1.jsonl` and reports results per source and split (own core, FinanceBench core, FinanceBench derived) plus combined
- Answers must cite chunk IDs in a fixed format so citation accuracy can be computed
- `run_eval.py`, `metrics.py`, `compare.py`, results JSON, markdown summary
- Save the result as `evals/baseline.json`
- **Done when:** `make ingest && make eval` runs end to end and produces a baseline table broken down by answer type
- **Expect:** weak scores on `table` and `numeric` items. That is the point. Write down which ones fail and why before moving on.

### Phase 2: Hybrid retrieval and reranking
- Add BM25 sparse retrieval
- Fuse dense and sparse with reciprocal rank fusion (RRF, k = 60 to start)
- Add a cross encoder reranker over the top N fused candidates (for example N = 50, keep top 8)
- Feature flags: `RETRIEVAL_MODE = dense | sparse | hybrid`, `RERANK = on | off`
- **Ablation table:** dense, sparse, hybrid, hybrid plus rerank
- **Done when:** the ablation is in the README, with latency cost per configuration
- **Watch:** numeric and ID questions should gain the most from BM25. If they don't, find out why.

### Phase 3: Structure aware parsing
- `parse_structured.py` using Docling, keeping tables as tables (markdown or row serialized with headers repeated) and keeping section headings
- Chunk on section boundaries; attach metadata (company, fiscal year, section, is_table)
- Tables become their own chunks, with the table caption and section heading prepended
- Flag: `PARSER = naive | structured`
- **Done when:** a before and after table shows the change on `table` items in particular
- **Watch:** check that golden quotes still match after table serialization changes. If the matching rule breaks, fix the matcher, not the golden set.

### Phase 4: Access control, multiple tenants, internal notes
- Each document gets ACL metadata, for example `team_a` sees Apple and Microsoft, `team_b` sees NVIDIA, Costco and Nike, `admin` sees everything
- Add the fictional internal notes (section 4) and index them with their team ACL
- Each query carries a principal (user ID plus groups). The filter is applied **inside** the Qdrant query, before ranking, never after
- Fill in `tenants` on golden items, and add 5 to 10 items whose answers live only in internal notes
- `tests/test_acl_leak.py`:
  - For every principal and every golden question, assert that zero retrieved chunks fall outside that principal's ACL
  - Assert that no answer, log line or trace ever contains another team's marker phrase
  - Adversarial queries that name restricted companies or ask for "the other team's notes" directly
  - A missing or malformed principal fails closed (no results), not open
- **Done when:** leak tests pass, and eval scores per tenant are reported
- **Discuss in DECISIONS.md:** why filter before retrieval rather than after (post filtering leaks through logs and traces, and loses recall when top k fills up with forbidden chunks)

### Phase 5: Judge calibration
- Run the system on both evaluation sets and hand label about 50 answers yourself (correct, partial, incorrect, plus faithful yes or no). Include qualitative items, since those are the hardest to judge
- Store labels in `evals/judge/human_labels.jsonl`
- Compute agreement between the LLM judge and your labels (Cohen's kappa plus raw agreement), per label and per answer type
- Iterate on the judge prompt (`judge_prompt_v1.md`, `v2`, ...) and report kappa per version. Keep every version
- **Rule:** split labels into a tuning set and a held out set. Report kappa only on the held out set.
- **Done when:** the judge version and its held out agreement are in the README, and every eval run records which judge version produced its scores

### Phase 6: CI gate
- `.github/workflows/eval-gate.yml` runs on every pull request
- **Hard gate (deterministic, free):** retrieval metrics on FinanceBench core and the own set, plus the ACL leak tests. Fail if recall@5 or MRR drops more than 2 points below `baseline.json`, or if any leak test fails
- **Soft report (costs money):** generation metrics on a fixed smoke subset (about 20 items), posted as a PR comment, not blocking. Requires an API key stored as a repository secret
- Cache the embedding model and the built index between runs to keep CI fast. CI must not hit EDGAR: use a cached or committed copy of the processed corpus
- A deliberate process for updating `baseline.json` (only from main, only on purpose, never automatically)
- **Done when:** a PR that deliberately breaks retrieval (for example k = 1) is blocked, and you have a screenshot of it

### Phase 7: API, tracing, deployment, README
- FastAPI endpoint `POST /ask` taking question plus principal, returning answer, citations (doc, section, passage text) and a trace ID
- OpenTelemetry spans for each query time stage (retrieve, fuse, rerank, generate), viewable in Phoenix. Traces must respect ACLs too: no restricted passage text in spans for the wrong principal
- Optional deploy to GCP Cloud Run with Qdrant Cloud free tier
- Optional: plant 3 to 5 documents containing prompt injection text and add `tests/test_injection.py` checking the answer does not follow them. These become test targets for the next project, AgentGate
- **Done when:** someone can clone the repo, follow the README and reproduce your numbers

### Phase 8: Deterministic calculation tool
- Add a `calculate` tool the model can call through function calling. It accepts an arithmetic expression whose operands must each reference a cited passage (value, doc, chunk ID). Evaluate it with a safe expression evaluator, never `eval()`
- The answer returns the inputs, the formula and the result, so an analyst can check every step
- Validate before computing: every operand must appear in its cited chunk (exact match after normalizing commas and units); units must be consistent (millions vs thousands); reject the call otherwise
- The main test set is the 69 FinanceBench derived items, which already exist. Optionally add a few own set `derived` items on recent filings, with `inputs` and `formula` filled in
- **Metrics:** derived accuracy, correct input selection rate, and how often the model calculated without the tool when it should have used it
- **Done when:** derived accuracy is reported with and without the tool (the without version shows why the tool exists)
- **Discuss in DECISIONS.md:** the split of responsibilities (the LLM chooses inputs and formula, code does the math) and how each part is evaluated separately

### README structure
Problem, product and scenario, architecture diagram, results table showing progress across phases, ablations, judge calibration, ACL guarantees, calculation tool, how to reproduce, known limitations.

## 8. What goes on the resume (fill in after building, real numbers only)

Template, to be completed with your measured results:

> Built Grounded, a RAG system over SEC 10-K filings with retrieval time access control and an eval gated CI pipeline. On a 10-K subset of FinanceBench, raised recall@5 from X to Y over a naive baseline through hybrid BM25 and dense retrieval, cross encoder reranking and table aware parsing; calibrated an LLM judge to kappa Z against held out human labels; added a deterministic calculation tool that raised derived question accuracy from A to B.

Do not fill in any letter until the number exists.

## 9. Explain back checkpoints

After each phase, before starting the next, be able to answer without looking at code:

- **Phase 0:** What is a CIK and an accession number? Why not use XBRL data as the retrieval source?
- **Phase 1:** How is recall@k computed here, and what counts as a relevant chunk? Why measure retrieval separately from generation?
- **Phase 2:** How does RRF work, and why does it not need score normalization? Why does BM25 help numeric questions? What does the reranker cost in latency?
- **Phase 3:** Why do tables break naive parsing? How did you serialize tables, and what was the tradeoff?
- **Phase 4:** Why pre filter instead of post filter? How do you know there are no leaks, including in logs and traces? What happens when the principal is missing?
- **Phase 5:** What is Cohen's kappa, and why not just raw agreement? How did you avoid overfitting the judge prompt?
- **Phase 6:** Why is the hard gate retrieval only? What stops someone from quietly lowering the baseline?
- **Phase 7:** Walk through one traced request end to end. Where does the time go?
- **Phase 8:** Why not let the LLM do the arithmetic? What can still go wrong when a tool does the math, and how do your evals catch it?
