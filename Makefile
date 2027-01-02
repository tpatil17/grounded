.PHONY: setup fetch parse ingest eval eval-retrieval eval-smoke compare ablation test

# Paid steps print their cost and stop. Approve with YES=1, for example: make eval YES=1
APPROVE = $(if $(YES),--yes,)
NAME ?= run
# Evals need someone to ask as, a user from data/acl.json: make eval-retrieval NAME=x PRINCIPAL=benchmark
WHO = --principal $(or $(PRINCIPAL),$(error set PRINCIPAL, for example PRINCIPAL=benchmark))

setup:            ## install dependencies, start Qdrant
	uv sync
	docker compose up -d

fetch:            ## download both corpora into data/raw/ (cached)
	uv run python src/grounded/ingest/fetch.py
	uv run python evals/golden/curate_financebench.py --download-pdfs

parse:            ## run Docling on every PDF (about 3 hours, free, stops and resumes)
	caffeinate -i uv run python -m grounded.ingest.run_docling

ingest:           ## parse, chunk, embed and index
	uv run python -m grounded.ingest.index $(APPROVE)

eval:             ## full eval: retrieval, answers, judge
	uv run python -m evals.run_eval $(WHO) --run-name $(NAME) $(APPROVE)

eval-retrieval:   ## retrieval metrics only, no LLM calls
	uv run python -m evals.run_eval $(WHO) --run-name $(NAME) --retrieval-only

eval-smoke:       ## retrieval metrics on the fixed CI subset
	uv run python -m evals.run_eval $(WHO) --run-name smoke --smoke --retrieval-only

compare:          ## make compare A=evals/baseline.json B=<run>
	uv run python -m evals.compare $(A) $(B)

ablation:         ## make ablation RUNS="dense sparse hybrid", the first run is the reference
	uv run python -m evals.ablation $(RUNS)

test:
	uv run pytest -q
