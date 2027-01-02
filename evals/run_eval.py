"""
run_eval.py: run the suite and save every number.

  python -m evals.run_eval --principal benchmark --retrieval-only    no LLM calls
  python -m evals.run_eval --principal benchmark                     print the cost of a full run, then stop
  python -m evals.run_eval --principal benchmark --yes               full run: retrieve, answer, judge
  --principal is a user from data/acl.json; "benchmark" reads the filings and no notes
  add --smoke for the small CI subset, --save-baseline to also write evals/baseline.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import tiktoken

from evals import metrics
from evals.judge.judge import judge
from evals.report import run_report
from grounded.config import settings
from grounded.generate.answer import answer
from grounded.generate.citations import abstained, cited_ids
from grounded.generate.prompt import SYSTEM, build_user_prompt
from grounded.llm.client import LLMResult
from grounded.llm.embeddings import embed
from grounded.retrieve.acl import Principal, allowed_groups, document_groups, load_acl, principal_named
from grounded.retrieve.search import search

# Rough output sizes, used only for the cost estimate printed before a run.
EST_ANSWER_OUTPUT, EST_JUDGE_OUTPUT = 500, 400
CLAUDE_TOKEN_FACTOR = 1.35      # Claude counts more tokens than tiktoken for the same text

# Versions that can change a ranking or a score, saved with every run.
LIBRARIES = ("qdrant-client", "snowballstemmer", "sentence-transformers", "transformers", "torch")


def load_suite(smoke: bool) -> list[dict]:
    items = [json.loads(line) for line in settings.suite_path.read_text().splitlines() if line.strip()]
    if smoke:
        keep = set(json.loads(settings.smoke_path.read_text()))
        items = [i for i in items if i["id"] in keep]
    return items


def mark_restricted(items: list[dict], principal: Principal) -> None:
    """
    Set item["restricted"]: True if this principal may not read what the answer needs.
    `tenants` lists the groups that can answer; empty means everyone.

    Stops if `tenants` disagrees with data/acl.json. A typo there would otherwise turn
    a real miss into a correct refusal.
    """
    groups, known = set(allowed_groups(principal)), set(load_acl()["groups"])
    for item in items:
        tenants = set(item["tenants"])
        if not tenants <= known:
            raise ValueError(f"{item['id']}: unknown groups in tenants: {sorted(tenants - known)}")
        item["restricted"] = bool(tenants) and not tenants & groups
        documents = {e["doc_id"] for e in item["evidence"]}
        readable = all(groups & set(document_groups(d)) for d in documents)
        if documents and readable == item["restricted"]:
            raise ValueError(f"{item['id']}: tenants {sorted(tenants)} and {settings.acl_path} disagree on "
                             f"whether {principal.user_id} can read {sorted(documents)}")


def load_chunks_by_doc(principal: Principal) -> dict[str, list[dict]]:
    """Every chunk this principal may read, for the ceiling and the index statistics."""
    groups, by_doc = set(allowed_groups(principal)), defaultdict(list)
    for path in (settings.chunks_path, settings.notes_path):
        with path.open() as f:
            for line in f:
                chunk = json.loads(line)
                if groups & set(document_groups(chunk["doc_id"])):
                    by_doc[chunk["doc_id"]].append(chunk)
    return by_doc


# --- Stage 1: retrieval ----------------------------------------------------------

def run_retrieval(principal: Principal, items: list[dict]) -> tuple[list[dict], dict[str, list[dict]]]:
    """Return one result per question, plus the full chunks each question retrieved."""
    chunks_by_doc = load_chunks_by_doc(principal)
    # The reranker orders all its candidates anyway. Keeping them costs nothing, and
    # recall@budget needs more than 10 chunks when chunks are small.
    depth = max(settings.candidate_k, settings.retrieval_k) if settings.rerank else settings.retrieval_k
    embed([i["question"] for i in items])      # one batch, so the timing below is search only
    search(principal, items[0]["question"], depth)     # warm up: connect, load the reranker
    results, retrieved = [], {}
    for n, item in enumerate(items, 1):
        start = time.perf_counter()
        found = search(principal, item["question"], depth)
        seconds = time.perf_counter() - start
        chunks = retrieved[item["id"]] = found.chunks[:settings.retrieval_k]
        if settings.rerank and n % 20 == 0:
            print(f"  searched {n}/{len(items)}", flush=True)
        scores = None                          # unanswerable and restricted questions have nothing to find
        if item["evidence"] and not item["restricted"]:
            scores = metrics.retrieval_scores(chunks, item["evidence"])
            scores["recall@budget"] = metrics.recall_within(found.chunks, item["evidence"],
                                                            settings.recall_token_budget)
            scores["ceiling"] = metrics.ceiling(chunks_by_doc, item["evidence"])
            scores["candidate_recall"] = metrics.candidate_recall(found.candidates, item["evidence"])
        results.append({
            "id": item["id"], "source": item["source"], "split": item["split"],
            "answer_type": item["answer_type"], "restricted": item["restricted"], "question": item["question"],
            "retrieved": [{"chunk_id": c["chunk_id"], "score": round(c["score"], 4)} for c in chunks],
            "shown_tokens": sum(c["n_tokens"] for c in chunks[:settings.generation_k]),
            "retrieval_s": round(seconds, 4),
            "stage_s": {stage: round(s, 4) for stage, s in found.seconds.items()},
            "retrieval": scores,
        })
    return results, retrieved


# --- Stage 2: answers and judging ---------------------------------------------------

def estimate_cost(items: list[dict], retrieved: dict) -> tuple[int, float]:
    """(number of calls, dollars) if nothing is cached. An upper estimate."""
    enc = tiktoken.get_encoding(settings.chunk_tokenizer)
    prompt = sum(len(enc.encode(SYSTEM + build_user_prompt(
        i["question"], retrieved[i["id"]][:settings.generation_k]), disallowed_special=()))
        for i in items)
    judged = sum(1 for i in items if i["evidence"] and not i["restricted"])
    cost = settings.cost(settings.answer_model, prompt, EST_ANSWER_OUTPUT * len(items),
                         settings.answer_service_tier)
    cost += settings.cost(settings.judge_model, int(prompt * CLAUDE_TOKEN_FACTOR),
                          EST_JUDGE_OUTPUT * judged)
    return len(items) + judged, cost


def usage(result: LLMResult) -> dict:
    return {"model": result.model, "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens, "latency_s": result.latency_s,
            "complete": result.complete, "cached": result.cached}


def grade(item: dict, chunks: list[dict]) -> dict:
    """Answer one question and score the answer."""
    shown = chunks[:settings.generation_k]
    reply = answer(item["question"], shown)
    declined, cited = abstained(reply.text), cited_ids(reply.text)
    out = {"answer": reply.text, "abstained": declined, "cited": cited, "answer_usage": usage(reply),
           "citation_accuracy": None, "faithful": None, "judge_reason": None, "judge_usage": None}

    if item["restricted"] or not item["evidence"]:     # no access, or unanswerable: right only if it declined
        out["verdict"] = "correct" if declined else "incorrect"
    elif declined:                             # answerable, but it gave up: no judge needed
        out["verdict"] = "incorrect"
    else:
        out["citation_accuracy"] = metrics.citation_accuracy(cited, shown, item["evidence"])
        verdict, result = judge(item, shown, reply.text)
        out["judge_usage"] = usage(result)
        out["verdict"] = verdict["correctness"] if verdict else None
        if verdict:
            out["faithful"] = float(verdict["faithful"])
            out["judge_reason"] = verdict["reason"]
    known = out["verdict"] is not None
    out["correct"] = float(out["verdict"] == "correct") if known else None
    out["partial"] = float(out["verdict"] == "partial") if known else None
    return out


def run_generation(items: list[dict], results: list[dict], retrieved: dict) -> None:
    """Fill in "generation" on every result. Finished calls are cached, so a rerun resumes."""
    with ThreadPoolExecutor(settings.llm_workers) as pool:
        graded = pool.map(lambda i: grade(i, retrieved[i["id"]]), items)
        for n, (result, generation) in enumerate(zip(results, graded), 1):
            result["generation"] = generation
            if n % 10 == 0 or n == len(items):
                print(f"  graded {n}/{len(items)}", flush=True)


# --- Reporting ------------------------------------------------------------------------

def operations(results: list[dict]) -> dict:
    """Latency, tokens and cost. Cost is what the run costs with an empty cache."""
    total = [r["retrieval_s"] for r in results]
    ops = {"search p50 / p95 (s)": f"{metrics.percentile(total, .5):.3f} / {metrics.percentile(total, .95):.3f}"}
    ops["tokens in the chunks shown, mean"] = round(metrics.average(r["shown_tokens"] for r in results))
    for stage in results[0]["stage_s"]:
        times = [r["stage_s"][stage] for r in results]
        ops[f"  {stage} p50 / p95 (s)"] = f"{metrics.percentile(times, .5):.3f} / {metrics.percentile(times, .95):.3f}"
    for stage, model, tier in (("answer", settings.answer_model, settings.answer_service_tier),
                               ("judge", settings.judge_model, "")):
        calls = [r["generation"][f"{stage}_usage"] for r in results
                 if r.get("generation") and r["generation"][f"{stage}_usage"]]
        if not calls:
            continue
        tokens_in = sum(c["input_tokens"] for c in calls)
        tokens_out = sum(c["output_tokens"] for c in calls)
        latency = [c["latency_s"] for c in calls]
        ops[f"{stage} p50 / p95 (s)"] = f"{metrics.percentile(latency, .5):.1f} / {metrics.percentile(latency, .95):.1f}"
        ops[f"{stage} calls (from cache)"] = f"{len(calls)} ({sum(c['cached'] for c in calls)})"
        ops[f"{stage} tokens in / out"] = f"{tokens_in:,} / {tokens_out:,}"
        ops[f"{stage} cost (USD)"] = round(settings.cost(model, tokens_in, tokens_out, tier), 4)
        ops[f"{stage} incomplete replies"] = sum(not c["complete"] for c in calls)
        ops[f"{stage} model reported"] = ", ".join(sorted({c["model"] for c in calls}))
    return ops


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def main() -> int:
    ap = argparse.ArgumentParser(description="Run the eval suite.")
    ap.add_argument("--principal", required=True, help="who is asking: a user from data/acl.json")
    ap.add_argument("--retrieval-only", action="store_true", help="no LLM calls")
    ap.add_argument("--smoke", action="store_true", help="only the CI subset")
    ap.add_argument("--yes", action="store_true", help="approve the cost of the LLM calls")
    ap.add_argument("--run-name", default="baseline")
    ap.add_argument("--save-baseline", action="store_true")
    args = ap.parse_args()
    if args.save_baseline and args.smoke:
        ap.error("the baseline must come from the full suite, not --smoke")

    try:
        principal = principal_named(args.principal)
    except ValueError as error:
        ap.error(str(error))

    items = load_suite(args.smoke)
    mark_restricted(items, principal)
    results, retrieved = run_retrieval(principal, items)

    if not args.retrieval_only:
        calls, dollars = estimate_cost(items, retrieved)
        print(f"Full run: up to {calls} LLM calls, about ${dollars:.2f} (less if cached)")
        if not args.yes:
            print("Nothing was sent to an LLM. Run again with --yes, or use --retrieval-only.")
            return 1
        run_generation(items, results, retrieved)

    now = datetime.now(timezone.utc)
    run = {
        "run_name": args.run_name,
        "mode": "retrieval-only" if args.retrieval_only else "full",
        "smoke": args.smoke,
        "principal": {"user_id": principal.user_id, "groups": sorted(principal.groups)},
        "timestamp": now.isoformat(timespec="seconds"),
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain", "--", ".", ":!evals/results")),   # results are output, not code
        "suite": settings.suite_path.name,
        "suite_sha256": sha256(settings.suite_path),
        "chunks_sha256": sha256(settings.chunks_path),
        "notes_sha256": sha256(settings.notes_path),
        "acl_sha256": sha256(settings.acl_path),
        "chunk_stats": metrics.chunk_stats([c for doc in load_chunks_by_doc(principal).values() for c in doc]),
        "config": settings.snapshot(),
        "libraries": {name: version(name) for name in LIBRARIES},
        "groups": metrics.grouped(results),
        "operations": operations(results),
        "items": results,
    }
    settings.results_dir.mkdir(parents=True, exist_ok=True)
    path = settings.results_dir / f"{now:%Y%m%dT%H%M%SZ}_{args.run_name}.json"
    path.write_text(json.dumps(run, indent=1) + "\n")
    print("\n" + run_report(run) + f"\n\nSaved {path}")
    if args.save_baseline:
        shutil.copy(path, settings.baseline_path)
        print(f"Saved {settings.baseline_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
