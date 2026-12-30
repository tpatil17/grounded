"""
ablation.py: markdown tables from several runs.

  python -m evals.ablation dense sparse hybrid

A run is anything compare.py accepts: a path, or part of a file name in
evals/results/. The first one is the reference for "gained" and "lost", the
questions whose recall@5 went from 0 to 1 or from 1 to 0.

Runs may use different chunks, because comparing parsers and chunkers is the
point of Phase 3. They must use the same questions.
"""

from __future__ import annotations

import sys

from evals.compare import load
from evals.metrics import percentile
from evals.report import fmt, table

METRICS = ["recall@1", "recall@5", "recall@10", "mrr", "recall@budget", "candidate_recall", "ceiling"]


def in_group(item: dict, group: str) -> bool:
    """Group names are the ones metrics.grouped() makes: "own core", "combined / table", ..."""
    where, _, answer_type = group.partition(" / ")
    return (where in ("combined", f"{item['source']} {item['split']}")
            and answer_type in ("", item["answer_type"]))


def gained_and_lost(reference: dict, run: dict, group: str) -> tuple[list[str], list[str]]:
    """The ids of the questions that changed."""
    before = {i["id"]: i["retrieval"]["recall@5"] for i in reference["items"] if i["retrieval"]}
    changes = {i["id"]: i["retrieval"]["recall@5"] - before[i["id"]] for i in run["items"]
               if i["retrieval"] and in_group(i, group)}
    return [i for i, c in changes.items() if c > 0], [i for i, c in changes.items() if c < 0]


def quality(runs: list[dict]) -> str:
    rows = []
    for group, scores in runs[0]["groups"].items():
        if not scores["n_retrieval"]:
            continue
        for run in runs:
            gained, lost = gained_and_lost(runs[0], run, group)
            rows.append([group, scores["n_retrieval"], run["run_name"],
                         *(fmt(run["groups"][group].get(m)) for m in METRICS),
                         f"+{len(gained)} / -{len(lost)}"])
    return table(["group", "n", "run", *METRICS, "gained / lost @5"], rows)


def sizes(runs: list[dict]) -> str:
    """Index size and latency. Runs from before Phase 3 did not save chunk statistics."""
    rows = []
    for run in runs:
        stats = run.get("chunk_stats", {})
        seconds = [i["retrieval_s"] for i in run["items"]]
        rows.append([run["run_name"], stats.get("chunks", "-"), stats.get("tables", "-"),
                     *(f"{stats[k]:.2f}" if stats.get(k) is not None else "-"
                       for k in ("mean_tokens", "mean_pages")),
                     *(f"{1000 * percentile(seconds, p):,.0f}" for p in (.5, .95))])
    return table(["run", "chunks", "table chunks", "tokens per chunk", "pages per PDF chunk",
                  "p50 (ms)", "p95 (ms)"], rows)


def changed_questions(runs: list[dict]) -> str:
    rows = []
    for run in runs[1:]:
        gained, lost = gained_and_lost(runs[0], run, "combined")
        rows.append([run["run_name"], ", ".join(gained) or "-", ", ".join(lost) or "-"])
    return table(["run", "gained @5", "lost @5"], rows)


def main() -> int:
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    runs = [load(ref) for ref in sys.argv[1:]]
    if len({(r["suite_sha256"], r["smoke"]) for r in runs}) > 1:
        raise SystemExit("These runs used different questions, so they cannot share a table.")
    print("\n\n".join([quality(runs), sizes(runs), changed_questions(runs)]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
