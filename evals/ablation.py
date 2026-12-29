"""
ablation.py: one markdown table from several runs.

  python -m evals.ablation dense sparse hybrid

A run is anything compare.py accepts: a path, or part of a file name in
evals/results/. The first one is the reference for "gained" and "lost", the
number of questions whose recall@5 went from 0 to 1 or from 1 to 0.
"""

from __future__ import annotations

import sys

from evals.compare import load
from evals.metrics import percentile
from evals.report import fmt, table

METRICS = ["recall@1", "recall@5", "recall@10", "mrr", "candidate_recall"]
GROUPS = ["combined", "own core", "financebench core", "financebench derived"]


def gained_and_lost(reference: dict, run: dict, group: str) -> tuple[int, int]:
    before = {i["id"]: i["retrieval"]["recall@5"] for i in reference["items"] if i["retrieval"]}
    changes = [i["retrieval"]["recall@5"] - before[i["id"]] for i in run["items"]
               if i["retrieval"] and group in ("combined", f"{i['source']} {i['split']}")]
    return changes.count(1.0), changes.count(-1.0)


def ablation(runs: list[dict]) -> str:
    rows = []
    for group in GROUPS:
        for run in runs:
            scores = run["groups"][group]
            gained, lost = gained_and_lost(runs[0], run, group)
            rows.append([group, scores["n_retrieval"], run["run_name"],
                         *(fmt(scores.get(m)) for m in METRICS), f"+{gained} / -{lost}"])
    quality = table(["group", "n", "run", *METRICS, "gained / lost @5"], rows)
    seconds = [[r["run_name"], *(f"{1000 * percentile([i['retrieval_s'] for i in r['items']], p):,.0f}"
                                 for p in (.5, .95))] for r in runs]
    return f"{quality}\n\n{table(['run', 'p50 (ms)', 'p95 (ms)'], seconds)}"


def main() -> int:
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    runs = [load(ref) for ref in sys.argv[1:]]
    if len({(r["suite_sha256"], r["chunks_sha256"], r["smoke"]) for r in runs}) > 1:
        raise SystemExit("These runs used different questions or chunks, so they cannot share a table.")
    print(ablation(runs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
