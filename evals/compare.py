"""
compare.py: before and after table for two eval runs.

  python -m evals.compare evals/baseline.json <run>

A run is a path, a run name, or any part of a file name in evals/results/. An exact
run name is tried first, so "dense" never picks up "dense_rerank". Newest match wins.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from evals.report import GENERATION, RETRIEVAL, fmt, table
from grounded.config import settings


def load(ref: str) -> dict:
    path = Path(ref)
    if not path.is_file():
        found = (sorted(settings.results_dir.glob(f"*Z_{ref}.json"))
                 or sorted(settings.results_dir.glob(f"*{ref}*.json")))
        if not found:
            raise SystemExit(f"No run matches '{ref}'")
        path = found[-1]
    return json.loads(path.read_text())


def compare(a: dict, b: dict) -> str:
    """One row per group and metric that both runs measured."""
    rows = []
    for group in a["groups"]:
        if group not in b["groups"]:
            continue
        for metric in RETRIEVAL + GENERATION:
            before, after = a["groups"][group].get(metric), b["groups"][group].get(metric)
            if before is not None and after is not None:
                rows.append([group, metric, fmt(before), fmt(after), f"{after - before:+.3f}"])
    return table(["group", "metric", "A", "B", "change"], rows)


def main() -> int:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    a, b = load(sys.argv[1]), load(sys.argv[2])
    for label, run in (("A", a), ("B", b)):
        print(f"{label}: {run['run_name']} ({run['timestamp']}, {run['mode']}, {run['suite']})")
    if (a["suite_sha256"], a["smoke"]) != (b["suite_sha256"], b["smoke"]):
        print("WARNING: these runs used different questions, so the changes are not comparable.")
    keys = [*a["config"], *(k for k in b["config"] if k not in a["config"])]     # newer runs have more settings
    changed = [k for k in keys if a["config"].get(k) != b["config"].get(k)]
    print(f"Config changes: {', '.join(changed) or 'none'}\n")
    print(compare(a, b))
    return 0


if __name__ == "__main__":
    sys.exit(main())
