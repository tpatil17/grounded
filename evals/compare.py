"""
compare.py: before and after table for two eval runs.

  python -m evals.compare evals/baseline.json <run>
  python -m evals.compare --exact evals/baseline.json <run>     fail unless every question's
                                                                chunks, order and scores match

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


def questions(run: dict) -> tuple:
    """What a run was scored on. Two principals can answer different parts of one suite."""
    return run["suite_sha256"], run["smoke"], frozenset(i["id"] for i in run["items"] if i.get("restricted"))


def differences(a: dict, b: dict) -> list[str]:
    """Questions whose ranking, scores or metrics are not identical in both runs."""
    fields = ("retrieved", "shown_tokens", "retrieval")
    before, after = ({i["id"]: {f: i[f] for f in fields} for i in run["items"]} for run in (a, b))
    return sorted(q for q in before.keys() | after.keys() if before.get(q) != after.get(q))


def main() -> int:
    exact = "--exact" in sys.argv
    refs = [arg for arg in sys.argv[1:] if arg != "--exact"]
    if len(refs) != 2:
        raise SystemExit(__doc__)
    a, b = load(refs[0]), load(refs[1])
    for label, run in (("A", a), ("B", b)):
        who = run.get("principal", {}).get("user_id", "none")      # runs before Phase 4 had no principal
        print(f"{label}: {run['run_name']} ({run['timestamp']}, {run['mode']}, {run['suite']}, principal {who})")
    if questions(a) != questions(b):
        print("WARNING: these runs used different questions, so the changes are not comparable.")
    keys = [*a["config"], *(k for k in b["config"] if k not in a["config"])]     # newer runs have more settings
    changed = [k for k in keys if a["config"].get(k) != b["config"].get(k)]
    print(f"Config changes: {', '.join(changed) or 'none'}\n")
    if exact:
        different = differences(a, b)
        print(f"{len(different)} of {len(a['items'])} questions differ: {', '.join(different) or 'none'}")
        return 1 if different else 0
    print(compare(a, b))
    return 0


if __name__ == "__main__":
    sys.exit(main())
