"""report.py: turn aggregate numbers into markdown tables. Used by run_eval and compare."""

from __future__ import annotations

RETRIEVAL = ["recall@1", "recall@5", "recall@10", "mrr", "recall@budget", "all_found@10", "candidate_recall", "ceiling"]
GENERATION = ["correct", "partial", "faithful", "citation_accuracy",
              "abstained_unanswerable", "abstained_answerable", "abstained_restricted"]


def fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def table(header: list[str], rows: list[list]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(str(cell) for cell in line) + " |" for line in lines)


def metrics_table(groups: dict[str, dict], metrics: list[str], count: str) -> str:
    rows = [[name, g[count], *(fmt(g.get(m)) for m in metrics)]
            for name, g in groups.items() if g[count]]
    return table(["group", "n", *metrics], rows)


def run_report(run: dict) -> str:
    parts = [f"## Eval run: {run['run_name']}", "### Retrieval",
             metrics_table(run["groups"], RETRIEVAL, "n_retrieval")]
    if run["mode"] == "full":
        parts += ["### Generation (judge not calibrated until Phase 5)",
                  metrics_table(run["groups"], GENERATION, "n")]
    parts += ["### Operations", table(["measure", "value"], [[k, v] for k, v in run["operations"].items()])]
    return "\n\n".join(parts)
