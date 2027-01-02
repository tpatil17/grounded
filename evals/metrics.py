"""
metrics.py: what counts as a relevant chunk, and every number built on that.

Relevance is decided per evidence item, by its "match" field:
  quote  the chunk is from the right filing and contains the quote. Uses
         normalize() and find_quote() from build_golden.py, the code that
         checked the quotes when the golden set was written.
         Table pipes are ignored: they are our markup, not the filing's words.
  page   the chunk is from the right filing and its page range covers page_index.

Page matching is the easier test: touching the page counts, even if the answer
sits elsewhere on it. Do not compare own set and FinanceBench recall directly.
"""

from __future__ import annotations

import re
from statistics import mean

from evals.golden.build_golden import find_quote, normalize

K_VALUES = (1, 5, 10)
_PIPES = re.compile(r"\s*\|\s*")


# --- Relevance ---------------------------------------------------------------

def matches(chunk: dict, evidence: dict) -> bool:
    if chunk["doc_id"] != evidence["doc_id"]:
        return False
    if evidence["match"] == "quote":
        return find_quote(evidence["quote"], normalize(_PIPES.sub(" ", chunk["text"])))[0]
    if evidence["match"] == "page":
        return (chunk["page_start"] is not None
                and chunk["page_start"] <= evidence["page_index"] <= chunk["page_end"])
    raise ValueError(f"Unknown match type: {evidence['match']}")


# --- Retrieval, one question ---------------------------------------------------

def retrieval_scores(ranked: list[dict], evidence: list[dict]) -> dict:
    """
    recall@k      1 if any evidence item is matched in the top k (the spec's definition)
    all_found@k   1 if every evidence item is matched in the top k (stricter)
    rr            1 / rank of the first relevant chunk, or 0 if none was retrieved
    """
    # For each evidence item, the rank (from 1) of the first chunk that matches it.
    ranks = [next((r for r, chunk in enumerate(ranked, 1) if matches(chunk, ev)), None)
             for ev in evidence]
    found = [r for r in ranks if r is not None]
    scores = {"evidence_ranks": ranks, "rr": 1 / min(found) if found else 0.0}
    for k in K_VALUES:
        scores[f"recall@{k}"] = float(any(r <= k for r in found))
        scores[f"all_found@{k}"] = float(len(found) == len(ranks) and all(r <= k for r in found))
    return scores


def recall_within(ranked: list[dict], evidence: list[dict], budget: int) -> float:
    """
    1 if any evidence is matched by the top chunks that fit in `budget` tokens.
    recall@5 favours large chunks, which show more text; this gives every chunk
    size the same amount of text.
    """
    used = 0
    for chunk in ranked:
        used += chunk["n_tokens"]
        if used > budget:
            return 0.0
        if any(matches(chunk, ev) for ev in evidence):
            return 1.0
    return 0.0


def chunk_stats(chunks: list[dict]) -> dict:
    """Size of the index. More pages per chunk makes page matching easier."""
    pages = [c["page_end"] - c["page_start"] + 1 for c in chunks if c["page_start"] is not None]
    return {"chunks": len(chunks), "mean_tokens": mean(c["n_tokens"] for c in chunks),
            "mean_pages": average(pages), "tables": sum(bool(c.get("is_table")) for c in chunks)}


def ceiling(chunks_by_doc: dict[str, list[dict]], evidence: list[dict]) -> float:
    """1 if any indexed chunk matches any evidence: the best recall retrieval could reach."""
    return float(any(matches(chunk, ev)
                     for ev in evidence for chunk in chunks_by_doc.get(ev["doc_id"], [])))


def candidate_recall(candidates: list[dict] | None, evidence: list[dict]) -> float | None:
    """
    1 if a relevant chunk was among the reranker's candidates: the best recall it
    could reach. Separates "never found" from "found but ranked badly". None
    without a reranker.
    """
    if candidates is None:
        return None
    return float(any(matches(chunk, ev) for ev in evidence for chunk in candidates))


# --- Citations -----------------------------------------------------------------

def citation_accuracy(cited: list[str], shown: list[dict], evidence: list[dict]) -> float | None:
    """
    Fraction of cited chunks that contain golden evidence. None if nothing was cited.
    An ID that was never shown to the model counts as wrong. This is a strict
    score: a passage that supports the answer but is not in the golden set also
    counts as wrong.
    """
    if not cited:
        return None
    by_id = {chunk["chunk_id"]: chunk for chunk in shown}
    return mean(float(cid in by_id and any(matches(by_id[cid], ev) for ev in evidence))
                for cid in cited)


# --- Averages over many questions ------------------------------------------------

def average(values) -> float | None:
    """Mean of the values that exist, or None when there are none."""
    present = [v for v in values if v is not None]
    return mean(present) if present else None


def percentile(values: list[float], p: float) -> float | None:
    """Nearest rank percentile, p between 0 and 1."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(p * len(ordered)))]


def summarize(items: list[dict]) -> dict:
    """Aggregate one group of per question results. Missing metrics come out as None."""
    def declined(wanted) -> float | None:
        return average(float(i["generation"]["abstained"]) for i in items if i.get("generation") and wanted(i))

    retrieval = [i["retrieval"] for i in items if i.get("retrieval")]
    generation = [i["generation"] for i in items if i.get("generation")]
    names = [f"recall@{k}" for k in K_VALUES] + ["rr"] + [f"all_found@{k}" for k in K_VALUES] + ["ceiling"]
    out = {"n": len(items), "n_retrieval": len(retrieval)}
    for name in names:
        out["mrr" if name == "rr" else name] = average(r[name] for r in retrieval)
    out["recall@budget"] = average(r.get("recall@budget") for r in retrieval)
    out["candidate_recall"] = average(r.get("candidate_recall") for r in retrieval)
    out["correct"] = average(g["correct"] for g in generation)
    out["partial"] = average(g["partial"] for g in generation)
    out["faithful"] = average(g["faithful"] for g in generation)
    out["citation_accuracy"] = average(g["citation_accuracy"] for g in generation)
    # Declining is right on unanswerable and restricted questions, and a miss on all the others.
    out["abstained_unanswerable"] = declined(lambda i: not i.get("restricted") and i["answer_type"] == "unanswerable")
    out["abstained_answerable"] = declined(lambda i: not i.get("restricted") and i["answer_type"] != "unanswerable")
    out["abstained_restricted"] = declined(lambda i: i.get("restricted"))
    return out


def grouped(items: list[dict]) -> dict[str, dict]:
    """
    Summaries for all questions, each source and split, and each answer type within them.

    Restricted questions, which the principal may not answer, only count in their own
    group. "combined" leaves them out, so easy refusals cannot raise any other score.
    """
    restricted = [i for i in items if i.get("restricted")]      # runs before Phase 4 have no such field
    items = [i for i in items if not i.get("restricted")]
    groups: dict[str, list[dict]] = {"combined": items}
    if restricted:
        groups["restricted"] = restricted
    for i in items:
        groups.setdefault(f"{i['source']} {i['split']}", []).append(i)
    for i in items:
        groups.setdefault(f"combined / {i['answer_type']}", []).append(i)
        groups.setdefault(f"{i['source']} {i['split']} / {i['answer_type']}", []).append(i)
    return {name: summarize(groups[name]) for name in sorted(groups)}
