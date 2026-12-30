import pytest

from evals.metrics import (average, ceiling, chunk_stats, citation_accuracy, grouped, matches, percentile,
                           recall_within, retrieval_scores)


def chunk(cid, text="", pages=(None, None)):
    return {"chunk_id": cid, "doc_id": cid.split(":")[0], "text": text,
            "page_start": pages[0], "page_end": pages[1]}


def quote(doc, q):
    return {"doc_id": doc, "match": "quote", "quote": q}


def page(doc, n):
    return {"doc_id": doc, "match": "page", "page_index": n}


def test_quote_match_is_normalized_and_needs_the_right_filing():
    ev = quote("A_2026", "Apple's net sales $391,035")
    assert matches(chunk("A_2026:0001", "APPLE\u2019S  net\nsales $ 391,035"), ev)
    assert not matches(chunk("A_2025:0001", "Apple's net sales 391,035"), ev)


def test_table_quote_needs_every_piece_in_order():
    ev = quote("A", "Basic ... 9.01")
    assert matches(chunk("A:0001", "Earnings: Basic $ 9.01 Diluted 8.98"), ev)
    assert not matches(chunk("A:0001", "9.01 Basic"), ev)
    assert not matches(chunk("A:0001", "Basic 8.98"), ev)


def test_page_match_includes_both_ends():
    c = chunk("A:0001", pages=(4, 6))
    assert [matches(c, page("A", n)) for n in (3, 4, 5, 6, 7)] == [False, True, True, True, False]
    assert not matches(c, page("B", 5))
    assert not matches(chunk("A:0001"), page("A", 0))      # HTML chunks have no pages


def test_unknown_match_type_fails_loudly():
    with pytest.raises(ValueError):
        matches(chunk("A:0001"), {"doc_id": "A", "match": "vibes"})


def test_scores_for_a_hand_worked_ranking():
    # The first evidence item is found at rank 3, the second at rank 7.
    ranked = [chunk(f"X:{i:04d}", pages=(99, 99)) for i in range(10)]
    ranked[2], ranked[6] = chunk("A:0000", pages=(1, 1)), chunk("B:0000", pages=(2, 2))
    s = retrieval_scores(ranked, [page("A", 1), page("B", 2)])
    assert s["evidence_ranks"] == [3, 7]
    assert s["rr"] == pytest.approx(1 / 3)
    assert (s["recall@1"], s["recall@5"], s["recall@10"]) == (0, 1, 1)
    assert (s["all_found@1"], s["all_found@5"], s["all_found@10"]) == (0, 0, 1)


def test_scores_when_nothing_is_found():
    s = retrieval_scores([chunk("X:0001", pages=(1, 1))], [page("A", 1)])
    assert s["rr"] == 0 and s["recall@10"] == 0 and s["all_found@10"] == 0


def test_ceiling_looks_at_the_whole_index():
    index = {"A": [chunk("A:0001", pages=(3, 3))]}
    assert ceiling(index, [page("A", 3)]) == 1
    assert ceiling(index, [page("A", 4), page("B", 3)]) == 0


def test_citation_accuracy():
    shown = [chunk("A:0001", pages=(1, 1)), chunk("A:0002", pages=(2, 2))]
    ev = [page("A", 1)]
    assert citation_accuracy(["A:0001"], shown, ev) == 1
    assert citation_accuracy(["A:0001", "A:0002"], shown, ev) == 0.5
    assert citation_accuracy(["A:9999"], shown, ev) == 0      # an invented ID
    assert citation_accuracy([], shown, ev) is None


def test_averages_ignore_missing_values():
    assert average([1.0, None, 0.0]) == 0.5
    assert average([None]) is None
    assert percentile([3, 1, 2], 0.5) == 2 and percentile([], 0.5) is None


def test_groups_keep_unanswerable_questions_out_of_retrieval():
    found = {**retrieval_scores([chunk("A:0001", pages=(1, 1))], [page("A", 1)]), "ceiling": 1.0}
    items = [
        {"source": "own", "split": "core", "answer_type": "table", "retrieval": found},
        {"source": "own", "split": "core", "answer_type": "unanswerable", "retrieval": None},
        {"source": "financebench", "split": "derived", "answer_type": "derived", "retrieval": found},
    ]
    g = grouped(items)
    assert g["combined"]["n"] == 3 and g["combined"]["n_retrieval"] == 2
    assert g["own core"]["recall@1"] == 1
    assert g["own core / unanswerable"]["recall@1"] is None
    assert g["combined"]["correct"] is None                  # no generation was run


def test_an_exact_run_name_beats_a_partial_match(tmp_path, monkeypatch):
    from evals import compare
    monkeypatch.setattr(compare.settings, "results_dir", tmp_path)
    for name in ("20260101T000000Z_dense", "20260102T000000Z_dense_rerank"):
        (tmp_path / f"{name}.json").write_text(f'{{"run_name": "{name}"}}')
    assert compare.load("dense")["run_name"].endswith("Z_dense")
    assert compare.load("rerank")["run_name"].endswith("dense_rerank")


def test_table_pipes_do_not_break_a_quote():
    row = chunk("A:0001", "| Total | revenue | $331,839 |\n| Basic | $9.01 |")
    assert matches(row, quote("A", "Total revenue 331,839 Basic 9.01"))
    assert not matches(row, quote("A", "Total revenue 9.01"))


def test_the_matcher_never_reads_the_context_line():
    c = {**chunk("A:0001", "Net sales 5"), "context": "Apple | fiscal 2026"}
    assert not matches(c, quote("A", "fiscal 2026"))


def test_recall_within_a_token_budget():
    ranked = [{**chunk(f"A:{n}", pages=(n, n)), "n_tokens": 100} for n in range(4)]
    assert recall_within(ranked, [page("A", 2)], 300) == 1        # third chunk ends exactly at 300
    assert recall_within(ranked, [page("A", 2)], 299) == 0
    assert recall_within(ranked, [page("A", 9)], 9999) == 0


def test_chunk_stats():
    chunks = [{**chunk("A:0", pages=(1, 2)), "n_tokens": 10}, {**chunk("B:0"), "n_tokens": 20, "is_table": True}]
    assert chunk_stats(chunks) == {"chunks": 2, "mean_tokens": 15, "mean_pages": 2, "tables": 1}


def test_gained_and_lost_by_group():
    from evals.ablation import gained_and_lost
    def run(**recall):
        return {"items": [{"id": k, "source": "own", "split": "core", "retrieval": {"recall@5": v},
                           "answer_type": "table" if k < "c" else "lookup"} for k, v in recall.items()]}
    before, after = run(a=0.0, b=1.0, c=0.0), run(a=1.0, b=0.0, c=1.0)
    assert gained_and_lost(before, after, "combined") == (["a", "c"], ["b"])
    assert gained_and_lost(before, after, "own core / table") == (["a"], ["b"])
    assert gained_and_lost(before, after, "financebench core") == ([], [])
