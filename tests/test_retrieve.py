import math

import pytest

from evals.metrics import candidate_recall
from grounded.config import Settings, settings
from grounded.retrieve import bm25, dense, rerank, search, sparse
from grounded.retrieve.acl import acl_filter, principal_named
from grounded.retrieve.hybrid import rrf


def ranking(*ids):
    return [{"chunk_id": cid, "text": cid.lower(), "score": 0.0, "groups": ["public"]} for cid in ids]


def ids(chunks):
    return [c["chunk_id"] for c in chunks]


# --- BM25 -----------------------------------------------------------------------

@pytest.mark.parametrize("text, tokens", [
    ("331,839", ["331839"]),
    ("$331,839", ["331839"]),
    ("(331,839)", ["331839"]),
    ("331 ,839", ["331839"]),                    # PDF damage
    ("331, 839", ["331", "839"]),                # could be a list, so it is left alone
    ("1,234,567.8", ["1234567.8"]),
    ("$4.5 billion", ["4.5", "billion"]),
    ("12.5%", ["12.5"]),
    ("FY2022", ["fiscal", "2022"]),
    ("FY22", ["fiscal", "2022"]),
    ("10-K", ["10", "k"]),
    ("3M", ["3m"]),
    ("Nike\u2019s expenses?", ["nike", "expens"]),
    ("the expense of", ["expens"]),
])
def test_tokenize(text, tokens):
    assert bm25.tokenize(text) == tokens


def test_bm25_weights_by_hand():
    # 4 tokens against an average of 2: penalty = 1.2 * (0.25 + 0.75 * 4 / 2) = 2.1
    vector = bm25.chunk_vector(["cash", "cash", "flow", "2022"], average_length=2)
    assert vector[bm25.term_id("cash")] == pytest.approx(2 * 2.2 / (2 + 2.1))
    assert vector[bm25.term_id("flow")] == pytest.approx(1 * 2.2 / (1 + 2.1))


def test_question_vector_counts_each_word_once():
    assert bm25.question_vector("cash and cash") == {bm25.term_id("cash"): 1.0}


def test_qdrant_scores_equal_bm25_computed_by_hand():
    """In memory Qdrant, so the IDF modifier and the stored weights are tested together."""
    from qdrant_client import QdrantClient, models
    texts = ["cash flow cash", "net sales", "sales of cash equivalents in fiscal 2022"]
    docs = [bm25.tokenize(t) for t in texts]
    average = sum(map(len, docs)) / len(docs)
    client = QdrantClient(":memory:")
    client.create_collection("t", vectors_config={}, sparse_vectors_config={
        "bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)})
    client.upsert("t", [models.PointStruct(id=n, vector={"bm25": models.SparseVector(
        indices=list(v), values=list(v.values()))}) for n, v in
        enumerate(bm25.chunk_vector(d, average) for d in docs)])
    question = bm25.question_vector("cash sales")
    hits = client.query_points("t", using="bm25", query=models.SparseVector(
        indices=list(question), values=list(question.values()))).points

    def score(doc):
        total = 0.0
        for word in ("cash", "sale"):
            n, tf = sum(word in d for d in docs), doc.count(word)
            idf = math.log((len(docs) - n + 0.5) / (n + 0.5) + 1)
            total += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * len(doc) / average))
        return total
    assert {h.id: pytest.approx(h.score, rel=1e-4) for h in hits} == {n: score(d) for n, d in enumerate(docs)}


# --- Ties ---------------------------------------------------------------------------

def test_ties_at_the_cutoff_go_to_the_smaller_chunk_id(monkeypatch):
    """Qdrant's own order for equal scores depends on the whole collection."""
    from types import SimpleNamespace as Hit
    def fake(stored):
        query = lambda *_, limit, **__: Hit(points=stored[:limit])
        monkeypatch.setattr(dense, "_client", lambda: Hit(query_points=query))
        return ids(dense.top_chunks(2, acl_filter(["public"]), 1e-5))
    hit = lambda cid, score: Hit(payload={"chunk_id": cid}, score=score)
    tied = [hit(cid, 5.0 + n * 1e-7) for n, cid in enumerate("FBECDA")][::-1]
    assert fake([hit("Z", 9.0), *tied, hit("Y", 1.0)]) == ["Z", "A"]
    assert fake([hit("Z", 9.0), *tied[::-1]]) == ["Z", "A"]
    assert fake([hit("Z", 9.0)]) == ["Z"] and fake([]) == []


# --- RRF --------------------------------------------------------------------------

def test_rrf_rewards_agreement():
    merged = rrf([ranking("A", "B", "C"), ranking("D", "E", "C")], k=60)
    assert ids(merged)[0] == "C"                 # third in both beats first in one
    assert merged[0]["score"] == pytest.approx(2 / 63)


def test_rrf_breaks_ties_by_chunk_id():
    assert ids(rrf([ranking("B"), ranking("A")], k=60)) == ["A", "B"]


# --- Reranker ---------------------------------------------------------------------

class FakeModel:
    """Scores a pair by the length of its text and remembers what it was shown."""
    def predict(self, pairs, **_):
        self.pairs = pairs
        return [len(text) for _, text in pairs]


def test_rerank_orders_by_score_and_shows_the_id(monkeypatch):
    fake = FakeModel()
    monkeypatch.setattr(rerank, "_model", lambda: fake)
    chunks = [{"chunk_id": "D:0001", "text": "short"}, {"chunk_id": "D:0002", "text": "much longer"}]
    assert ids(rerank.rerank("q", chunks)) == ["D:0002", "D:0001"]
    assert fake.pairs[0] == ("q", "[D:0001]\nshort")
    monkeypatch.setattr(settings, "rerank_show_id", False)
    rerank.rerank("q", chunks)
    assert fake.pairs[0] == ("q", "short")


def test_rerank_with_no_candidates():
    assert rerank.rerank("q", []) == []


# --- Flags --------------------------------------------------------------------------

@pytest.fixture
def stubs(monkeypatch):
    """Fake searches that record how many chunks they were asked for."""
    asked = {}
    def fake(name, *found):
        def retrieve(question, k, allowed):
            asked[name] = k
            return ranking(*found)[:k]
        return retrieve
    monkeypatch.setattr(dense, "retrieve", fake("dense", "A", "B"))
    monkeypatch.setattr(sparse, "retrieve", fake("sparse", "C", "B"))
    monkeypatch.setattr(rerank, "rerank", lambda q, c: list(reversed(c)))
    return asked


@pytest.mark.parametrize("mode, reranked, expected, asked", [
    ("dense", False, ["A", "B"], {"dense": 2}),                  # exactly the baseline call
    ("sparse", False, ["C", "B"], {"sparse": 2}),
    ("hybrid", False, ["B", "A"], {"dense": 50, "sparse": 50}),
    ("dense", True, ["B", "A"], {"dense": 50}),
    ("hybrid", True, ["C", "A"], {"dense": 50, "sparse": 50}),
])
def test_flags_pick_the_stages(monkeypatch, stubs, mode, reranked, expected, asked):
    monkeypatch.setattr(settings, "retrieval_mode", mode)
    monkeypatch.setattr(settings, "rerank", reranked)
    found = search.search(principal_named("benchmark"), "q", 2)
    assert ids(found.chunks) == expected and stubs == asked
    assert (found.candidates is not None) == reranked
    assert ("rerank" in found.seconds) == reranked


def test_flags_read_from_the_environment(monkeypatch):
    monkeypatch.setenv("RERANK", "on")
    monkeypatch.setenv("RETRIEVAL_MODE", "hybrid")
    assert (Settings().rerank, Settings().retrieval_mode) == (True, "hybrid")
    monkeypatch.setenv("RETRIEVAL_MODE", "typo")
    with pytest.raises(ValueError):
        Settings()


def test_candidate_recall():
    evidence = [{"doc_id": "D", "match": "page", "page_index": 3}]
    chunk = {"doc_id": "D", "text": "", "page_start": 3, "page_end": 4}
    assert candidate_recall([chunk], evidence) == 1.0
    assert candidate_recall([], evidence) == 0.0
    assert candidate_recall(None, evidence) is None
