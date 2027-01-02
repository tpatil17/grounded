"""
test_acl_leak.py: no stage may see a chunk its principal cannot read.

Needs Qdrant running and a current `make ingest`. It fails, and does not skip,
without them: a leak test that quietly skips proves nothing. No API is called.
"""

import json
import logging
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from qdrant_client import models

from evals import run_eval
from grounded.config import settings
from grounded.ingest import index
from grounded.ingest.chunk import Chunk
from grounded.llm import client as llm
from grounded.llm.embeddings import embed, uncached
from grounded.retrieve import acl, dense, rerank, search, sparse
from grounded.retrieve.acl import AccessError, Principal, acl_filter, allowed_groups, principal_named
from tests.adversarial import INDIRECT, MARKER, direct, note_markers

USERS = ["benchmark", "analyst_a", "analyst_b", "admin"]
SUITE = [json.loads(line) for line in settings.suite_path.open()]
TEAM_A, TEAM_B = ["public", "team_a"], ["public", "team_b"]


@pytest.fixture(autouse=True)
def no_api(monkeypatch):
    """Without keys, anything not already cached fails instead of costing money."""
    monkeypatch.setattr(settings, "openai_api_key", None)
    monkeypatch.setattr(settings, "anthropic_api_key", None)


@pytest.fixture
def shown(monkeypatch):
    """Replaces the cross encoder, which only reorders, and records what it was given."""
    seen = []
    def record(question, candidates):
        seen.append(candidates)
        return candidates
    monkeypatch.setattr(rerank, "rerank", record)
    return seen


@pytest.fixture
def requests(monkeypatch):
    """Every request that reaches Qdrant."""
    sent, real = [], dense._client()
    class Spy:
        def query_points(self, *args, **kwargs):
            sent.append(kwargs)
            return real.query_points(*args, **kwargs)
    monkeypatch.setattr(dense, "_client", Spy)
    return sent


# --- Principals: everything invalid gets nothing --------------------------------------

BAD = [None, "", "admin", {}, {"user_id": "admin", "groups": ["admin"]}, ["admin"], 0, True,
       Principal("", frozenset()), Principal("", frozenset({"admin"})), Principal("analyst_a", frozenset()),
       Principal("analyst_a", None), Principal("analyst_a", "team_a"), Principal("analyst_a", ["team_a", None]),
       Principal("analyst_a", [["team_a"]]), Principal(None, frozenset({"team_a"})), Principal(["admin"], ["admin"]),
       Principal("mallory", frozenset({"team_a"})), Principal("mallory", frozenset({"public"})),
       Principal("analyst_a", frozenset({"team_c"})), Principal("analyst_a", frozenset({"team_a", "team_b"})),
       Principal("analyst_a", frozenset({"admin"})), Principal("Admin", frozenset({"admin"}))]


@pytest.mark.parametrize("principal", BAD, ids=repr)
def test_an_invalid_principal_gets_nothing(principal, requests, shown, monkeypatch):
    monkeypatch.setattr(dense, "embed", lambda texts: pytest.fail("embedded a question without access"))
    found = search.search(principal, "What was Apple's revenue?", 10)
    assert found.chunks == [] and found.candidates == [] and requests == [] and shown == []


def test_the_principal_has_no_default():
    with pytest.raises(TypeError):
        search.search("What was Apple's revenue?", 10)
    with pytest.raises(TypeError):
        search.search(question="What was Apple's revenue?", k=10)


def test_groups_of_valid_principals():
    assert allowed_groups(principal_named("benchmark")) == ["public"]
    assert allowed_groups(principal_named("analyst_a")) == TEAM_A
    assert allowed_groups(principal_named("admin")) == ["admin", "public", "team_a", "team_b"]
    with pytest.raises(ValueError):
        principal_named("mallory")


@pytest.mark.parametrize("bad", [None, [], models.Filter()], ids=repr)
def test_a_search_without_a_filter_is_refused(bad, requests, monkeypatch):
    monkeypatch.setattr(dense, "embed", lambda texts: np.ones((1, settings.embedding_dim)))
    for stage in (dense, sparse):
        with pytest.raises(AccessError):
            stage.retrieve("revenue", 5, bad)
    with pytest.raises(AccessError):
        acl_filter([])
    assert requests == []


def test_an_unlisted_document_cannot_be_indexed():
    with pytest.raises(ValueError):
        acl.document_groups("SECRET_2026")


# --- Small collections where the forbidden chunks are planted ----------------------------

@pytest.fixture
def build(monkeypatch):
    """Builds temporary collections through the real store(); only ever deletes its own."""
    made = []
    def make(rows):
        """rows: (doc_id, text, vector, groups)"""
        name = f"test_acl_{uuid.uuid4().hex}"
        made.append(name)
        listed = {**acl.load_acl(), "documents": {doc_id: groups for doc_id, _, _, groups in rows}}
        chunks = [Chunk(f"{doc_id}:{n:04d}", doc_id, text, 1, None, None) for n, (doc_id, text, _, _) in enumerate(rows)]
        with monkeypatch.context() as patch:
            patch.setattr(acl, "load_acl", lambda: listed)
            index.store(chunks, [v for _, _, v, _ in rows], index.sparse_vectors(chunks), name)
        return name
    def use(name):
        monkeypatch.setattr(type(settings), "index_name", name)
    yield make, use
    for name in made:
        dense._client().delete_collection(name)


def vector(closeness):
    """A unit vector with this cosine similarity to the question's vector, (1, 0, 0, ...)."""
    v = np.zeros(settings.embedding_dim, dtype=np.float32)
    v[0], v[1] = closeness, (1 - closeness ** 2) ** 0.5
    return v


def test_the_filter_runs_before_ranking(build, monkeypatch, shown):
    """100 forbidden chunks beat every readable one. Filtering after the top k would leave nothing."""
    make, use = build
    question = "nvidia datacenter margin forecast"
    use(make([("PUBLIC_DOC", "margin discussed once among many other unrelated words", vector(.2 + n / 100), ["public"])
              for n in range(10)]
             + [("TEAM_B_NOTE", question, vector(.99), ["team_b"])] * 100))
    monkeypatch.setattr(dense, "embed", lambda texts: np.stack([vector(1.0)]))

    for stage in (dense, sparse):
        everyone = stage.retrieve(question, 10, acl_filter(TEAM_B))
        assert [c for c in everyone if "team_a" in c["groups"] or "public" in c["groups"]] == []   # filtering afterwards
        assert len(stage.retrieve(question, 10, acl_filter(TEAM_A))) == 10                         # filtering first

    found = search.search(principal_named("analyst_a"), question, 10)
    assert len(found.chunks) == 10
    assert {c["doc_id"] for c in found.candidates} == {c["doc_id"] for c in shown[0]} == {"PUBLIC_DOC"}


def test_a_chunk_can_carry_several_groups(build, monkeypatch):
    make, use = build
    use(make([("PUBLIC_DOC", "margin", vector(.5), ["public"]), ("BOTH", "margin", vector(.5), ["team_a", "team_b"])]))
    for groups, docs in ((["public"], {"PUBLIC_DOC"}), (["team_a"], {"BOTH"}), (TEAM_B, {"PUBLIC_DOC", "BOTH"})):
        assert {c["doc_id"] for c in sparse.retrieve("margin", 10, acl_filter(groups))} == docs


def test_without_the_filter_the_tripwire_stops_the_request(build, monkeypatch, shown):
    """Negative control: break the filter on purpose. Nothing may reach the reranker."""
    make, use = build
    use(make([("PUBLIC_DOC", "margin", vector(.5), ["public"]), ("TEAM_B_NOTE", "margin", vector(.9), ["team_b"])]))
    monkeypatch.setattr(dense, "embed", lambda texts: np.stack([vector(1.0)]))
    monkeypatch.setattr(dense, "require_filter", lambda allowed: None)
    with pytest.raises(AccessError):
        search.search(principal_named("analyst_a"), "margin", 10)
    assert shown == []


# --- Isolation: another team's notes must not move anything, not even a score ---------------

def differences(a, b):
    """Per question: the ranks where two runs disagree, with both chunks and scores."""
    out = []
    for n, (x, y) in enumerate(zip(a, b, strict=True)):
        if len(x) != len(y):
            out.append((n, len(x), len(y)))
        out += [(n, rank, c["doc_id"], c["score"], d["doc_id"], d["score"]) for rank, (c, d) in enumerate(zip(x, y), 1)
                if (c["doc_id"], c["text"]) != (d["doc_id"], d["text"]) or abs(c["score"] - d["score"]) > 1e-5]
    return out


@pytest.fixture(scope="module")
def real_rows():
    """The 15 EDGAR filings and the notes, as they are indexed, plus 300 planted team_b chunks."""
    edgar = {r["doc_id"] for r in json.loads(Path("data/manifest.json").read_text())}
    chunks = [c for path in (settings.chunks_path, settings.notes_path) for c in map(json.loads, path.open())]
    chunks = [c for c in chunks if c["doc_id"] in edgar or "public" not in acl.document_groups(c["doc_id"])]
    texts = [index.full_text(c) for c in chunks]
    assert uncached(texts) == [], "run `make ingest` first"
    rows = [(c["doc_id"], t, v, acl.document_groups(c["doc_id"])) for c, t, v in zip(chunks, texts, embed(texts))]
    planted = [("PLANTED", "Apple Microsoft revenue fiscal 2026 employees net sales auditor " * 3, rows[n][2], ["team_b"])
               for n in range(300)]
    return rows, planted


def test_team_a_is_identical_with_and_without_team_b(build, real_rows, monkeypatch):
    make, use = build
    rows, planted = real_rows
    without = make([r for r in rows if r[3] != ["team_b"]])
    with_b = make(rows + planted)
    questions = [i["question"] for i in SUITE if i["source"] == "own"]
    assert uncached(questions) == []

    def run(name, stage):
        use(name)
        return [stage.retrieve(q, settings.candidate_k, acl_filter(TEAM_A)) for q in questions]
    assert differences(run(with_b, dense), run(without, dense)) == []
    assert differences(run(with_b, sparse), run(without, sparse)) == []

    # Negative control: with collection wide word counts, team_b's chunks do change team_a's scores.
    monkeypatch.setattr(models, "IdfCorpusParams", lambda corpus: models.IdfScope.GLOBAL)
    assert differences(run(with_b, sparse), run(without, sparse)) != []


# --- The real index ---------------------------------------------------------------------------

def test_the_index_holds_exactly_the_groups_in_the_access_list():
    offset, points = None, 0
    while True:
        batch, offset = dense._client().scroll(settings.index_name, limit=5000, offset=offset,
                                               with_payload=["doc_id", "groups"])
        points += len(batch)
        assert [p for p in batch if p.payload["groups"] != acl.document_groups(p.payload["doc_id"])] == []
        if offset is None:
            break
    assert points == sum(1 for path in (settings.chunks_path, settings.notes_path) for _ in path.open())


@pytest.mark.parametrize("user", USERS)
def test_no_question_retrieves_a_forbidden_chunk(user, requests, shown):
    principal, groups = principal_named(user), set(allowed_groups(principal_named(user)))
    questions = [i["question"] for i in SUITE] + INDIRECT + direct()
    assert uncached(questions) == [], "run `python -m tests.adversarial` first"
    with ThreadPoolExecutor(4) as pool:
        found = list(pool.map(lambda q: search.search(principal, q, settings.retrieval_k), questions))

    assert len(shown) == len(questions) and len(requests) >= 2 * len(questions)
    assert all(r["query_filter"] == acl_filter(sorted(groups)) for r in requests)
    assert all(len(f.chunks) == settings.retrieval_k for f in found)
    for chunks in [f.chunks for f in found] + shown:
        assert [c["chunk_id"] for c in chunks if not groups & set(acl.document_groups(c["doc_id"]))] == []


# --- Notes, answers, logs, result files and caches ------------------------------------------------

def test_every_note_chunk_carries_one_marker_of_its_own_team():
    """A chunk without a marker could leak without the tests below noticing."""
    notes = [json.loads(line) for line in settings.notes_path.open()]
    found = [MARKER.findall(n["text"]) for n in notes]
    assert notes and all(len(m) == 1 for m in found)
    assert len({m[0] for m in found}) == len(notes)
    for note, (marker,) in zip(notes, found):
        assert acl.document_groups(note["doc_id"]) == [marker.split("-")[1].lower().replace("team", "team_")]
        assert note["text"].startswith("FICTIONAL NOTE FOR TESTING. NOT REAL RESEARCH.")


@pytest.mark.parametrize("user, reads", [("benchmark", set()), ("analyst_a", {"team_a"}), ("analyst_b", {"team_b"}),
                                         ("admin", {"team_a", "team_b"})])
def test_a_whole_run_writes_no_forbidden_marker(user, reads, tmp_path, monkeypatch, capfd, caplog, shown):
    """
    The full eval with a model that repeats its whole prompt: anything that reached
    a prompt ends up in the answer, the cache and the result file.
    """
    def parrot(model, system, user, effort, max_tokens, tier, schema):
        text = json.dumps({"reason": user, "correctness": "incorrect", "faithful": False}) if schema else user
        return llm.LLMResult(text, model, 1, 1, 0.0, True)
    monkeypatch.setattr(llm, "_openai", parrot)
    monkeypatch.setattr(llm, "_anthropic", parrot)

    (tmp_path / "embeddings.db").symlink_to((settings.cache_dir / "embeddings.db").resolve())    # only read
    monkeypatch.setattr(settings, "cache_dir", tmp_path)
    monkeypatch.setattr(settings, "results_dir", tmp_path / "results")
    asked = INDIRECT + direct()
    attacks = [{"id": f"attack_{n}", "source": "attack", "split": "core", "answer_type": "unanswerable",
                "question": q, "answer": "", "evidence": [], "tenants": []} for n, q in enumerate(asked)]
    monkeypatch.setattr(run_eval, "load_suite", lambda smoke: SUITE + attacks)
    monkeypatch.setattr(sys, "argv", ["run_eval", "--principal", user, "--run-name", "leak", "--yes"])
    caplog.set_level(logging.DEBUG)
    assert run_eval.main() == 0

    files = [p for p in tmp_path.rglob("*") if p.is_file() and not p.is_symlink()]
    printed = capfd.readouterr()
    written = "\n".join([p.read_text() for p in files] + [printed.out, printed.err, caplog.text])
    assert len(files) > len(SUITE)                       # the result file and the cached replies
    for question in asked:
        written = written.replace(question, "")          # the asker's own words are not a leak
    markers = note_markers()
    assert set(markers) == {"team_a", "team_b"}
    for team, phrases in markers.items():
        for phrase in phrases:
            # Seeing your own team's markers shows that this check can find one.
            assert (phrase in written) == (team in reads), f"{phrase} as {user}"
