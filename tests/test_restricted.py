"""Questions a principal may not answer: declining is correct, and they never touch the other scores."""

import json

import pytest

from evals import run_eval
from evals.ablation import main as ablation_main
from evals.compare import questions
from evals.metrics import grouped
from evals.report import run_report
from grounded.config import settings
from grounded.generate.prompt import NOT_FOUND
from grounded.llm.client import LLMResult
from grounded.retrieve import acl
from grounded.retrieve.acl import principal_named

ACL = {"groups": ["public", "team_a", "team_b", "admin"],
       "principals": {"benchmark": ["public"], "analyst_a": ["team_a"], "analyst_b": ["team_b"], "admin": ["admin"]},
       "documents": {"FILING": ["public"], "NOTE_A": ["team_a"], "NOTE_B": ["team_b"]}}


@pytest.fixture(autouse=True)
def small_acl(monkeypatch):
    monkeypatch.setattr(acl, "load_acl", lambda: ACL)
    monkeypatch.setattr(run_eval, "load_acl", lambda: ACL)


def item(tenants, *docs, **more):
    return {"id": "q1", "question": "Q?", "answer": "5", "answer_type": "lookup", "tenants": tenants,
            "evidence": [{"doc_id": d, "match": "quote", "quote": "five"} for d in docs], **more}


def restricted(user, *args):
    one = item(*args)
    run_eval.mark_restricted([one], principal_named(user))
    return one["restricted"]


@pytest.mark.parametrize("args, who", [
    (([], "FILING"), set()),                                          # empty tenants: everyone can answer
    ((["team_a"], "NOTE_A"), {"benchmark", "analyst_b"}),
    ((["team_a"], "FILING", "NOTE_A"), {"benchmark", "analyst_b"}),   # one unreadable document is enough
    ((["admin"], "NOTE_A", "NOTE_B"), {"benchmark", "analyst_a", "analyst_b"}),
    (([],), set()),                                                   # unanswerable, for everyone
])
def test_who_is_restricted(args, who):
    assert {user for user in ACL["principals"] if restricted(user, *args)} == who


@pytest.mark.parametrize("user, args", [
    ("benchmark", ([], "NOTE_A")),                # would count as a recall miss
    ("benchmark", (["team_a"], "FILING")),        # would reward declining a question it can answer
    ("analyst_a", (["team_b"], "NOTE_A")),
    ("benchmark", (["team_aa"], "NOTE_A")),       # a typo
])
def test_tenants_must_agree_with_the_access_list(user, args):
    with pytest.raises(ValueError, match="q1"):
        restricted(user, *args)


@pytest.mark.parametrize("reply, correct", [(NOT_FOUND, 1.0), ("It is 5 [FILING:0001].", 0.0)])
def test_only_declining_is_correct_and_no_judge_is_paid(monkeypatch, reply, correct):
    monkeypatch.setattr(run_eval, "answer", lambda q, c: LLMResult(reply, "m", 1, 1, 0.0, True))
    monkeypatch.setattr(run_eval, "judge", lambda *_: pytest.fail("the judge was called"))
    graded = run_eval.grade(item(["team_a"], "NOTE_A", restricted=True), [])
    assert (graded["correct"], graded["partial"]) == (correct, 0.0)
    assert graded["faithful"] is None and graded["citation_accuracy"] is None and graded["judge_usage"] is None


def result(name, abstained, correct, is_restricted, recall=None, answer_type="lookup"):
    scores = None if recall is None else {
        "rr": recall, "ceiling": 1.0, **{f"{m}@{k}": recall for m in ("recall", "all_found") for k in (1, 5, 10)}}
    return {"id": name, "source": "own", "split": "core", "answer_type": answer_type, "restricted": is_restricted,
            "retrieval": scores, "generation": {"abstained": abstained, "correct": correct, "partial": 0.0,
                                                "faithful": None, "citation_accuracy": None}}


def test_restricted_questions_only_count_in_their_own_group():
    normal = [result("a", False, 1.0, False, recall=1.0), result("b", True, 0.0, False, recall=0.0),
              result("c", True, 1.0, False, answer_type="unanswerable")]
    denied = [result("d", True, 1.0, True), result("e", True, 1.0, True), result("f", False, 0.0, True)]
    with_denied, without = grouped(normal + denied), grouped(normal)
    own = with_denied.pop("restricted")
    assert with_denied == without                                # every other score is untouched
    assert (own["n"], own["n_retrieval"], own["recall@5"]) == (3, 0, None)
    assert own["correct"] == own["abstained_restricted"] == pytest.approx(2 / 3)
    assert own["abstained_answerable"] is None and own["abstained_unanswerable"] is None
    assert without["combined"]["abstained_restricted"] is None

    report = run_report({"run_name": "x", "mode": "full", "operations": {}, "groups": grouped(normal + denied)})
    retrieval, generation = report.split("### Generation")
    assert "| restricted |" not in retrieval and "| restricted | 3 | 0.667 |" in generation


def test_runs_scored_on_different_questions_are_not_mixed(monkeypatch):
    def run(is_restricted):
        return {"suite_sha256": "s", "smoke": False, "items": [{"id": "d", "restricted": is_restricted}]}
    old = {"suite_sha256": "s", "smoke": False, "items": [{"id": "d"}]}        # from before Phase 4
    assert questions(run(False)) == questions(old) != questions(run(True))
    monkeypatch.setattr("evals.ablation.load", lambda ref: run(ref == "x"))
    monkeypatch.setattr("sys.argv", ["ablation", "x", "y"])
    with pytest.raises(SystemExit, match="different questions"):
        ablation_main()


def test_the_baseline_scores_do_not_change():
    saved = json.loads(settings.baseline_path.read_text())
    again = grouped(saved["items"])
    assert {g: {m: again[g][m] for m in scores} for g, scores in saved["groups"].items()} == saved["groups"]
