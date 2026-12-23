import pytest

from grounded.config import Settings
from grounded.generate.citations import abstained, cited_ids
from grounded.generate.prompt import NOT_FOUND, build_user_prompt


def test_cited_ids_are_distinct_and_in_order():
    text = "Up [A_2026:0002]. Down [A_2026:0001]. Again [A_2026:0002]."
    assert cited_ids(text) == ["A_2026:0002", "A_2026:0001"]


def test_grouped_citations_and_other_brackets():
    assert cited_ids("x [A:0001, 3M_2018_10K:0123] [sic] A:0009") == ["A:0001", "3M_2018_10K:0123"]


def test_abstained():
    assert abstained(NOT_FOUND) and abstained("Not found in the documents.")
    assert not abstained("Net sales were $5 [A:0001]")


def test_prompt_labels_each_passage_with_its_id():
    prompt = build_user_prompt("Q?", [{"chunk_id": "A:0001", "text": "hello"}])
    assert "[A:0001]\nhello" in prompt and prompt.endswith("Question: Q?")


def test_snapshot_never_contains_keys():
    s = Settings(_env_file=None, openai_api_key="fake-openai", anthropic_api_key="fake-anthropic")
    assert "fake-" not in str(s.snapshot()) and "fake-" not in repr(s)
    assert not any("api_key" in name for name in s.snapshot())


def test_cost_uses_the_tier_price():
    s = Settings(_env_file=None)
    assert s.cost("gpt-6-luna", 1_000_000, tier="flex") == pytest.approx(0.05)
    assert s.cost("gpt-6-luna", 1_000_000, 1_000_000) == pytest.approx(0.60)
    with pytest.raises(KeyError):
        s.cost("unknown", 1)
