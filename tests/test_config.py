import pytest

from grounded.config import Settings
from grounded.generate.prompt import format_passages


NAIVE = {"parser": "naive", "chunker": "fixed", "chunk_context": False}


def test_the_default_is_structured_chunks_with_context():
    s = Settings(_env_file=None)
    assert (s.parser, s.chunker, s.chunk_context) == ("structured", "structure", True)


def test_the_default_retrieval_is_hybrid_with_reranking():
    s = Settings(_env_file=None)
    assert (s.retrieval_mode, s.rerank) == ("hybrid", True)


def test_the_naive_names_never_change():
    s = Settings(_env_file=None, **NAIVE)
    assert s.index_name == "naive_512_64_text-embedding-3-small_bm25v1_acl1"
    assert s.chunks_path.name == "chunks_naive_512_64.jsonl"


def test_every_configuration_has_its_own_index():
    made = [Settings(_env_file=None, **{**NAIVE, **flags}).index_name for flags in (
        {}, {"parser": "structured"}, {"parser": "structured", "chunker": "structure"},
        {"parser": "structured", "chunker": "structure", "chunk_context": True})]
    assert len(set(made)) == 4


def test_structure_flags_need_the_structured_parser():
    for flags in ({"chunker": "structure"}, {"chunk_context": True}, {"parser": "structured", "chunk_context": True}):
        with pytest.raises(ValueError):
            Settings(_env_file=None, **{**NAIVE, **flags})


def test_the_context_line_is_shown_only_when_present():
    assert format_passages([{"chunk_id": "A:1", "text": "t"}]) == "[A:1]\nt"
    assert format_passages([{"chunk_id": "A:1", "text": "t", "context": "3M | 2018"}]) == "[A:1]\n3M | 2018\nt"
