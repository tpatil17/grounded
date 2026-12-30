import json
from pathlib import Path

import pytest

from evals.golden.build_golden import filing_text, normalize
from grounded.ingest.chunk import chunk_document, page_of
from grounded.ingest.parse_naive import ParsedDoc, join_pages, parse_html, squeeze

TOKENIZER = "cl100k_base"


def words(prefix, n):
    return " ".join(f"{prefix}{i}" for i in range(n))


def test_html_parser_agrees_with_the_golden_set_checker(tmp_path):
    page = tmp_path / "f.htm"
    page.write_text("<html><ix:header>hidden 1</ix:header><style>x</style><p>Net\u00a0sales</p>"
                    "<table><tr><td>$</td><td>391,035</td></tr></table></html>")
    assert parse_html(page) == "Net sales $ 391,035"
    assert normalize(parse_html(page)) == filing_text(page)


def test_a_real_filing_agrees_with_the_golden_set_checker():
    path = Path("data/raw/AAPL/AAPL_2026.htm")
    if not path.exists():
        pytest.skip("corpus not downloaded")
    assert normalize(parse_html(path)) == filing_text(path)


def test_squeeze_keeps_line_breaks():
    assert squeeze("a  b \n\n  c") == "a b\nc"


def test_page_of_counts_from_zero():
    doc = join_pages("D", ["aaa", "bbb"])          # "aaa\nbbb"
    assert doc.page_starts == [0, 4]
    assert [page_of(i, doc.page_starts) for i in (0, 2, 4, 6)] == [0, 0, 1, 1]


def test_page_of_skips_blank_pages():
    doc = join_pages("D", ["aaa", "", "ccc"])
    assert page_of(doc.text.index("c"), doc.page_starts) == 2


def test_chunks_record_the_pages_they_really_touch():
    # One letter per page, so a chunk that starts mid-word still shows its page.
    pages = ["a " * 40, "b " * 40, "c " * 40]
    chunks = chunk_document(join_pages("D", pages), 50, 10, TOKENIZER)
    assert len(chunks) > 2
    for chunk in chunks:
        touched = [i for i, letter in enumerate("abc") if letter in chunk.text]
        assert (chunk.page_start, chunk.page_end) == (min(touched), max(touched))


def test_chunks_overlap_and_cover_the_whole_text():
    text = words("word", 300)
    chunks = chunk_document(ParsedDoc("D", text, None), 100, 20, TOKENIZER)
    assert all(c.n_tokens <= 100 for c in chunks)
    assert text.startswith(chunks[0].text) and text.endswith(chunks[-1].text)
    position = 0
    for before, after in zip(chunks, chunks[1:]):
        start = text.index(after.text)
        assert start < position + len(before.text)   # no gap between neighbours
        position = start
    assert chunks[0].chunk_id == "D:0000" and chunks[0].page_start is None


def test_offsets_survive_multi_byte_characters():
    text = "€ 5 “quoted” — naïve 😀 " * 60
    for chunk in chunk_document(ParsedDoc("D", text, None), 30, 5, TOKENIZER):
        assert chunk.text in text


def test_overlap_must_be_smaller_than_the_chunk():
    with pytest.raises(ValueError):
        chunk_document(ParsedDoc("D", "x", None), 10, 10, TOKENIZER)


@pytest.mark.parametrize("path", sorted(Path("data/processed").glob("chunks_*.jsonl")), ids=lambda p: p.stem)
def test_every_golden_item_is_reachable_in_the_index(path):
    """Parsing and chunking must not lose any evidence, whatever the configuration."""
    from evals.metrics import matches
    by_doc = {}
    for line in path.open():
        chunk = json.loads(line)
        by_doc.setdefault(chunk["doc_id"], []).append(chunk)
    lost = [(item["id"], n)
            for item in map(json.loads, Path("evals/suite/grounded_10k_v1.jsonl").open())
            for n, ev in enumerate(item["evidence"])
            if not any(matches(c, ev) for c in by_doc[ev["doc_id"]])]
    assert lost == []
