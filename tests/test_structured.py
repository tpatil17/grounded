import json
import re
from collections import Counter
from pathlib import Path

import pytest

from evals.golden.build_golden import filing_text
from grounded.config import settings
from grounded.ingest.chunk import chunk_document
from grounded.ingest.chunk_structured import chunk_filing, count, split_rows
from grounded.ingest.parse_structured import (Block, Filing, add_sections, as_plain_doc, count_header_rows,
                                              docling_blocks, html_blocks, merge_header, parse, return_dollars,
                                              table_block, tidy)

RECORD = {"company": "3M", "fiscal_year": 2018}
FIXTURE = Path("tests/fixtures/docling_3M_2018_p59_61.json")


def tables(html):
    return [b for b in html_blocks(html.encode()) if b.kind == "table"]


# --- Pages: Docling counts from 1, FinanceBench and our chunks from 0 -----------------

@pytest.fixture
def three_m():
    """Three real pages around the cash flow statement. FinanceBench fb_03029 says page_index 59."""
    blocks, _ = docling_blocks(json.loads(FIXTURE.read_text())["document"])
    add_sections(blocks)
    return Filing("3M_2018_10K", blocks, 160)


def is_capex(text):
    return re.search(r"Purchases of property, plant and equipment.*\(1,577\)", text)


def test_the_3m_cash_flow_statement_is_on_page_index_59(three_m):
    assert [b.page for b in three_m.blocks if is_capex(b.text)] == [59]


def test_both_chunkers_put_it_on_page_59(three_m, monkeypatch):
    fixed = chunk_document(as_plain_doc(three_m), 512, 64, "cl100k_base")
    found = [c for c in fixed if is_capex(c.text)]
    assert found and all(c.page_start <= 59 <= c.page_end for c in found)
    found = [c for c in chunk_filing(three_m, RECORD) if is_capex(c.text)]
    assert [(c.page_start, c.page_end, c.is_table) for c in found] == [(59, 59, True)]


def test_a_paragraph_over_a_page_break_is_split_where_the_page_ends():
    from types import SimpleNamespace as S
    from grounded.ingest.parse_structured import text_by_page
    item = S(text="on page one. on page two.", prov=[S(page_no=1, charspan=(0, 12)), S(page_no=2, charspan=(13, 25))])
    assert text_by_page(item) == [(0, "on page one."), (1, "on page two.")]


def test_a_table_never_claims_the_page_of_its_heading():
    blocks = [Block("heading", "Cash flows", 4), table_block([["", "2018"], ["Net", "5"]], 1, 5)]
    add_sections(blocks)
    (chunk,) = chunk_filing(Filing("D", blocks, 9), RECORD)
    assert (chunk.page_start, chunk.page_end) == (5, 5) and chunk.text.startswith("Cash flows\n")


def test_text_on_both_sides_of_a_long_table_does_not_claim_its_pages():
    blocks = [Block("text", "before", 1), table_block([["", "2018"], ["Net", "5"]], 1, 2), Block("text", "after", 3)]
    add_sections(blocks)
    pages = [(c.page_start, c.page_end) for c in chunk_filing(Filing("D", blocks, 9), RECORD) if not c.is_table]
    assert pages == [(1, 1), (3, 3)]


# --- Tables ----------------------------------------------------------------------------

def test_dot_leaders_are_dropped():
    assert tidy("Net income............") == "Net income"
    assert tidy("Trade payables . . . . . .") == "Trade payables"
    assert tidy("Apple Inc. (U.S.)") == "Apple Inc. (U.S.)"


def test_dollar_goes_back_to_its_own_number():
    assert return_dollars(["Cash", "$689 $", "775"]) == ["Cash", "$689", "$775"]
    assert return_dollars(["Tax", "- $", "(4) $", "-"]) == ["Tax", "-", "$(4)", "$-"]
    assert return_dollars(["Amounts in $", "Notes"]) == ["Amounts in $", "Notes"]


def test_tidy():
    assert [tidy(c) for c in ("$ 5,363", "$ ( 321 )", "60 %", "( 4 ) %", "Other (a)")] == \
           ["$5,363", "$(321)", "60%", "(4)%", "Other (a)"]


def test_edgar_table_glues_signs_and_joins_split_columns():
    (t,) = tables("""<table><tr><td></td><td colspan=3>2026</td><td colspan=3>2025</td></tr>
        <tr><td>Net sales:</td></tr>
        <tr><td>Products</td><td>$</td><td>355,533</td><td></td><td>$</td><td>307,003</td><td></td></tr>
        <tr><td>Other</td><td colspan=2>(321</td><td>)</td><td colspan=2>269</td><td></td></tr></table>""")
    assert t.text.splitlines() == ["|  | 2026 | 2025 |", "| Net sales: |  |  |",
                                   "| Products | $355,533 | $307,003 |", "| Other | (321) | 269 |"]


def test_header_rows_are_joined_and_a_note_for_all_columns_is_written_once():
    rows = [["", "Year ended", "Year ended"], ["", "2018", "2017"]]
    assert merge_header(rows) == ["Year ended", "2018", "2017"]
    assert merge_header([["", "2018", "2018", "2017"], ["", "Q1", "Q2", "Q1"]]) == ["", "2018 Q1", "2018 Q2", "2017 Q1"]


def test_years_are_headers_not_figures():
    assert count_header_rows([["(Millions)", "2018", "2017"], ["Net income", "5", "4"]]) == 1
    assert count_header_rows([["", "2018"], ["Sales:", ""], ["Products", "5"]]) == 1


def test_layout_tables_become_text():
    assert table_block([["•", "A bullet"], ["•", "Another"]], 0, None).kind == "text"
    assert table_block([["One row", "5"]], 0, None).kind == "text"


def test_a_long_table_repeats_its_top_and_keeps_every_row():
    rows = [f"| Row {i} | {i},000 |" for i in range(100)]
    parts = split_rows("Cash flows", "| Item | 2018 |", rows, 200)
    assert len(parts) > 2
    assert all(p.startswith("Cash flows\n| Item | 2018 |\n") and count(p) <= 200 for p in parts)
    assert [line for p in parts for line in p.splitlines()[2:]] == rows


# --- HTML --------------------------------------------------------------------------------

def test_html_headings_are_bold_or_item_titles():
    bold = '<div><span style="font-weight:700">Risk Factors</span></div>'
    kinds = lambda html: [b.kind for b in html_blocks(html.encode())]
    assert kinds(bold) == ["heading"]
    assert kinds('<div><span style="font-weight:400">ITEM 1. BUSINESS</span></div>') == ["heading"]
    assert kinds("<div>Item 1A of this report describes our risks.</div>") == ["text"]
    assert kinds("<div><b>Note.</b> Then plain text</div>") == ["text"]


def test_sections_and_items():
    blocks = [Block("heading", t) if h else Block("text", t) for h, t in (
        (1, "Item 8. Financial Statements"), (1, "3M Company"), (1, "Cash Flows"), (0, "x"), (1, "Note 1"), (0, "y"))]
    add_sections(blocks)
    assert (blocks[3].item, blocks[3].section) == ("Item 8. Financial Statements", "3M Company > Cash Flows")
    assert (blocks[5].item, blocks[5].section) == ("Item 8. Financial Statements", "Note 1")


@pytest.mark.parametrize("doc_id", ["AAPL_2026", "NKE_2026"])
def test_a_real_filing_keeps_every_word(doc_id):
    path = Path(f"data/raw/{doc_id[:-5]}/{doc_id}.htm")
    if not path.exists():
        pytest.skip("corpus not downloaded")
    words = lambda text: Counter(re.findall(r"\w+", text.lower().replace(",", "")))
    filing = parse(doc_id, path)
    assert not words(filing_text(path)) - words(as_plain_doc(filing).text)


# --- Text chunks --------------------------------------------------------------------------

def test_text_chunks_never_cross_an_item_and_stay_within_the_limit():
    long = " ".join(f"word{i}" for i in range(100)) + "."
    blocks = [Block("heading", "Item 1. Business"), *[Block("text", long)] * 6,
              Block("heading", "Item 2. Properties"), Block("text", "Short.")]
    add_sections(blocks)
    chunks = chunk_filing(Filing("D", blocks, None), RECORD)
    assert all(c.n_tokens <= settings.chunk_tokens for c in chunks)
    assert chunks[-1].text == "Item 2. Properties\nShort." and chunks[0].text.startswith("Item 1. Business\n")


def test_the_context_line_names_company_year_and_item(monkeypatch):
    blocks = [Block("heading", "Item 1. Business"), Block("text", "We sell tape.")]
    add_sections(blocks)
    monkeypatch.setattr(settings, "chunk_context", False)
    assert chunk_filing(Filing("D", blocks, None), RECORD)[0].context == ""
    monkeypatch.setattr(settings, "chunk_context", True)
    assert chunk_filing(Filing("D", blocks, None), RECORD)[0].context == "3M | fiscal 2018 | Item 1. Business"
