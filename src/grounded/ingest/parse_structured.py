"""
parse_structured.py: turn a filing into blocks (headings, text, tables) in reading order.

  PDF (FinanceBench)  reads the output saved by run_docling.py
  HTML (EDGAR)        our own walk over the page. The filings have no <th> or <h1>
                      tags, only bold text, so a library would have to guess too.

Tables become compact markdown, one line per row:

  | (Millions) | 2018 | 2017 | 2016 |
  | Purchases of property, plant and equipment (PP&E) | (1,577) | (1,373) | (1,420) |
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString, Tag

from grounded.config import settings
from grounded.ingest.parse_naive import ParsedDoc, join_pages, squeeze


@dataclass
class Block:
    kind: str                            # "heading", "text" or "table"
    text: str                            # for a table: the whole table as markdown
    page: int | None = None              # counted from 0, like FinanceBench; None for HTML
    header: str = ""                     # tables only: the header row
    rows: list[str] = field(default_factory=list)      # tables only: the rows below it
    item: str = ""                       # the 10-K item this block belongs to
    section: str = ""                    # the headings directly above it


@dataclass
class Filing:
    doc_id: str
    blocks: list[Block]
    n_pages: int | None                  # None for HTML


# --- Tables: shared by both formats ------------------------------------------------

_YEAR = re.compile(r"(19|20)\d\d")
_NUMBER = re.compile(r"[($]*\d[\d,.]*[)%]*")
_BULLET = re.compile(r"[•■●▪◦–—*-]|\(?\w{1,3}[.)]")


def tidy(cell: str) -> str:
    """
    One line, with $, brackets and % attached to their number: "$ ( 321 )" -> "$(321)".
    Dot leaders ("Net income ........") are dropped.
    """
    cell = " ".join(re.sub(r"(\s*\.){4,}", " ", cell).split())
    cell = re.sub(r"([$(])\s+(?=[$(\d.])", r"\1", cell)
    return re.sub(r"(?<=\d)\s+(?=[)%])|(?<=\))\s+(?=%)", "", cell)


def return_dollars(row: list[str]) -> list[str]:
    """Docling often puts a column's $ at the end of the cell before it: "$689 $ | 775" -> "$689 | $775"."""
    row = list(row)
    for i, following in enumerate(row[1:]):
        if row[i].endswith(" $") and re.match(r"[(\d.–—-]", following):
            row[i], row[i + 1] = row[i][:-2], "$" + following
    return row


def is_figure(cell: str) -> bool:
    """A number that is not a year. Years sit in header rows."""
    return bool(_NUMBER.fullmatch(cell)) and not _YEAR.fullmatch(cell)


def count_header_rows(grid: list[list[str]]) -> int:
    """The rows above the first one that has a label and a figure. 0 if they are not at the top."""
    for n, row in enumerate(grid):
        if row[0] and any(is_figure(c) for c in row[1:]):
            # "Net sales:" just above the first figures is a label, not a header.
            while n and not any(grid[n - 1][1:]):
                n -= 1
            return n if n <= 5 else 0
    return 0


def merge_header(rows: list[list[str]]) -> list[str]:
    """
    One header row from several, joined per column. Text that spans every data
    column, such as "(in millions)", is written once, in the first cell.
    """
    first, columns = [], [[] for _ in rows[0]]
    for row in rows:
        values = row[1:]
        if len(values) > 1 and values[0] and len(set(values)) == 1:
            first += [row[0], values[0]]
            continue
        first.append(row[0])
        for column, value in zip(columns[1:], values):
            if value not in column:
                column.append(value)
    columns[0] = list(dict.fromkeys(first))
    return [" ".join(filter(None, column)) for column in columns]


def table_block(grid: list[list[str]], n_header: int, page: int | None) -> Block | None:
    """
    `grid` is rectangular. In header rows a spanning cell is repeated in every
    column it covers; in other rows it is written once.
    """
    keep = [i for i in range(len(grid[0]) if grid else 0) if any(row[i] for row in grid)]
    grid = [[row[i] for i in keep] for row in grid]
    header, body = grid[:n_header], [row for row in grid[n_header:] if any(row)]
    header = [row for row in header if any(row)]
    if not header and not body:
        return None
    # Layout, not data: a single row, a single column, or a bullet with its text.
    if (len(header) + len(body) < 2 or len(keep) < 2
            or all(_BULLET.fullmatch(row[0]) for row in header + body if row[0])):
        lines = [" ".join(filter(None, dict.fromkeys(row))) for row in header + body]
        return Block("text", "\n".join(lines), page)
    line = lambda row: "| " + " | ".join(row) + " |"
    head = line(merge_header(header)) if header else ""
    rows = [line(row) for row in body]
    return Block("table", "\n".join([head, *rows] if head else rows), page, head, rows)


# --- PDF ---------------------------------------------------------------------------

def page_index(prov) -> int:
    """Docling counts pages from 1, everything in this project counts from 0. Converted only here."""
    return prov.page_no - 1


def docling_table(item) -> tuple[list[list[str]], int]:
    grid, n_header = [], 0
    for r, row in enumerate(item.data.grid):
        is_header = r == n_header and any(c.column_header and c.text.strip() for c in row)
        n_header += is_header
        grid.append(return_dollars([
            tidy(c.text) if is_header or (c.start_row_offset_idx, c.start_col_offset_idx) == (r, i) else ""
            for i, c in enumerate(row)]))
    return grid, n_header or count_header_rows(grid)


def text_by_page(item) -> list[tuple[int, str]]:
    """A paragraph that runs onto the next page is cut where the page ends."""
    pieces: dict[int, str] = {}
    last = 0
    for prov in item.prov:
        page, end = page_index(prov), prov.charspan[1]
        pieces[page] = pieces.get(page, "") + item.text[last:end]
        last = end
    pieces[page_index(item.prov[-1])] += item.text[last:]        # never lose a tail
    return [(page, squeeze(text)) for page, text in pieces.items()]


def docling_blocks(document: dict) -> tuple[list[Block], int]:
    from docling_core.types.doc import DoclingDocument
    doc = DoclingDocument.model_validate(document)
    blocks = []
    # Pictures are included: a table mistaken for a picture still has its text inside.
    for item, _ in doc.iterate_items(traverse_pictures=True):
        if not getattr(item, "prov", None):
            continue
        if hasattr(item, "data") and hasattr(item.data, "grid"):
            grid, n_header = docling_table(item)
            blocks.append(table_block(grid, n_header, page_index(item.prov[0])))
        elif getattr(item, "text", ""):
            label = item.label.value
            marker = getattr(item, "marker", "")
            for page, text in text_by_page(item):
                if label == "section_header" and text.lower() != "table of contents":
                    blocks.append(Block("heading", text, page))
                else:
                    blocks.append(Block("text", f"{marker} {text}".strip(), page))
                marker = ""
    return [b for b in blocks if b and b.text], len(doc.pages)


# --- HTML --------------------------------------------------------------------------

_BLOCK_TAGS = {"div", "p", "li", "ul", "ol", "hr", "body", "html", "center", *(f"h{n}" for n in range(1, 7))}
_WEIGHT = re.compile(r"font-weight:\s*(\w+)")


def is_bold(string: NavigableString) -> bool:
    for tag in string.parents:
        if tag.name in ("b", "strong"):
            return True
        if match := _WEIGHT.search(tag.get("style") or ""):
            return match[1] in ("bold", "600", "700", "800", "900")
    return False


def html_table(table: Tag) -> tuple[list[list[str]], int]:
    """
    EDGAR puts "$", "(" and ")" in cells of their own and pads with empty columns.
    Glue the signs to their number, then join columns that share a header cell.
    """
    rows = []                            # each row: (first column, columns covered, text)
    busy: dict[int, int] = {}            # column -> how many more rows a cell from above covers
    for tr in table.find_all("tr"):
        cells, column = [], 0
        covered = {c for c, left in busy.items() if left}
        busy = {c: left - 1 for c, left in busy.items() if left}
        for td in tr.find_all(["td", "th"]):
            while column in covered:
                column += 1
            width = int(td.get("colspan") or 1)
            if (height := int(td.get("rowspan") or 1)) > 1:
                busy.update({c: height - 1 for c in range(column, column + width)})
            cells.append((column, width, tidy(td.get_text(" "))))
            column += width
        if any(text for _, _, text in cells):
            rows.append(cells)
    if not rows:
        return [], 0
    width = max(cells[-1][0] + cells[-1][1] for cells in rows)
    once = []
    for cells in rows:
        row = [""] * width
        filled = [[start, text] for start, _, text in cells if text]
        for n, (start, text) in enumerate(filled):
            if re.fullmatch(r"[$(]+", text) and n + 1 < len(filled):
                filled[n + 1][1] = text + filled[n + 1][1]
            elif re.fullmatch(r"[)%]+", text) and n:
                back = next((i for i in range(n - 1, -1, -1) if row[filled[i][0]]), None)
                if back is None:
                    row[start] = text
                else:
                    row[filled[back][0]] += text
            else:
                row[start] = text
        once.append(row)
    n_header = count_header_rows(once)
    for r in range(n_header):            # repeat a header cell over every column it covers
        for start, span, text in rows[r]:
            once[r][start:start + span] = [text] * span

    # A header cell often covers three columns, with "$1" in one row and "2" one column over.
    columns = [list(c) for c in zip(*once)]
    joined = [columns[0]]
    for column in columns[1:]:
        before = joined[-1]
        same_header = column[:n_header] == before[:n_header] and (
            any(column[:n_header]) or all(is_figure(c) for c in before + column if c))
        if same_header and not any(a and b for a, b in zip(before[n_header:], column[n_header:])):
            joined[-1] = before[:n_header] + [a or b for a, b in zip(before[n_header:], column[n_header:])]
        else:
            joined.append(column)
    # Columns that hold only a header repeat it and nothing else.
    if n_header:
        joined = [c for i, c in enumerate(joined) if i == 0 or any(c[n_header:])
                  or not any(c[:n_header] == d[:n_header] for d in joined if d is not c)]
    return [list(r) for r in zip(*joined)], n_header


def html_blocks(html: bytes) -> list[Block]:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup.find_all(["script", "style", "ix:header"]):      # as in parse_naive.py
        tag.decompose()
    blocks: list[Block] = []
    run: list[NavigableString] = []      # the strings of the paragraph being read

    def finish() -> None:
        text = " ".join(" ".join(run).split())
        if text:
            bold = any(c.isalpha() for c in text) and all(is_bold(s) for s in run if s.strip())
            # Nike's item titles are large but not bold. A sentence that mentions an item ends with a full stop.
            title = len(text) <= 200 and _ITEM.match(text) and not text.endswith(".")
            heading = len(text) <= 300 and (bold or title)
            blocks.append(Block("heading" if heading else "text", squeeze(text)))
        run.clear()

    def walk(node: Tag) -> None:
        for child in node.children:
            if type(child) is NavigableString:
                run.append(child)
            elif isinstance(child, Tag):
                boundary = child.name in _BLOCK_TAGS or child.name == "table"
                if boundary:
                    finish()
                if child.name == "table":
                    if block := table_block(*html_table(child), None):
                        blocks.append(block)
                else:
                    walk(child)
                if boundary:
                    finish()

    walk(soup)
    finish()
    return blocks


# --- Sections and the public functions ------------------------------------------------

_ITEM = re.compile(r"item\s*(\d{1,2}[abc]?)\b[\s.:—–-]*(\S.{2,})", re.IGNORECASE)


def add_sections(blocks: list[Block]) -> None:
    """
    Give every block its 10-K item and the headings directly above it. Headings in
    a row belong together: "3M Company" > "Consolidated Statement of Cash Flows".
    """
    item, stack, reading_headings = "", [], False
    for block in blocks:
        if block.kind == "heading":
            stack = [*stack, block.text][-3:] if reading_headings else [block.text]
            if match := _ITEM.match(block.text):
                item, stack = f"Item {match[1].upper()}. {match[2]}", []
            reading_headings = True
        else:
            reading_headings = False
        block.item, block.section = item, " > ".join(stack)


def parse(doc_id: str, path: Path) -> Filing:
    if path.suffix.lower() == ".pdf":
        saved = settings.docling_dir / f"{doc_id}.json"
        if not saved.exists():
            raise RuntimeError(f"{saved} is missing. Run `make parse` first.")
        blocks, n_pages = docling_blocks(json.loads(saved.read_text())["document"])
    else:
        blocks, n_pages = html_blocks(path.read_bytes()), None
    add_sections(blocks)
    return Filing(doc_id, blocks, n_pages)


def as_plain_doc(filing: Filing) -> ParsedDoc:
    """The blocks as one text, so the fixed size chunker can cut it exactly like the naive parse."""
    if filing.n_pages is None:
        return ParsedDoc(filing.doc_id, "\n".join(b.text for b in filing.blocks), None)
    pages = [[] for _ in range(filing.n_pages)]
    for block in filing.blocks:
        pages[block.page].append(block.text)
    return join_pages(filing.doc_id, ["\n".join(p) for p in pages])
