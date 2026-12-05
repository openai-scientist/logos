"""The documentation of a dataset: what the run read about its columns, and the check that a
passage the agent cites really stands there.

A document arrives as an extra source with the role ``documentation``, or next to the data file in
a zip. The text stays in the workspace object ``documents``, which an agent reads only through
``read_document``. A rule marked codebook is a proposal until the researcher confirms it, and it
stands only on a quote that code finds in this text; the locator comes from code as well. Only
prose is stored: a table is read only when it was matched as the codebook, any other table or line
shaped like a row may hold data rows, and a model never sees one. Of a codebook with several rows
per variable only the names and labels are read."""

from __future__ import annotations

import hashlib
import re
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Collection
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path, PurePosixPath
from typing import Any

import pandas as pd
from logos_contract.handoff_dataset import ClaimEvidence
from logos_engine.harness import Actor, Workspace
from logos_tables.checks import level_text
from logos_tables.codebook import LABEL_COLUMNS, _find, _key_column, _longest_text
from pypdf import PdfReader

DOCUMENTS = "documents"
#: The ids of the documents the run opened with ``read_document``: code's record, never shown.
OPENED = "documents_opened"
#: Between two pages of a document's stored text; a quote stands on one page.
PAGE_BREAK = "\f"
_PROSE = (".txt", ".md", ".pdf", ".docx", ".rst", ".tex", ".json", ".yaml", ".yml")
_SAME = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-", "−": "-"})
#: A number as a bound is written: a sign only where a dash cannot be a range ("18-99"), commas only
#: as thousands ("1,000", not the list "1,2,3"), and not the end of a name ("Q18").
_NUMBER = re.compile(r"(?<![\w.])(?:(?<!\d\s)-)?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\d)")
_NOT_AN_ANSWER = (
    r"(?:refused|missing|unknown|don'?t know|dk|n/?a|not applicable|no answer|not asked|skipped)"
)
#: A code that stands for no answer ("999 = refused", "missing: -9") bounds no valid value.
_CODE_NUMBER = re.compile(
    rf"\S*\d\s*[=:-]?\s*{_NOT_AN_ANSWER}\b"
    rf"|\b{_NOT_AN_ANSWER}\s*(?:=|:|coded as|is)\s*-?\d[\d,.]*"
)
_DELIMITERS = ("\t", ",", ";", "|")
_TABLE_MIN_LINES = 5
_TABLE_LINE_SHARE = 0.9
#: Between the cells of a table saved as text, or set apart by a run of spaces.
_CELL_BREAK = re.compile(r"[\t,;|]| {2,}")
_WORD = re.compile(r"[^\W\d_]{2,}")
_LETTER = re.compile(r"[^\W\d_]")
_NUMBER_CELL = re.compile(r"[-+]?\d[\d.,:/%-]*")
#: A value and its label ("1=Male"): a list of them is a codebook, not a row.
_LABELLED = re.compile(r"\S\s*[=:]\s*\S")
_JSON_ROW = re.compile(r"[\[{].*[\"'][^\"']+[\"']\s*:")
_ALIGNED = re.compile(r"\S {2,}\S")
_FEWEST_CELLS = 3
_SENTENCE_WORDS = 5
_SENTENCE_ENDS = (".", "?", "!", ":")
_CELL_WORDS = 2  # the median words of a cell of a row: a sentence has more
_NUMBER_SHARE = 0.6
_LINE_WORDS = 3
_TEXT_LINE_SHARE = 0.3  # share of the lines kept that are text, in a file long enough to say
_MAY_HOLD_ROWS = "was not read as documentation: it may hold data rows."
_SHORTEST_NAME = 3


@dataclass(frozen=True)
class Member:
    """A documentation file before it is read: its name, its kind and its bytes. ``as_text`` says
    that the bytes are already text, because only the names and labels of a table were kept."""

    filename: str
    kind: str  # "codebook": the table matched to the columns; "document": any other documentation
    data: bytes
    as_text: bool = False


def _docx_text(data: bytes) -> str:
    """Extract paragraph text from a .docx archive using standard library XML parsing."""
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    with zipfile.ZipFile(BytesIO(data)) as archive:
        xml_bytes = archive.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    paragraphs: list[str] = []
    for para in root.findall(".//w:p", ns):
        runs = [node.text for node in para.findall(".//w:t", ns) if node.text]
        if runs:
            paragraphs.append("".join(runs))
    return "\n".join(paragraphs)


def text_of(filename: str, data: bytes, as_text: bool = False, max_pages: int | None = None) -> str:
    """The text of a documentation file, the pages of a PDF apart, the first ``max_pages`` of them
    when a limit is given. A file it cannot parse raises. With ``as_text`` the bytes are text
    whatever the extension says."""
    if as_text:
        return data.decode("utf-8-sig", errors="replace")
    ext = _suffix(filename)
    if ext == ".pdf":
        pages = PdfReader(BytesIO(data)).pages
        kept = pages if max_pages is None else pages[:max_pages]
        return PAGE_BREAK.join(page.extract_text() or "" for page in kept)
    if ext == ".docx":
        return _docx_text(data)
    if ext == ".xlsx":
        sheets = pd.read_excel(BytesIO(data), sheet_name=None, header=None, dtype=str)
        return "\n".join(
            " | ".join(str(c) for c in row if pd.notna(c))
            for frame in sheets.values()
            for row in frame.itertuples(index=False)
        )
    return data.decode("utf-8-sig", errors="replace")


def _table_of(filename: str, data: bytes) -> pd.DataFrame:
    if filename.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(BytesIO(data), dtype=str)
    return pd.read_csv(BytesIO(data), dtype=str, sep=None, engine="python")


def _codebook_text(filename: str, data: bytes, columns: list[str]) -> tuple[bytes, bool]:
    """A matched codebook as it may be read, and whether it is now text: whole when it has one row
    per variable, otherwise only its names and labels, because a column with many rows per name
    may hold answers."""
    table = _table_of(filename, data)
    names = {c.strip() for c in columns}
    key, share = _key_column(table, names) if names else (None, 0.0)
    if key is None or not share or not table[key].dropna().duplicated().any():
        return data, False
    label = _find(table, LABEL_COLUMNS, {key}) or _longest_text(table, {key})
    kept = table[[key, *([label] if label else [])]].drop_duplicates(subset=[key])
    return kept.to_csv(index=False).encode("utf-8"), True


def members_of_zip(
    path: Path, codebook: str | None, max_bytes: int, columns: list[str]
) -> tuple[list[Member], list[str]]:
    """The documentation inside a zip, with a gap for each member too large or unreadable."""
    found: list[Member] = []
    gaps: list[str] = []
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            name = PurePosixPath(info.filename.replace("\\", "/"))
            hidden = "__MACOSX" in name.parts or name.name.startswith(".")
            matched = info.filename == codebook
            if info.is_dir() or hidden or not (matched or name.suffix.lower() in _PROSE):
                continue
            try:  # a member that is encrypted or damaged is a gap, like any unreadable document
                with archive.open(info) as handle:  # the size a zip declares may be false
                    data = handle.read(max_bytes + 1)
                if len(data) > max_bytes:
                    gaps.append(f"{info.filename} was not read as documentation: it is too large.")
                    continue
                as_text = False
                if matched:
                    data, as_text = _codebook_text(info.filename, data, columns)
            except Exception as exc:
                gaps.append(f"{info.filename} could not be read as documentation: {exc}"[:240])
                continue
            kind = "codebook" if matched else "document"
            found.append(Member(info.filename, kind, data, as_text))
    return found, gaps


def _cells(line: str) -> list[str]:
    return [cell.strip() for cell in _CELL_BREAK.split(line.strip().strip("|")) if cell.strip()]


def _own_cells(line: str) -> list[str]:
    """The cells of a line by its own delimiter: a list such as ``1, 2`` is one cell of a table
    written with pipes or tabs."""
    for delimiter in ("|", "\t"):
        if delimiter in line:
            stripped = line.strip().strip(delimiter)
            return [cell.strip() for cell in stripped.split(delimiter) if cell.strip()]
    return _cells(line)


def _names_a_column(line: str, columns: Collection[str]) -> bool:
    """Whether a line of a table speaks of a column of the data: it is then a codebook's line. Its
    first cell is the name of a column, with a letter in it (``Q1`` has one, the year ``2020`` has
    none), and another cell is prose of at least three words: ``male | employed | Boston`` is a row
    of data that holds a column's name by chance, and a model never sees one."""
    name, *rest = _own_cells(line) or [""]
    if not rest or name.casefold() not in columns or not _LETTER.search(name):
        return False
    numbers = sum(bool(_NUMBER_CELL.fullmatch(cell)) for cell in rest)
    if numbers * 2 > len(rest):
        return False
    return any(len(_WORD.findall(cell)) >= _LINE_WORDS for cell in rest)


def _reads_as_row(line: str) -> bool:
    """Whether a line has the shape of one row of a table: JSON, cells of a word or two, numbers
    for the most part, or columns set apart by spaces. A sentence and a list of value labels do
    not; a line that leaves the question open counts as a row, since a model never sees one."""
    stripped = line.strip()
    if _JSON_ROW.match(stripped):
        return True
    words = _WORD.findall(stripped)
    if len(words) >= _SENTENCE_WORDS and stripped.endswith(_SENTENCE_ENDS):
        return False
    cells = _cells(stripped)
    labelled = sum(bool(_LABELLED.search(cell)) for cell in cells)
    median_words = sorted(len(c.split()) for c in cells)[len(cells) // 2] if cells else 0
    if len(cells) >= _FEWEST_CELLS and labelled < len(cells) / 2 and median_words <= _CELL_WORDS:
        return True
    tokens = stripped.split()
    numbers = sum(bool(_NUMBER_CELL.fullmatch(t.strip(",;|"))) for t in tokens)
    return (len(tokens) >= 2 and numbers >= _NUMBER_SHARE * len(tokens)) or (
        len(_ALIGNED.findall(stripped)) >= 2
    )


def _is_table(text: str, columns: Collection[str]) -> bool:
    """Whether the lines of a text have one shape: the same number of one delimiter in nearly all
    of them. Prose does not; a table of data rows saved as text does. A line that names a column
    of the data is left out of this: a Markdown document writes its codebook as a table."""
    lines = [line for line in text.splitlines() if line.strip()]
    lines = [line for line in lines if not _names_a_column(line, columns)]
    if len(lines) < _TABLE_MIN_LINES:
        return False
    for delimiter in _DELIMITERS:
        counts = [line.count(delimiter) for line in lines]
        common = max(set(counts), key=counts.count)
        if common and counts.count(common) >= _TABLE_LINE_SHARE * len(lines):
            return True
    return False


def _prose_of(text: str, columns: Collection[str]) -> tuple[str, int]:
    """``text`` with every line that may be a row of a table taken out, page by page, and how many
    lines went. A line that names a column of the data stays."""
    dropped = 0
    pages = []
    for page in text.split(PAGE_BREAK):
        kept = []
        for line in page.splitlines():
            if line.strip() and _reads_as_row(line) and not _names_a_column(line, columns):
                dropped += 1
            else:
                kept.append(line)
        pages.append("\n".join(kept))
    return PAGE_BREAK.join(pages), dropped


def _reads_as_text(text: str, columns: Collection[str]) -> bool:
    """Whether what is left of a file reads as text: in a file long enough to say, enough of its
    lines hold several words or name a column of the data. One word per line is a table of one
    column."""
    lines = [line for line in text.replace(PAGE_BREAK, "\n").splitlines() if line.strip()]
    if not lines:
        return False
    if len(lines) < _TABLE_MIN_LINES:
        return True
    texts = sum(
        len(_WORD.findall(ln)) >= _LINE_WORDS or _names_a_column(ln, columns) for ln in lines
    )
    return texts >= _TEXT_LINE_SHARE * len(lines)


def _suffix(filename: str) -> str:
    return PurePosixPath(filename.replace("\\", "/")).suffix.lower()


def stored(
    members: list[Member],
    max_chars: int,
    columns: Collection[str] = (),
    max_pages: int | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """The records of the ``documents`` object and the gap of each file that gave no usable text
    or that may hold data rows. Only prose goes through: a file is read when it is the matched
    codebook or a text format (txt, md, pdf), a line that may be a row is taken out, and a file
    with no text left is not stored. ``columns`` are the column names of the data."""
    records: list[dict[str, Any]] = []
    gaps: list[str] = []
    names = {c.strip().casefold() for c in columns}
    for member in members:
        prose = member.kind != "codebook"
        if prose and _suffix(member.filename) not in _PROSE:
            gaps.append(f"{member.filename} {_MAY_HOLD_ROWS}")
            continue
        try:  # documentation is help: a file that cannot be read is a gap, not a failed run
            text = text_of(member.filename, member.data, member.as_text, max_pages)
            cut = (
                max_pages is not None
                and not member.as_text
                and _suffix(member.filename) == ".pdf"
                and text.count(PAGE_BREAK) + 1 == max_pages
                and len(PdfReader(BytesIO(member.data)).pages) > max_pages
            )
        except Exception as exc:
            gaps.append(f"{member.filename} could not be read as documentation: {exc}"[:240])
            continue
        if cut:
            gaps.append(f"Only the first {max_pages} pages of {member.filename} were read.")
        if not text.replace(PAGE_BREAK, "").strip():
            gaps.append(f"{member.filename} holds no text that code can read (a scan, perhaps).")
            continue
        if prose:
            if _is_table(text.replace(PAGE_BREAK, "\n"), names):
                gaps.append(f"{member.filename} {_MAY_HOLD_ROWS}")
                continue
            text, dropped = _prose_of(text, names)
            if not _reads_as_text(text, names):
                gaps.append(f"{member.filename} {_MAY_HOLD_ROWS}")
                continue
            if dropped:
                gaps.append(f"{member.filename}: {dropped} lines shaped like rows were left out.")
        if len(text) > max_chars:
            gaps.append(f"Only the first {max_chars} characters of {member.filename} were read.")
            text = text[:max_chars]
        records.append(
            {
                "id": f"doc{len(records) + 1}",
                "filename": member.filename,
                "kind": member.kind,
                "sha256": hashlib.sha256(member.data).hexdigest(),
                "chars": len(text),
                "text": text,
            }
        )
    return records, gaps


def documents_of(ws: Workspace) -> list[dict[str, Any]]:
    return list(ws.get(DOCUMENTS) or [])


def opened(ws: Workspace) -> list[str]:
    """The ids of the documents ``read_document`` returned text of in this run."""
    return list(ws.get(OPENED) or [])


def mark_opened(ws: Workspace, document_id: str) -> None:
    with ws.exclusive():
        held = opened(ws)
        if document_id not in held:
            ws.put(OPENED, [*held, document_id], Actor.agent)


def _flat(text: str) -> str:
    """Text as a quote is compared: the same characters, quotes and dashes; spacing and case do
    not count, since a PDF breaks lines where the page ends."""
    return " ".join(unicodedata.normalize("NFKC", text).translate(_SAME).split()).casefold()


def _found_in(ws: Workspace, quote: str) -> tuple[dict[str, Any], int] | None:
    """The document and the page (from 1) that hold ``quote``."""
    wanted = _flat(quote)
    for document in documents_of(ws):
        for number, page in enumerate(document["text"].split(PAGE_BREAK), 1):
            if wanted in _flat(page):
                return document, number
    return None


def _numbers_in(text: str) -> set[float]:
    return {float(n.replace(",", "")) for n in _NUMBER.findall(_CODE_NUMBER.sub(" ", text))}


def quote_refusal(
    ws: Workspace,
    quote: str | None,
    min_chars: int,
    *,
    low: float | None = None,
    high: float | None = None,
    levels: list[Any] | None = None,
) -> str | None:
    """Why ``quote`` does not back a rule: it is absent, too short, not in a document the run
    read, or it does not state the bounds or the levels of the rule."""
    if not (quote or "").strip():
        return "a rule marked codebook needs quote: the exact passage of the documentation"
    if len(_flat(quote)) < min_chars:
        return (
            f"this quote is too short to stand for a passage: give at least {min_chars} characters"
        )
    if _found_in(ws, quote) is None:
        return (
            "this quote is not in the documentation the run read: copy the passage exactly with "
            "read_document, from one page, or mark the rule model"
        )
    return _unstated(_flat(quote), low, high, levels)


def _unstated(
    flat: str, low: float | None, high: float | None, levels: list[Any] | None
) -> str | None:
    """What of a rule the compared text does not state; None when it states every part."""
    held = _numbers_in(flat)
    if absent := [b for b in (low, high) if b is not None and float(b) not in held]:
        return f"this quote does not state {', '.join(f'{b:g}' for b in absent)}: quote the bounds"
    unstated = [text for text in (level_text(v) for v in levels or []) if not _states(flat, text)]
    if unstated:
        return f"this quote does not state the levels {', '.join(unstated)}: quote them"
    return None


_SAYS_UNIQUE = re.compile(r"\b(?:unique|distinct|no duplicates?|only once|appears? once)\b")


def states_unique(quote: str) -> bool:
    """Whether a passage says that values occur once: no bound or level stands for that."""
    return _SAYS_UNIQUE.search(_flat(quote)) is not None


_SAYS_BLANK = re.compile(
    r"\b(?:blank|empty|left empty|no answer|not answered|unanswered|missing|skipped)\b"
)


def says_blank(quote: str) -> bool:
    """Whether a passage speaks of an empty cell."""
    return _SAYS_BLANK.search(_flat(quote)) is not None


def _states(flat_quote: str, words: str) -> bool:
    """Whether ``words`` stand in the compared text of a quote as whole words."""
    return re.search(rf"(?<!\w){re.escape(_flat(words))}(?!\w)", flat_quote) is not None


def _own_label(ws: Workspace, column: str) -> str | None:
    """The label the file or a codebook gave ``column``. A label a model wrote does not count: a
    model could then write the words of the passage it wants to cite."""
    variables = (ws.get("data_card") or {}).get("variables", [])
    found = next((v for v in variables if v["name"] == column), {})
    return found.get("label") if found.get("label_source") != "llm" else None


def _mentions(flat_quote: str, name: str | None) -> list[tuple[int, int]]:
    """Where a name stands in the quote. A name of one or two letters (a, id) is a common word of
    a sentence and identifies nothing."""
    if not name or (len(name.strip()) < _SHORTEST_NAME and name.strip().isalpha()):
        return []
    wanted = rf"(?<!\w){re.escape(_flat(name))}(?!\w)"
    return [found.span() for found in re.finditer(wanted, flat_quote)]


def _column_mentions(ws: Workspace, flat_quote: str, column: str) -> list[tuple[int, int]]:
    return [*_mentions(flat_quote, column), *_mentions(flat_quote, _own_label(ws, column))]


def names_columns(ws: Workspace, quote: str, columns: list[str]) -> bool:
    """Whether the passage names each of ``columns`` by its name or its own label. A real passage
    with the right numbers can still be about another column."""
    flat = _flat(quote)
    return all(_column_mentions(ws, flat, c) for c in columns)


_BLANK_LINE = re.compile(r"\n\s*\n")


def _head(ws: Workspace, column: str) -> re.Pattern[str] | None:
    """The start of a line that opens an entry of ``column``: its name or its own label, as whole
    words, after nothing but marks and a list number (``- age``, ``### Age``, ``33 G3 - grade``)."""
    names = [
        _flat(n)
        for n in (column, _own_label(ws, column))
        if n and not (len(n.strip()) < _SHORTEST_NAME and n.strip().isalpha())
    ]
    if not names:
        return None
    return re.compile(rf"\W*(?:\d+[.):]?\s+)?(?:{'|'.join(re.escape(n) for n in names)})(?!\w)")


def _entries(lines: list[str], opened: list[str | None]) -> dict[str, list[str]]:
    """The entries of a page: each runs from a line that opens a column to the line before the
    next line that opens any column (or the end of the page)."""
    found: dict[str, list[str]] = {}
    for i, column in enumerate(opened):
        if column is None:
            continue
        j = next((k for k in range(i + 1, len(lines)) if opened[k] is not None), len(lines))
        found.setdefault(column, []).append("\n".join(lines[i:j]))
    return found


def _fitted(entry: str, max_chars: int) -> str:
    """An entry cut after a whole line when it is longer than ``max_chars``; its first line, which
    names the column, always stays (cut at ``max_chars`` when it alone is longer)."""
    if len(entry) <= max_chars:
        return entry
    kept = ""
    for line in entry.splitlines():
        if kept and len(kept) + len(line) + 1 > max_chars:
            break
        kept = f"{kept}\n{line}" if kept else line
    return kept[:max_chars]


def listed_around(listed: list[str], quote: str) -> str:
    """The listed passage that holds ``quote`` (the shortest, when several do), or ``quote``
    itself when none does."""
    wanted = _flat(quote)
    holding = [p for p in listed if wanted and wanted in _flat(p)]
    return min(holding, key=len) if holding else quote


def passages_about(
    ws: Workspace, columns: list[str], *, limit: int, max_chars: int
) -> dict[str, list[str]]:
    """The passages of the documentation that name each of ``columns``, as written, at most
    ``limit`` each and ``max_chars`` long, only for a column that has one. A passage is the entry
    of a column: the lines from the one that opens with its name or its own label to the next that
    opens with another column's (a PDF may put a blank line between the lines of one entry). A
    column with no such entry gets the blocks of text that name it. Each passage is a text that
    ``claim_of`` takes as the evidence of a statement about the column. Every column of the
    sources opens an entry, so the entry of one column ends where the next column's begins,
    whichever columns are asked."""
    known = [c for held in (ws.get("columns") or {}).values() for c in held]
    every = dict.fromkeys([*columns, *known])
    heads = {c: head for c in every if (head := _head(ws, c)) is not None}
    entries: dict[str, list[str]] = {}
    pages = [p for d in documents_of(ws) for p in d["text"].split(PAGE_BREAK)]
    for page in pages:
        lines = [ln.strip() for ln in page.splitlines() if ln.strip()]
        opened: list[str | None] = []
        for line in lines:
            flat = _flat(line)
            widths = {c: m.end() for c, h in heads.items() if (m := h.match(flat))}
            opened.append(max(widths, key=widths.__getitem__) if widths else None)
        for column, found in _entries(lines, opened).items():
            entries.setdefault(column, []).extend(found)
    result: dict[str, list[str]] = {}
    for column in columns:
        found = [_fitted(e, max_chars) for e in entries.get(column, [])]
        if not found:  # prose: the blocks that speak of the column
            for page in pages:
                found += [
                    _fitted(block.strip(), max_chars)
                    for block in _BLANK_LINE.split(page)
                    if block.strip() and _column_mentions(ws, _flat(block), column)
                ]
        if found:
            result[column] = sorted(dict.fromkeys(found), key=len)[:limit]
    return result


def prose_of(ws: Workspace, columns: list[str], *, max_chars: int) -> str:
    """The prose of the documentation that is about the dataset as a whole, as written, at most
    ``max_chars`` long: the blocks of text (set apart by a blank line) in which no line opens the
    entry of a column. The attribute list is left out; prose that merely names columns stays."""
    heads = [h for c in columns if (h := _head(ws, c)) is not None]
    blocks: list[str] = []
    for document in documents_of(ws):
        for page in document["text"].split(PAGE_BREAK):
            for block in _BLANK_LINE.split(page):
                lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
                if lines and not any(h.match(_flat(ln)) for ln in lines for h in heads):
                    blocks.append("\n".join(lines))
    return "\n\n".join(dict.fromkeys(blocks))[:max_chars]


_SENTENCE_END = re.compile(r"[.;!?](?=\s|$)")


def _sentence_of(flat_quote: str, position: int) -> tuple[int, int]:
    """The start and end of the sentence of the quote that holds ``position``. A full stop inside a
    number (``0.5``) does not end one."""
    ends = [m.end() for m in _SENTENCE_END.finditer(flat_quote)]
    start = max((e for e in ends if e <= position), default=0)
    return start, min((e for e in ends if e > position), default=len(flat_quote))


def _inside(span: tuple[int, int], outer: tuple[int, int]) -> bool:
    return outer[0] <= span[0] and span[1] <= outer[1]


def _part_about(ws: Workspace, flat_quote: str, column: str) -> str:
    """The parts of a quote that speak of ``column``: from each mention of its name or own label
    up to the next mention of another column. A mention inside its own name or label is its own.
    A mention in a sentence that names another column too has no part: such a sentence does not
    say which column its numbers belong to ("Bonus, unlike Pay, ranges from 5 to 50")."""
    own = _column_mentions(ws, flat_quote, column)
    names = [v["name"] for v in (ws.get("data_card") or {}).get("variables", [])]
    mentioned = [
        span for name in names if name != column for span in _column_mentions(ws, flat_quote, name)
    ]
    # a mention inside the longer name of another column belongs to that column ("Age Group")
    own = [s for s in own if not any(_inside(s, longer) and s != longer for longer in mentioned)]
    others = [span for span in mentioned if not any(_inside(span, mine) for mine in own)]
    starts = sorted(start for start, _ in others)
    parts = []
    for own_start, end in own:
        first, last = _sentence_of(flat_quote, own_start)
        if any(first <= start < last for start in starts):
            continue
        parts.append(flat_quote[end : next((s for s in starts if s >= end), len(flat_quote))])
    return "\n".join(parts)


def not_about(columns: list[str], what: str) -> str:
    """What the agent is told when a real passage does not name the columns it should back."""
    return (
        f"this passage does not name {', '.join(columns)} or the label of that column, so {what}; "
        "quote a passage that names the column to change that"
    )


def rule_note(
    ws: Workspace,
    quote: str,
    columns: list[str],
    what: str,
    *,
    low: float | None = None,
    high: float | None = None,
    levels: list[Any] | None = None,
) -> str | None:
    """Why a real passage cannot back this rule of ``columns``: it does not name each of them, or
    it states the bounds or the levels only for another column. None when it can."""
    if not names_columns(ws, quote, columns):
        return not_about(columns, what)
    flat = _flat(quote)
    apart = [c for c in columns if _unstated(_part_about(ws, flat, c), low, high, levels)]
    if apart:
        return (
            f"this passage does not state the rule in the part about {', '.join(apart)}, after "
            f"the name and before another column, in a sentence that names no other column, so "
            f"{what}; quote the part of that column"
        )
    return None


def _is_own_label(ws: Workspace, column: str, quote: str) -> bool:
    """Whether ``quote`` is the whole label that the data file itself gave ``column``."""
    variables = (ws.get("data_card") or {}).get("variables", [])
    found = next((v for v in variables if v["name"] == column), {})
    return found.get("label_source") == "file" and _flat(found.get("label") or "") == _flat(quote)


def time_quote_refusal(ws: Workspace, column: str, quote: str, min_chars: int) -> str | None:
    """Why ``quote`` cannot back the time axis of ``column``: it is neither the file's own label
    of the column nor a passage of the documentation."""
    if _is_own_label(ws, column, quote):
        return None
    if reason := quote_refusal(ws, quote, min_chars):
        return f"time_quote: {reason}; a time axis needs no quote, so leave it out or copy it"
    return None


def claim_of(ws: Workspace, column: str, quote: str) -> dict[str, Any] | None:
    """The source and the evidence of a statement about ``column`` from a quote that passed
    ``time_quote_refusal``; None when the passage does not name the column. The evidence is shown
    to the researcher; it confirms nothing. A label names the column but says nothing of time, so
    the tier read from it stays the model's, with the label as its evidence."""
    if _is_own_label(ws, column, quote):
        evidence = ClaimEvidence(quote=quote.strip(), locator=f"variable label of {column}")
        return {"source": "model", "evidence": evidence.model_dump(mode="json")}
    if not names_columns(ws, quote, [column]):
        return None
    found = _found_in(ws, quote)
    if found is None:
        raise ValueError("a claim from a quote that is not in the documentation")
    return {"source": found[0]["kind"], "evidence": evidence_of(ws, quote)}


def evidence_of(ws: Workspace, quote: str) -> dict[str, Any]:
    """The evidence of a quote that passed ``quote_refusal``: the locator is written by code."""
    found = _found_in(ws, quote)
    if found is None:
        raise ValueError("evidence of a quote that is not in the documentation")
    document, page = found
    pages = document["text"].count(PAGE_BREAK) + 1
    locator = f"{document['filename']}, page {page}" if pages > 1 else document["filename"]
    return ClaimEvidence(quote=quote.strip(), locator=locator).model_dump(mode="json")
