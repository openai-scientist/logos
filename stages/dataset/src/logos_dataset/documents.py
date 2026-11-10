"""The documentation of a dataset: what the run read about its columns, and the check that a
passage the agent cites really stands there.

A document arrives as an extra source with the role ``documentation``, or next to the data file in
a zip. The text stays in the workspace object ``documents``, which an agent reads only through
``read_document``. A rule marked codebook changes values, so it stands only on a quote that code
finds in this text; the locator comes from code as well. A table in a zip is read only when it
was matched as the codebook: any other table may hold data rows, and a model never sees one."""

from __future__ import annotations

import hashlib
import re
import unicodedata
import zipfile
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path, PurePosixPath
from typing import Any

import pandas as pd
from logos_contract.handoff_dataset import ClaimEvidence
from logos_engine.harness import Workspace
from logos_tables.checks import level_text
from pypdf import PdfReader

DOCUMENTS = "documents"
#: Between two pages of a document's stored text; a quote stands on one page.
PAGE_BREAK = "\f"
_PROSE = (".txt", ".md", ".pdf")
_TABLES = (".csv", ".tsv", ".xlsx")
READABLE = (*_PROSE, *_TABLES)
_SAME = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-", "−": "-"})
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_SHORTEST_NAME = 3


@dataclass(frozen=True)
class Member:
    """A documentation file before it is read: its name, its kind and its bytes."""

    filename: str
    kind: str  # "codebook": the table matched to the columns; "document": any other documentation
    data: bytes


def text_of(filename: str, data: bytes) -> str:
    """The text of a documentation file, the pages of a PDF apart. A file it cannot parse raises."""
    ext = PurePosixPath(filename.replace("\\", "/")).suffix.lower()
    if ext == ".pdf":
        pages = PdfReader(BytesIO(data)).pages
        return PAGE_BREAK.join(page.extract_text() or "" for page in pages)
    if ext == ".xlsx":
        sheets = pd.read_excel(BytesIO(data), sheet_name=None, header=None, dtype=str)
        return "\n".join(
            " | ".join(str(c) for c in row if pd.notna(c))
            for frame in sheets.values()
            for row in frame.itertuples(index=False)
        )
    return data.decode("utf-8-sig", errors="replace")


def members_of_zip(
    path: Path, codebook: str | None, max_bytes: int
) -> tuple[list[Member], list[str]]:
    """The documentation inside a zip, with a gap for each member too large to read."""
    found: list[Member] = []
    gaps: list[str] = []
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            name = PurePosixPath(info.filename.replace("\\", "/"))
            hidden = "__MACOSX" in name.parts or name.name.startswith(".")
            matched = info.filename == codebook
            if info.is_dir() or hidden or not (matched or name.suffix.lower() in _PROSE):
                continue
            with archive.open(info) as handle:  # the size a zip declares may be false
                data = handle.read(max_bytes + 1)
            if len(data) > max_bytes:
                gaps.append(f"{info.filename} was not read as documentation: it is too large.")
                continue
            found.append(Member(info.filename, "codebook" if matched else "document", data))
    return found, gaps


def stored(members: list[Member], max_chars: int) -> tuple[list[dict[str, Any]], list[str]]:
    """The records of the ``documents`` object and the gap of each file that gave no usable text."""
    records: list[dict[str, Any]] = []
    gaps: list[str] = []
    for member in members:
        try:  # documentation is help: a file that cannot be read is a gap, not a failed run
            text = text_of(member.filename, member.data)
        except Exception as exc:
            gaps.append(f"{member.filename} could not be read as documentation: {exc}"[:240])
            continue
        if not text.replace(PAGE_BREAK, "").strip():
            gaps.append(f"{member.filename} holds no text that code can read (a scan, perhaps).")
            continue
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
    return {float(n.replace(",", "")) for n in _NUMBER.findall(text)}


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
    if absent := [b for b in (low, high) if b is not None and abs(float(b)) not in held]:
        return f"this quote does not state {', '.join(f'{b:g}' for b in absent)}: quote the bounds"
    unstated = [text for text in (level_text(v) for v in levels or []) if not _states(flat, text)]
    if unstated:
        return f"this quote does not state the levels {', '.join(unstated)}: quote them"
    return None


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


_SENTENCE_END = re.compile(r"[.;!?](?=\s|$)")


def _sentence_of(flat_quote: str, position: int) -> tuple[int, int]:
    """The start and end of the sentence of the quote that holds ``position``. A full stop inside a
    number (``0.5``) does not end one."""
    ends = [m.end() for m in _SENTENCE_END.finditer(flat_quote)]
    start = max((e for e in ends if e <= position), default=0)
    return start, min((e for e in ends if e > position), default=len(flat_quote))


def _part_about(ws: Workspace, flat_quote: str, column: str) -> str:
    """The parts of a quote that speak of ``column``: from each mention of its name or own label
    up to the next mention of another column. A mention inside its own name or label is its own.
    A mention in a sentence that names another column too has no part: such a sentence does not
    say which column its numbers belong to ("Bonus, unlike Pay, ranges from 5 to 50")."""
    own = _column_mentions(ws, flat_quote, column)
    names = [v["name"] for v in (ws.get("data_card") or {}).get("variables", [])]
    others = [
        span
        for name in names
        if name != column
        for span in _column_mentions(ws, flat_quote, name)
        if not any(span[0] < own_end and own_start < span[1] for own_start, own_end in own)
    ]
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
    to the researcher; it confirms nothing."""
    if _is_own_label(ws, column, quote):
        evidence = ClaimEvidence(quote=quote.strip(), locator=f"variable label of {column}")
        return {"source": "file", "evidence": evidence.model_dump(mode="json")}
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
