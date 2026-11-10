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
    flat = _flat(quote)
    held = _numbers_in(flat)
    if absent := [b for b in (low, high) if b is not None and abs(float(b)) not in held]:
        return f"this quote does not state {', '.join(f'{b:g}' for b in absent)}: quote the bounds"
    unstated = [
        text
        for text in (level_text(v) for v in levels or [])
        if not re.search(rf"(?<!\w){re.escape(_flat(text))}(?!\w)", flat)
    ]
    if unstated:
        return f"this quote does not state the levels {', '.join(unstated)}: quote them"
    return None


def evidence_of(ws: Workspace, quote: str) -> dict[str, Any]:
    """The evidence of a quote that passed ``quote_refusal``: the locator is written by code."""
    found = _found_in(ws, quote)
    if found is None:
        raise ValueError("evidence of a quote that is not in the documentation")
    document, page = found
    pages = document["text"].count(PAGE_BREAK) + 1
    locator = f"{document['filename']}, page {page}" if pages > 1 else document["filename"]
    return ClaimEvidence(quote=quote.strip(), locator=locator).model_dump(mode="json")
