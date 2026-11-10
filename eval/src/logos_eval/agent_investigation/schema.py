"""The public questionnaire of the Stack Overflow 2025 survey: the document the answers come from.

``schema.csv`` lists every question with its wording and answer type. The file is downloaded on
demand into a directory outside the repository and checked against a SHA-256 hash, so every run
compares against the same bytes. A task answer must quote this document: ``quoted`` checks that.
"""

from __future__ import annotations

import csv
import hashlib
import re
from pathlib import Path
from typing import NamedTuple

import httpx

URL = "https://github.com/StackExchange/Survey/raw/refs/heads/main/packages/archive/2025/schema.csv"
SHA256 = "1d24951e04eab46c6f9fecef6ce8e6b32a0a14a3f0eecdcf62f70833a74b3ff8"
FILENAME = "so2025_schema.csv"

_TAG = re.compile(r"<[^>]+>")
_SPACE = re.compile(r"\s+")


class Row(NamedTuple):
    qid: str
    qname: str
    question: str
    type: str
    sub: str | None


def plain(text: str) -> str:
    """The text without HTML tags, entities of quotes and runs of spaces: what a quote matches."""
    text = _TAG.sub("", text).replace("&quot;", '"').replace("&amp;", "&")
    return _SPACE.sub(" ", text).strip()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(dest: Path) -> Path:
    """Return the pinned questionnaire in ``dest``, downloading it when missing."""
    path = dest / FILENAME
    if not path.exists():
        dest.mkdir(parents=True, exist_ok=True)
        response = httpx.get(URL, follow_redirects=True, timeout=120)
        response.raise_for_status()
        path.write_bytes(response.content)
    return path


def load(path: Path, sha256: str | None = SHA256) -> dict[str, Row]:
    """The questions by column name. ``sha256`` is the digest the file must have (None: unchecked,
    for a test that writes a small file of its own)."""
    if sha256 is not None and _sha256(path) != sha256:
        raise ValueError(f"{path.name}: hash mismatch: expected {sha256}, got {_sha256(path)}")
    rows: dict[str, Row] = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for raw in csv.DictReader(handle):
            sub = raw["sub"]
            row = Row(
                raw["qid"], raw["qname"], plain(raw["question"]), raw["type"],
                None if sub in ("", "NA") else plain(sub),
            )  # fmt: skip
            rows[row.qname] = row
    return rows


def quoted(rows: dict[str, Row], column: str, quote: str) -> bool:
    """True when ``quote`` is a sentence of the wording of ``column`` (or of its item)."""
    row = rows.get(column)
    if row is None:
        return False
    wording = row.question + (f" {row.sub}" if row.sub else "")
    return plain(quote) in wording
