"""The sealed real tables of the dataset bench: where each file comes from and its licence.

Two sets, each with one software engineering, one AI and one machine learning table. The manifest
in this repository holds only what re-downloading and checking a file needs: URL, SHA-256,
licence, documents, table and column names. The raw files and the answers written from the
documentation stay outside the repository, and the path to the answers is always an argument.

An answer states only what a document says: meaning, type, unit, missing codes, valid values, skip
logic, and a temporal tier only with the sentence that gives it.

This module checks bytes and reads header records. It never reads a data row.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import re
import zipfile
from pathlib import Path
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, model_validator

from logos_eval.so_survey import SOURCES

MANIFEST = Path(__file__).resolve().parents[3] / "fixtures" / "dataset_holdout" / "manifest.json"
OPEN_LICENCES = frozenset({"ODbL-1.0", "CC-BY-4.0", "CC-BY-SA-4.0"})

_SET_NAMES = {"A", "B"}
_DOMAINS = ["AI", "ML", "SE"]
_SHA256 = re.compile(r"[0-9a-f]{64}")
_SO_ARCHIVE_YEAR = re.compile(r"StackExchange/Survey/.*/archive/(\d{4})/")
_GZIP_MAGIC = b"\x1f\x8b"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Answer(_Model):
    column: str
    meaning: str | None
    type: Literal[
        "text", "numeric", "categorical", "ordinal", "multi_select", "date", "url", "boolean"
    ] | None  # fmt: skip
    unit: str | None
    missing_codes: list[str] | None
    valid_values: list[str] | None
    valid_range: tuple[float, float] | None
    skip_logic: str | None
    tier: str | None
    tier_quote: str | None
    source: str | None
    locator: str | None
    note: str | None

    @model_validator(mode="after")
    def _documented(self) -> Answer:
        if self.tier is not None and not self.tier_quote:
            raise ValueError(f"{self.column}: a tier needs the document sentence that gives it")
        stated = (
            self.meaning, self.type, self.unit, self.missing_codes, self.valid_values,
            self.valid_range, self.skip_logic, self.tier,
        )  # fmt: skip
        if any(field is not None for field in stated) and not (self.source and self.locator):
            raise ValueError(f"{self.column}: an answer needs its document and locator")
        return self


class Licence(_Model):
    spdx: str
    statement: str
    statement_url: str
    attribution: str
    limit: str | None

    @model_validator(mode="after")
    def _open(self) -> Licence:
        if self.spdx not in OPEN_LICENCES:
            raise ValueError(f"licence {self.spdx} is not an open licence")
        return self


class Document(_Model):
    id: str
    path: str
    url: str
    sha256: str
    archive_member: str | None = None


class Table(_Model):
    key: str
    domain: Literal["SE", "AI", "ML"]
    title: str
    licence: Licence
    url: str
    path: str
    archive_member: str | None
    sha256: str
    header_rows: Literal[1, 2]
    documents: list[Document]
    columns: list[str]

    @model_validator(mode="after")
    def _well_formed(self) -> Table:
        for digest in (self.sha256, *(doc.sha256 for doc in self.documents)):
            if not _SHA256.fullmatch(digest):
                raise ValueError(f"{self.key}: {digest} is not a SHA-256 digest")
        if len(self.columns) != len(set(self.columns)):
            raise ValueError(f"{self.key}: a column is listed twice")
        return self


class Manifest(_Model):
    schema_: str | None = None
    sealed_note: str
    sets: dict[str, list[Table]]

    @model_validator(mode="after")
    def _two_independent_sets(self) -> Manifest:
        if set(self.sets) != _SET_NAMES:
            raise ValueError(f"the manifest needs the sets {sorted(_SET_NAMES)}")
        tables = [table for members in self.sets.values() for table in members]
        for name, members in self.sets.items():
            if sorted(table.domain for table in members) != _DOMAINS:
                raise ValueError(f"set {name} needs one table of each domain {_DOMAINS}")
        for values in ([table.key for table in tables], [table.sha256 for table in tables]):
            if len(values) != len(set(values)):
                raise ValueError("a table appears twice across the sets")
        for table in tables:
            year = _SO_ARCHIVE_YEAR.search(table.url)
            if year and year.group(1) in SOURCES:
                raise ValueError(f"{table.key}: the {year.group(1)} survey is already used here")
        return self


def load_manifest(path: Path = MANIFEST) -> Manifest:
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["schema_"] = raw.pop("schema", None)
    return Manifest.model_validate(raw)


class AnswerKey(_Model):
    schema_: str | None = None
    tables: dict[str, list[Answer]]


def load_answers(path: Path, manifest: Manifest) -> dict[str, list[Answer]]:
    """The answers at ``path``, checked against the manifest: one per column of every table."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["schema_"] = raw.pop("schema", None)
    answers = AnswerKey.model_validate(raw).tables
    tables = {table.key: table for members in manifest.sets.values() for table in members}
    if set(answers) != set(tables):
        raise ValueError("the answers must cover exactly the tables of the manifest")
    for key, rows in answers.items():
        if [row.column for row in rows] != tables[key].columns:
            raise ValueError(f"{key}: the answers must cover exactly the columns of the manifest")
        documents = {doc.id for doc in tables[key].documents}
        for row in rows:
            if row.source is not None and row.source not in documents:
                raise ValueError(f"{key}.{row.column}: unknown document {row.source}")
    return answers


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, dest: Path) -> None:
    with httpx.stream("GET", url, follow_redirects=True, timeout=300) as response:
        response.raise_for_status()
        with dest.open("wb") as handle:
            for chunk in response.iter_raw():
                handle.write(chunk)


def _unpack(part: Path, target: Path, member: str | None) -> None:
    if member is not None:
        with zipfile.ZipFile(part) as archive:
            target.write_bytes(archive.read(member))
        part.unlink()
    elif part.open("rb").read(2) == _GZIP_MAGIC:
        with gzip.open(part) as source:
            target.write_bytes(source.read())
        part.unlink()
    else:
        part.replace(target)


def fetch(table: Table, root: Path) -> Path:
    """Return the table's pinned file under ``root``, downloading it when missing.

    The file is checked by hash only. Web archive captures arrive compressed and Kaggle files
    inside an archive, so the hash is over the plain file."""
    target = root / table.path
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(target.name + ".part")
        _download(table.url, part)
        _unpack(part, target, table.archive_member)
    actual = sha256_of(target)
    if actual != table.sha256:
        raise ValueError(f"{table.key}: hash mismatch: expected {table.sha256}, got {actual}")
    return target


def read_header(path: Path, rows: int = 1) -> list[list[str]]:
    """Return the first ``rows`` CSV records and stop there: no data row is read into a result."""
    with path.open(encoding="utf-8-sig", errors="replace", newline="") as handle:
        reader = csv.reader(handle)
        return [next(reader) for _ in range(rows)]
