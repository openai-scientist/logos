"""The first rows of a stored dataset version, with personal data masked when the project asks.

What the detector finds, and nothing more is promised:

- a cell holding an email address (`email` detector);
- a cell holding a phone number: 9 to 15 digits, optionally starting with +, written with
  spaces, dots, dashes or brackets (`phone` detector);
- every cell of a column whose header names a person (`name`, `full_name`, `first_name`,
  `last_name`, `ho_ten`, ...) or a personal identifier (`ssn`, `passport`, `cccd`, `cmnd`,
  `national_id`, `student_id`, `patient_id`, `user_id`, ...) (`name_column`, `id_column`).

Names and identifiers written in a column with some other header are not detected.
"""

import asyncio
import csv
import io
import math
import re
import shutil
import tempfile
import zipfile
from contextlib import aclosing
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pyreadstat
from logos_contract.delimited import delimiter_of
from logos_dataset.layers import column_names, encoding_of, read_arff

from management.core.errors import APIError
from management.datasets.table_inspection import (
    MAX_ZIP_MEMBER_BYTES,
    extension_of,
    zip_data_member,
)
from management.infra.file_store import FileStore

REDACTED = "[REDACTED]"
# Bytes read from the start of the file at most, whatever `limit` asks for.
PREVIEW_MAX_BYTES = 1024 * 1024

_EMAIL = re.compile(r"[^\s@,;<>]+@[^\s@,;<>]+\.[A-Za-z]{2,}")
_PHONE = re.compile(r"\+?[\d\s().-]{9,24}")
#: a measurement written with its decimals (23.7185714285714) has as many digits as a phone number
_DECIMAL = re.compile(r"[+-]?(?:0|[1-9]\d*)\.\d+")
_NAME_TOKENS = frozenset({"name", "fullname", "firstname", "lastname", "surname", "hoten"})
_ID_TOKENS = frozenset({"ssn", "passport", "cccd", "cmnd", "nationalid", "taxid"})
# `<who>_id` names a person; a bare `id` or `run_id` does not.
_PERSON_TOKENS = frozenset(
    {"student", "patient", "user", "customer", "employee", "person", "member", "citizen"}
)


@dataclass(frozen=True, slots=True)
class Preview:
    columns: list[str]
    rows: list[list[str]]
    masked_cells: int


def _tokens(header: str) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9]+", header.lower()) if t]


def guess_personal_column(header: str) -> bool:
    tokens = _tokens(header)
    joined = "".join(tokens)
    if joined in _NAME_TOKENS or "name" in tokens or joined in _ID_TOKENS:
        return True
    if set(tokens) & _ID_TOKENS:
        return True
    return len(tokens) >= 2 and tokens[-1] == "id" and tokens[-2] in _PERSON_TOKENS


def _personal_value(value: str) -> bool:
    text = value.strip()
    if _EMAIL.search(text):
        return True
    if _PHONE.fullmatch(text) and not _DECIMAL.fullmatch(text):
        return 9 <= sum(ch.isdigit() for ch in text) <= 15
    return False


#: The first rows read for values that look personal, as the preview reads them.
PERSONAL_SCAN_ROWS = 500


def personal_values(columns: list[str], rows: list[list[str]]) -> list[str]:
    """The columns where some cell reads as personal (an email, a phone number)."""
    return [
        name
        for j, name in enumerate(columns)
        if any(j < len(row) and _personal_value(row[j]) for row in rows)
    ]


def is_masked_value(name: str, value: str, decided: dict[str, bool]) -> bool:
    """Use the same explicit decisions and detectors for previews and aggregates."""
    personal = decided.get(name, guess_personal_column(name))
    cleared = name in decided and not decided[name]
    return bool(value) and (personal or (not cleared and _personal_value(value)))


def mask(
    columns: list[str], rows: list[list[str]], decided: dict[str, bool] | None = None
) -> Preview:
    """Hide personal data. A column somebody decided on follows that decision for every cell;
    any other column is judged from its header and its cells."""
    decided = decided or {}
    masked = 0
    out: list[list[str]] = []
    for row in rows:
        cells = []
        for index, value in enumerate(row):
            if is_masked_value(columns[index], value, decided):
                cells.append(REDACTED)
                masked += 1
            else:
                cells.append(value)
        out.append(cells)
    return Preview(columns, out, masked)


async def read_rows(store: FileStore, key: str, limit: int) -> tuple[list[str], list[list[str]]]:
    """The header and up to `limit` rows. Text files are read from no more than
    PREVIEW_MAX_BYTES. SPSS and Stata files (also inside a zip) are copied to a temporary file
    off the event loop and read for `limit` rows only."""
    extension = extension_of(key)
    if extension in (".csv", ".tsv"):
        buffer, complete = await _head(store, key)
        return _text_rows(buffer, complete, extension, limit)
    with tempfile.TemporaryDirectory(prefix="logos-preview-") as folder:
        path = Path(folder) / f"data{extension}"
        with path.open("wb") as target:
            async with aclosing(store.open(key)) as chunks:
                async for chunk in chunks:
                    await asyncio.to_thread(target.write, chunk)
        return await asyncio.to_thread(_file_rows, path, extension, limit)


def table_rows(table: bytes, limit: int) -> tuple[list[str], list[list[str]]]:
    """The columns and first rows of a table the Platform built (parquet), as text cells."""
    frame = pd.read_parquet(io.BytesIO(table)).head(limit).astype(object)
    rows = [
        ["" if pd.isna(v) else _cell(v) for v in row]
        for row in frame.itertuples(index=False, name=None)
    ]
    return [str(name) for name in frame.columns], rows


async def _head(store: FileStore, key: str) -> tuple[bytes, bool]:
    buffer = bytearray()
    async with aclosing(store.open(key)) as chunks:
        async for chunk in chunks:
            buffer += chunk
            if len(buffer) >= PREVIEW_MAX_BYTES:
                return bytes(buffer), False
    return bytes(buffer), True


def _text_rows(
    buffer: bytes, complete: bool, extension: str, limit: int
) -> tuple[list[str], list[list[str]]]:
    if not complete:
        # Cut at a line end so no character is split; the last row may still be partial.
        buffer = buffer[: buffer.rfind(b"\n") + 1]
    text = buffer.decode(encoding_of(buffer), errors="replace")
    delimiter = delimiter_of(text.partition("\n")[0], f"data{extension}")
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    header = next(reader, [])
    rows = list(reader)
    if not complete and rows:
        rows.pop()
    # an empty line between two rows is an empty row, as the engine counts it; the last are none
    while rows and not rows[-1]:
        rows.pop()
    rows = rows[:limit]
    # named as the version names them: a missing or repeated name has its positional one, and
    # so has a column that only some rows reach
    width = max(len(header), *(len(row) for row in rows), 0)
    return column_names([name.strip() for name in header], width)[0], [
        row + [""] * (width - len(row)) for row in rows
    ]


def _cell(value: object) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _statistical_rows(path: Path, extension: str, limit: int) -> tuple[list[str], list[list[str]]]:
    reader = pyreadstat.read_dta if extension == ".dta" else pyreadstat.read_sav
    frame, meta = reader(str(path), row_limit=limit)
    rows = [[_cell(v) for v in row] for row in frame.itertuples(index=False, name=None)]
    return [str(name) for name in meta.column_names], rows


def _file_rows(path: Path, extension: str, limit: int) -> tuple[list[str], list[list[str]]]:
    if extension == ".arff":
        frame = read_arff(path.read_bytes()).frame.head(limit)
        rows = [[_cell(v) for v in row] for row in frame.itertuples(index=False)]
        return list(frame.columns), rows
    if extension == ".xlsx":
        from management.datasets.package import workbook_rows

        return workbook_rows(path.read_bytes(), limit)
    if extension != ".zip":
        return _statistical_rows(path, extension, limit)
    with zipfile.ZipFile(path) as archive:
        # The data member, chosen as at upload.
        data = zip_data_member(archive.infolist())
        if data is None:
            raise APIError(422, "INVALID_DATASET", "The zip file has no data file")
        inner = extension_of(data.filename)
        if data.file_size > MAX_ZIP_MEMBER_BYTES:
            raise _too_large()
        with archive.open(data) as member:
            if inner in (".csv", ".tsv"):
                buffer = member.read(PREVIEW_MAX_BYTES + 1)
                complete = len(buffer) <= PREVIEW_MAX_BYTES
                return _text_rows(buffer[:PREVIEW_MAX_BYTES], complete, inner, limit)
            target = path.with_name(f"member{inner}")
            with target.open("wb") as out:
                # The size in the header can lie: stop at the cap while copying.
                shutil.copyfileobj(_Capped(member, MAX_ZIP_MEMBER_BYTES), out)
    return _file_rows(target, inner, limit)


def _too_large() -> APIError:
    return APIError(413, "DATASET_TOO_LARGE", "The data file in this zip is too large to preview")


class _Capped:
    """Reads from `source` and raises when more than `limit` bytes have come out."""

    def __init__(self, source, limit: int) -> None:
        self._source, self._left = source, limit

    def read(self, size: int = -1) -> bytes:
        chunk = self._source.read(size if size > 0 else 1024 * 1024)
        self._left -= len(chunk)
        if self._left < 0:
            raise _too_large()
        return chunk
