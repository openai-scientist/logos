"""Intake: the raw file as a typed table, with nothing lost and nothing read into it.

Each column gets an inferred type (``integer``, ``float``, ``datetime``, ``categorical``,
``text``, ``logical``) and a storage form (``int``, ``float``, ``float_plain`` or ``text``). A
column of a text file is stored as numbers when most of its filled cells, written back the way
the column writes its numbers, give their own text again. A cell that does not, or that is no
number at all (``"007"`` read as 7, ``"1,5"``, ``"N/A"``), keeps its text in the exception ledger
with its row, column and reason; its typed cell is empty and marked unreadable, never counted
as missing. A missing code the file itself declares (SPSS, Stata) keeps its value and is marked
as coded missing.

An Intake exists only when the typed table and the ledger give back every cell of the raw file:
``mismatches`` counts the cells that do not. The inferred type is a proposal; changing it is a step
of the data Workspace.
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

from logos_data.params import Params
from logos_dataset.layers import (
    _INT64_DIGITS,
    _INTEGER,
    Readable,
    _cell_text,
    _float_text,
    _same,
    frame_sha256,
)
from logos_dataset.rebuild import readable_from_bytes

CellState = Literal["value", "missing", "unreadable", "coded_missing"]
#: Why a cell went to the ledger: it is no number, or it is one that writes back differently.
NOT_A_NUMBER = "not_a_number"
ROUND_TRIP_DIFFERS = "round_trip_differs"
_LOGICAL = frozenset({"true", "false", "yes", "no", "t", "f", "y", "n", "0", "1"})


class IntakeError(ValueError):
    """The typed table and its ledger do not give back the raw file."""


@dataclass
class Intake:
    """The typed table (``frame``), what each column is and how it writes back, the ledger of
    cells kept as text, and the declared missing codes of each column."""

    frame: pd.DataFrame
    types: dict[str, str]
    forms: dict[str, str]
    exceptions: list[dict[str, Any]] = field(default_factory=list)
    coded_missing: dict[str, list[str]] = field(default_factory=dict)
    reader: str = "text"

    def __post_init__(self) -> None:
        self._unreadable = {(int(e["row"]), str(e["column"])) for e in self.exceptions}

    @property
    def output_sha256(self) -> str:
        return frame_sha256(self.frame)

    def state(self, row: int, column: str) -> CellState:
        if (row, column) in self._unreadable:
            return "unreadable"
        value = self.frame[column].iloc[row]
        if _is_coded(value, self.coded_missing.get(column, [])):
            return "coded_missing"
        if value is None or value is pd.NA or (isinstance(value, float) and np.isnan(value)):
            return "missing"
        return "value"

    def missing(self, column: str) -> int:
        """Cells that are truly empty: an unreadable cell is not one."""
        empty = int(self.frame[column].isna().sum())
        return empty - sum(1 for _, c in self._unreadable if c == column)

    def texts(self) -> list[list[str]]:
        """Every cell written back as text: its typed value in its column's form, or the text the
        ledger kept for it."""
        kept = {(int(e["row"]), str(e["column"])): str(e["text"]) for e in self.exceptions}
        columns = [str(c) for c in self.frame.columns]
        values = [self.frame[c].tolist() for c in columns]
        out: list[list[str]] = []
        for i in range(len(self.frame)):
            row = []
            for j, name in enumerate(columns):
                text = kept.get((i, name))
                row.append(text if text is not None else _cell_text(values[j][i], self.forms[name]))
            out.append(row)
        return out

    # ---- storage: the table as parquet, the ledger beside it as JSON ---------------------------

    def table_bytes(self) -> bytes:
        buffer = io.BytesIO()
        self.frame.to_parquet(buffer, index=False)
        return buffer.getvalue()

    def ledger(self) -> dict[str, Any]:
        return {
            "reader": self.reader,
            "types": self.types,
            "forms": self.forms,
            "exceptions": self.exceptions,
            "coded_missing": self.coded_missing,
        }

    def ledger_bytes(self) -> bytes:
        return json.dumps(self.ledger(), ensure_ascii=False, sort_keys=True).encode("utf-8")

    @classmethod
    def load(cls, table: bytes, ledger: bytes) -> Intake:
        entry = json.loads(ledger)
        return cls(
            frame=pd.read_parquet(io.BytesIO(table)),
            types=entry["types"],
            forms=entry["forms"],
            exceptions=entry["exceptions"],
            coded_missing=entry["coded_missing"],
            reader=entry["reader"],
        )


def _is_coded(value: Any, codes: list[str]) -> bool:
    if not codes or value is None or value is pd.NA:
        return False
    if isinstance(value, float) and np.isnan(value):
        return False
    text = str(int(value)) if isinstance(value, float) and value.is_integer() else str(value)
    for code in codes:
        if ".." in code:
            lo, hi = code.split("..", 1)
            try:
                if float(lo) <= float(value) <= float(hi):
                    return True
            except (TypeError, ValueError):
                continue
        elif text == code:
            return True
    return False


# ---- typing a column of text cells --------------------------------------------------------------


def _as_int(cell: str) -> int | None:
    if (
        _INTEGER.fullmatch(cell)
        and len(cell.lstrip("-")) <= _INT64_DIGITS
        and str(int(cell)) == cell
    ):
        return int(cell)
    return None


def _as_float(cell: str, plain: bool) -> float | None:
    try:
        number = float(cell)
    except ValueError:
        return None
    if not np.isfinite(number) or _float_text(number, plain) != cell:
        return None
    return number


def _parses(cell: str) -> bool:
    try:
        return bool(np.isfinite(float(cell)))
    except ValueError:
        return False


def _form(present: list[str]) -> str:
    """The numeric form that gives back the most cells, when it gives back more than half of
    them; else ``text``."""
    if not present:
        return "text"
    counts = {
        "int": sum(_as_int(c) is not None for c in present),
        "float": sum(_as_float(c, False) is not None for c in present),
        "float_plain": sum(_as_float(c, True) is not None for c in present),
    }
    best = max(counts, key=lambda k: (counts[k], k == "int"))
    return best if counts[best] * 2 > len(present) else "text"


def _text_type(present: list[str], p: Params) -> str:
    if not present:
        return "text"
    if all(c.strip().lower() in _LOGICAL for c in present) and len({*present}) <= 2:
        return "logical"
    if pd.to_datetime(pd.Series(present), errors="coerce", format="ISO8601").notna().all():
        return "datetime"
    levels = len(set(present))
    if (
        levels <= p.intake_categorical_max_levels
        and levels <= p.intake_categorical_level_share * len(present)
    ):
        return "categorical"
    return "text"


def _numeric_type(series: pd.Series, p: Params) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "logical"
    if pd.api.types.is_integer_dtype(series):
        return "integer"
    if pd.api.types.is_float_dtype(series):
        return "float"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    return _text_type([str(v) for v in series.dropna().tolist()], p)


def _typed_text(readable: Readable, p: Params) -> Intake:
    names = [str(c) for c in readable.frame.columns]
    texts = readable.texts or []
    columns: dict[str, pd.Series] = {}
    types: dict[str, str] = {}
    forms: dict[str, str] = {}
    exceptions: list[dict[str, Any]] = []
    for j, name in enumerate(names):
        cells = [row[j] for row in texts]
        present = [c for c in cells if c != ""]
        form = _form(present)
        forms[name] = form
        if form == "text":
            types[name] = _text_type(present, p)
            columns[name] = pd.Series([c if c != "" else None for c in cells], dtype="string")
            continue
        types[name] = "integer" if form == "int" else "float"
        values: list[Any] = []
        for i, cell in enumerate(cells):
            value = None
            if cell != "":
                value = _as_int(cell) if form == "int" else _as_float(cell, form == "float_plain")
                if value is None:
                    reason = ROUND_TRIP_DIFFERS if _parses(cell) else NOT_A_NUMBER
                    exceptions.append({"row": i, "column": name, "text": cell, "reason": reason})
            values.append(value)
        if form == "int":
            columns[name] = pd.Series(values, dtype="Int64")
        else:
            columns[name] = pd.Series([np.nan if v is None else v for v in values], dtype="float64")
    frame = pd.DataFrame(columns, columns=names)
    return Intake(frame, types, forms, exceptions, {}, readable.reader)


def _typed_other(readable: Readable, p: Params) -> Intake:
    frame = readable.frame
    names = [str(c) for c in frame.columns]
    types = {name: _numeric_type(frame[name], p) for name in names}
    forms = {
        name: "int"
        if pd.api.types.is_integer_dtype(frame[name])
        else "float"
        if pd.api.types.is_float_dtype(frame[name])
        else "text"
        for name in names
    }
    coded = {str(k): list(v) for k, v in readable.declared_missing.items() if v}
    return Intake(frame, types, forms, [], coded, readable.reader)


def _normalised(intake: Intake) -> Intake:
    """The table as it reads back from parquet, so its hash is the one a reader gets."""
    intake.frame = pd.read_parquet(io.BytesIO(intake.table_bytes()))
    return intake


def mismatches(intake: Intake, readable: Readable) -> int:
    """Cells of the raw file the Intake does not give back. For a text file every cell is compared
    as text; for any other file the typed cells are compared with the table as read."""
    if [str(c) for c in intake.frame.columns] != [str(c) for c in readable.frame.columns]:
        return max(readable.frame.size, 1)
    if len(intake.frame) != len(readable.frame):
        return max(readable.frame.size, 1)
    if readable.texts is not None:
        rebuilt = intake.texts()
        return sum(
            1
            for got, want in zip(rebuilt, readable.texts, strict=True)
            for a, b in zip(got, want, strict=True)
            if a != b
        )
    return sum(
        int((~_same(intake.frame[c], readable.frame[c])).sum()) for c in readable.frame.columns
    )


def build_intake(
    data: bytes,
    file_name: str,
    *,
    p: Params | None = None,
    header: bool | None = None,
    sheet: str | None = None,
) -> Intake:
    """The Intake of a raw file; ``IntakeError`` when it does not give back every cell. A text
    column is categorical within the limits of ``p``. ``header``: whether a text file's first row
    names its columns (None guesses); ``sheet``: the sheet of a workbook (None: the first). The
    same values must be given to build it again."""
    p = p or Params()
    readable = readable_from_bytes(data, file_name, header, sheet)
    typed = _typed_text(readable, p) if readable.texts is not None else _typed_other(readable, p)
    intake = _normalised(typed)
    bad = mismatches(intake, readable)
    if bad:
        raise IntakeError(f"the Intake does not give back {bad} cells of the raw file")
    return intake


def reconstructs(intake: Intake, data: bytes, file_name: str, header: bool | None = None) -> bool:
    """Whether a stored Intake still gives back every cell of its raw file, read with the header
    it was built with."""
    return mismatches(intake, readable_from_bytes(data, file_name, header)) == 0
