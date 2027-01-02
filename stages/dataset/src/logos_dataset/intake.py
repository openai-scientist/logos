"""Intake: the raw file as a typed table, with nothing lost and nothing read into it.

Each column gets an inferred type (``integer``, ``float``, ``datetime``, ``categorical``,
``text``, ``logical``) and a storage form (``int``, ``float``, ``float_plain`` or ``text``). A
column of a text file is stored as numbers only when every filled cell but the missing words
(``MISSING_TOKENS``) is one; a grade ``"A+"``, a bound ``"<5"`` or a slip keeps the whole column
as text, for someone to decide. A cell that is a number written another way (``"007"``,
``"0.30"`` in a column that writes ``0.3``) keeps its number in the typed table and its text in
the exception ledger with its row, column and reason (``value_kept``), so checks and analyses read
it and the raw file still comes back whole; two codes that would become one number (``"007"`` and
``"7"``) keep the column as text. A column that writes its decimals with a comma
(``"12,5"``, as files separated by ``;`` do) is read the same way when it reads as numbers only so.
A column whose commas all read as thousands (``"1,500"``), or that also has a decimal point, stays
text; so does one whose dots all may (``"51.082"``) in a file where no other column settles that a
dot is its decimal point (``"12.5"``): real measures so written wait for a cast. A missing code the
file itself declares (SPSS, Stata) keeps its value and is marked as coded missing. An Intake
recorded earlier is built again the way it was read then (``ReadAs``): some left empty the cells
that were no number.

An Intake exists only when the typed table and the ledger give back every cell of the raw file:
``mismatches`` counts the cells that do not. The inferred type is a proposal; changing it is a step
of the data Workspace.
"""

from __future__ import annotations

import io
import math
import re
from collections import Counter
from collections.abc import Collection, Iterator
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

from logos_data.masks import MISSING_TOKENS
from logos_data.params import Params
from logos_dataset.layers import (
    _INT64_DIGITS,
    _INTEGER,
    Readable,
    _float_text,
    _same,
    column_texts,
    frame_sha256,
)
from logos_dataset.rebuild import readable_from_bytes

CellState = Literal["value", "missing", "unreadable", "coded_missing"]
#: Why a cell went to the ledger: it is no number, or it is one that writes back differently.
NOT_A_NUMBER = "not_a_number"
ROUND_TRIP_DIFFERS = "round_trip_differs"
#: A number written with a decimal comma, and one whose comma may as well separate thousands.
#: A cell written as an amount: a decimal point or a signed exponent ("5.00E-01"), never "1E10",
#: which a code may be.
_AMOUNT = re.compile(r"[+-]?\d*\.\d+(?:[eE][+-]?\d+)?|[+-]?\d+[eE][+-]\d+")
_PADDED = re.compile(r"0\d+")
_COMMA_DECIMAL = re.compile(r"[+-]?\d*,\d+")
_THOUSANDS = re.compile(r"[+-]?[1-9]\d{0,2},\d{3}")
#: a whole number under 1000, or one that may have its thousands grouped with a dot ("51.082")
_DOT_GROUPS = re.compile(r"[+-]?(?:\d{1,3}|[1-9]\d{0,2}(?:\.\d{3})+)")
#: The largest whole number every float below it holds exactly.
_FLOAT_EXACT = 2**53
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
        self._unreadable = {
            (int(e["row"]), str(e["column"])) for e in self.exceptions if not e.get("value_kept")
        }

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
        return [list(row) for row in zip(*self.text_columns(), strict=True)]

    def text_columns(self) -> Iterator[list[str]]:
        """``texts`` column by column, one at a time: every cell of a large table at once is
        several times the table."""
        kept: dict[str, dict[int, str]] = {}
        for e in self.exceptions:
            kept.setdefault(str(e["column"]), {})[int(e["row"])] = str(e["text"])
        for name in map(str, self.frame.columns):
            cells = column_texts(self.frame[name], self.forms[name])
            for row, text in kept.get(name, {}).items():
                cells[row] = text
            yield cells

    # ---- storage: the table as parquet, the ledger beside it as JSON ---------------------------

    def table_bytes(self) -> bytes:
        buffer = io.BytesIO()
        self.frame.to_parquet(buffer, index=False)
        return buffer.getvalue()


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


def _number(cell: str, form: str) -> int | float | None:
    """The number a cell writes another way, when the column's storage can hold it."""
    try:
        number = float(cell)
    except ValueError:
        return None
    if not np.isfinite(number):
        return None
    if form != "int":
        return number
    try:
        whole = int(cell)  # exact for long integers ("007", "+5")
    except ValueError:
        whole = int(number) if number.is_integer() else None
    return whole if whole is not None and -(2**63) <= whole < 2**63 else None


def _parses(cell: str) -> bool:
    try:
        return bool(np.isfinite(float(cell)))
    except ValueError:
        return False


def _decimal_comma(present: Collection[str]) -> bool:
    """Whether a column writes its decimals with a comma: some cells do, none has a decimal point,
    and not every one could be a thousands separator."""
    commas = [c for c in present if _COMMA_DECIMAL.fullmatch(c)]
    return (
        bool(commas)
        and not any("." in c for c in present)
        and not all(_THOUSANDS.fullmatch(c) for c in commas)
    )


def _may_group(cells: Collection[str], typed: bool) -> bool | None:
    """Whether each dot of a column of numbers could be a thousands separator ("51.082", "850"):
    False at the first cell that settles that its dots are decimal points ("12.5", "0.379"), None
    when no cell has a dot or one is no number. ``typed``: all are known to be numbers."""
    dotted = False
    for cell in cells:
        if _DOT_GROUPS.fullmatch(cell):
            dotted = dotted or "." in cell
        elif cell == "" or cell in MISSING_TOKENS:
            continue
        elif not typed and not all(
            _parses(c) or _DOT_GROUPS.fullmatch(c) for c in {*cells} - {"", *MISSING_TOKENS}
        ):
            return None
        elif "." in cell:
            return False
        else:
            typed = True
    return dotted or None


def _either_number(readable: Readable) -> frozenset[int]:
    """The columns whose cells are each one of two numbers, 51.082 or 51082: none when another
    column of the file settles that it writes its decimals with a point. Measures all with three
    decimals and none under 1, alone in their file, are among them until someone says which."""
    formats = readable.options.get("formats") or {}
    either = set()
    for j, name in enumerate(map(str, readable.frame.columns)):
        form = formats.get(name, "text")
        if form == "int" or not readable.texts:  # whole numbers have no dot
            continue
        said = _may_group(readable.texts.column(j), form != "text")
        if said is False:
            return frozenset()
        if said:
            either.add(j)
    return frozenset(either)


def _all_amounts(present: Collection[str]) -> bool:
    """Whether every cell but the missing words is a number and some are written as amounts
    ("36.5", "5.00E-01"): numbers however they are padded and however many cells are missing. Whole
    numbers alone may be codes, and so may a number written with a leading zero."""
    cells = [c for c in present if c.strip() not in MISSING_TOKENS]
    return (
        any(_AMOUNT.fullmatch(c) for c in cells)
        and all(_parses(c) and not _PADDED.match(c) for c in cells)
        and not _beyond_float(cells)
    )


def _holding(present: Collection[str], form: str) -> str:
    """``form`` when it holds the number of every cell but the missing words, floats for whole
    numbers with some decimals among them; else ``text``: no cell is emptied by the reading."""
    cells = [c for c in present if c.strip() not in MISSING_TOKENS]
    if not all(_parses(c) for c in cells):
        return "text"
    if form != "int" or all(_number(c, "int") is not None for c in cells):
        return form
    return "text" if any(abs(float(c)) > _FLOAT_EXACT for c in cells) else "float_plain"


def _zero_padded(present: Collection[str], read: ReadAs) -> bool:
    """Whether a column's whole numbers are codes written with leading zeros: all of one width
    ("00779", "20500"), or, read by ``one_reading``, two of them one number ("007", "7")."""
    whole = {c for c in present if c.isascii() and c.isdigit()}
    if not any(_PADDED.fullmatch(c) for c in whole):
        return False
    merged = read.one_reading and len({c.lstrip("0") for c in whole}) < len(whole)
    return merged or len({len(c) for c in whole}) == 1


def _form(present: Counter[str], read: ReadAs) -> str:
    """The numeric form that gives back the most cells, when it gives back more than half of
    them, or, read ``by_writing`` (``ReadAs``), when the cells are amounts (``_all_amounts``); else
    ``text``. Read so, the missing words are no part of the count, and a column of zero-padded
    codes is text. ``present``: each filled cell with how often it is there, so a cell
    written alike is read once."""
    if not present:
        return "text"
    counts = {"int": 0, "float": 0, "float_plain": 0}
    for cell, times in present.items():
        if _as_int(cell) is not None:
            counts["int"] += times
        try:
            number = float(cell)
        except ValueError:
            continue
        if not math.isfinite(number):
            continue
        if _float_text(number, False) == cell:
            counts["float"] += times
        if _float_text(number, True) == cell:
            counts["float_plain"] += times
    best = max(counts, key=lambda k: (counts[k], k == "int"))
    # a missing word says nothing of what the other cells are
    missing = sum(n for c, n in present.items() if read.by_writing and c.strip() in MISSING_TOKENS)
    if counts[best] * 2 > present.total() - missing:
        return "text" if read.by_writing and _zero_padded(present, read) else best
    if read.by_writing and _all_amounts(present):
        return "float" if counts["float"] >= counts["float_plain"] else "float_plain"
    return "text"


def _text_type(present: Counter[str], p: Params) -> str:
    if not present:
        return "text"
    levels = len(present)
    if levels <= 2 and all(c.strip().lower() in _LOGICAL for c in present):
        return "logical"
    if pd.to_datetime(pd.Series([*present]), errors="coerce", format="ISO8601").notna().all():
        return "datetime"
    if (
        levels <= p.intake_categorical_max_levels
        and levels <= p.intake_categorical_level_share * present.total()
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
    return _text_type(Counter(str(v) for v in series.dropna().tolist()), p)


def _beyond_float(present: Collection[str]) -> bool:
    """Whether a whole number among ``present`` is past what a float holds exactly."""
    return any((whole := _as_int(c)) is not None and abs(whole) > _FLOAT_EXACT for c in present)


def numbers_as_text(cells: pd.Series) -> bool:
    """Whether a text column holds numbers alone, which a cast keeps, none written with a leading
    zero as a code is: a word that is gone was all that made it text."""
    if cells.dtype != object and not pd.api.types.is_string_dtype(cells):
        return False
    present = {str(c).strip() for c in cells.dropna().tolist()} - {""}
    if not present or any(_PADDED.fullmatch(c) for c in present):
        return False
    numbers = pd.to_numeric(pd.Series([*present]), errors="coerce").astype("float64")
    return bool((numbers.abs() <= _FLOAT_EXACT).all())


def _typed_text(readable: Readable, p: Params, read_as: ReadAs) -> Intake:
    names = [str(c) for c in readable.frame.columns]
    columns: dict[str, pd.Series] = {}
    types: dict[str, str] = {}
    forms: dict[str, str] = {}
    exceptions: list[dict[str, Any]] = []
    comma_separated = readable.options.get("delimiter") == ","
    formats = readable.options.get("formats") or {}
    either = _either_number(readable) if read_as.one_reading else frozenset()
    for j, name in enumerate(names):
        if formats.get(name, "text") != "text" and j not in either:
            # the reader found every filled cell to give its own text back as a number of this
            # form: the column is typed, with nothing for the ledger
            forms[name] = formats[name]
            types[name] = "integer" if forms[name] == "int" else "float"
            columns[name] = readable.frame[name]
            continue
        cells = readable.texts.column(j) if readable.texts else []
        present = Counter(cells)
        present.pop("", None)
        form = "text" if j in either else _form(present, read_as)
        # a column that reads as numbers only with its commas as decimal points, or, in a file
        # not separated by ',', a column of whole numbers with some decimal commas ("48,5"),
        # which then holds floats: none may be thousands ("1,500") nor past a float's precision
        whole_with_commas = (
            form == "int"
            and read_as.int_decimal_comma
            and not comma_separated
            and not any(_THOUSANDS.fullmatch(c) for c in present)
            and not _beyond_float(present)
        )
        comma = (
            (form == "text" or whole_with_commas)
            and read_as.decimal_comma
            and _decimal_comma(present)
        )
        if comma:
            pointed: Counter[str] = Counter()
            for cell, times in present.items():
                pointed[cell.replace(",", ".")] += times
            form = _form(pointed, read_as)
            if form == "int":
                form = "float_plain"
        if form != "text" and read_as.every_cell:
            form = _holding(pointed if comma else present, form)
        forms[name] = form
        if form == "text":
            types[name] = _text_type(present, p)
            columns[name] = pd.Series([c if c != "" else None for c in cells], dtype="string")
            continue
        types[name] = "integer" if form == "int" else "float"
        read: dict[str, Any] = {"": None}
        apart: dict[str, str] = {}  # the cells that go to the ledger, each with why
        for cell in present:
            value = _as_int(cell) if form == "int" else _as_float(cell, form == "float_plain")
            if value is None:
                number = cell.replace(",", ".") if comma else cell
                value = _number(number, form)
                apart[cell] = ROUND_TRIP_DIFFERS if _parses(number) else NOT_A_NUMBER
            read[cell] = value
        values = [read[cell] for cell in cells]
        if apart:
            exceptions += [
                {"row": i, "column": name, "text": cell, "reason": apart[cell],
                 "value_kept": read[cell] is not None}
                for i, cell in enumerate(cells) if cell in apart
            ]  # fmt: skip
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
        bad = 0
        for j, got in enumerate(intake.text_columns()):
            want = readable.texts.column(j)
            if got != want:
                bad += sum(1 for a, b in zip(got, want, strict=True) if a != b)
        return bad
    return sum(
        int((~_same(intake.frame[c], readable.frame[c])).sum()) for c in readable.frame.columns
    )


@dataclass(kw_only=True)
class ReadAs:
    """How an Intake read its file, as ``build_intake`` takes it. One recorded before a way of
    reading was known did not read so, and is built again without it."""

    decimal_comma: bool = False  # decimal commas are numbers, not text
    int_decimal_comma: bool = False  # in a column of whole numbers too
    #: missing words are no part of the count, and zero-padded codes stay text
    by_writing: bool = False
    every_cell: bool = False  # a column with a cell that is no number is text, none is emptied
    one_reading: bool = False  # a cell that may be two numbers, or two codes one, is text

    @property
    def read_as(self) -> dict[str, bool]:
        return {k: getattr(self, k) for k in READ_AS}


READ_AS = tuple(ReadAs.__dataclass_fields__)


def build_intake(
    data: bytes,
    file_name: str,
    *,
    p: Params | None = None,
    header: bool | None = None,
    sheet: str | None = None,
    **read_as: bool,
) -> Intake:
    """The Intake of a raw file; ``IntakeError`` when it does not give back every cell. A text
    column is categorical within the limits of ``p``. ``header``: whether a text file's first row
    names its columns (None guesses); ``sheet``: the sheet of a workbook (None: the first). The
    same values must be given to build it again, ``read_as`` (``ReadAs``) among them: each way of
    reading is on unless it is given as False."""
    p = p or Params()
    readable = readable_from_bytes(data, file_name, header, sheet)
    typed = (
        _typed_text(readable, p, ReadAs(**(dict.fromkeys(READ_AS, True) | read_as)))
        if readable.texts is not None
        else _typed_other(readable, p)
    )
    intake = _normalised(typed)
    bad = mismatches(intake, readable)
    if bad:
        raise IntakeError(f"the Intake does not give back {bad} cells of the raw file")
    return intake
