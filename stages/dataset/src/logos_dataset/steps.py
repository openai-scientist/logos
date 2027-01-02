"""The cleaning steps of layer 2: the catalogue, how a step is applied, the rule that no step is
chosen by the outcome, and the row-locality test.

A step is applied to the table with the outcome taken out, so it cannot read it; the outcome's
cells follow their rows back. The one exception is a step of class ``outcome``, which changes only
the type or the codes of the outcome itself (``yes``/``no`` to 1/0), or empties the values it
cannot have (a price of -999). It reads nothing else, but the columns its ``where`` names: fixed
conditions on other columns that the person who knows the data states (a price above 20000 where
carat is at most 0.5), never computed from the outcome.

Row locality (from the spike): a step that belongs to layer 2 gives each row the same result
whatever rows come with it. The test applies the step to a table and to random halves of it and
compares every shared row by meaning: numbers within a tolerance, text without edge spaces, a
missing cell equal to a missing cell. The result is a signal, not a gate: a step that learns from
other rows (a mean fill, a standardisation, a frequency code) is labelled as learning from the
data, always waits for a person, and tells the design stage it should learn inside the fold. A
step of the catalogue that drops rows is measured by its effect on the rows instead; one written
as code is tested too, on the cells of the rows it keeps and on which rows it keeps.
Dropping copies depends on the other rows as well, by its nature: a row goes because another one
like it stays, and nothing is learnt from the rows. So a run that keeps one row for each value of a
column, or no two equal rows, passes as ``DROPS_COPIES``, which says it was not found local. How
such code picks the row it keeps is not tested.
The test is a probability: a step that learns but rarely changes a result can pass it (a mean fill
of five gaps in 45 thousand rows, none of them in the sample). So a kind the catalogue knows learns
from the data (``learns``) carries the label without the test; the test is the signal for the
other kinds.

A step the agent writes as code (kind ``code``) defines ``step(df) -> df`` and runs only in the
sandbox, through the runner the caller sets (``code_runner``); with none it is refused. The table
it gets has no outcome and its index is the row key (``ROW_KEY``, row positions): the rows it keeps
must keep their key, so its cells follow their rows back. One run applies it to the table and to
the halves of the row-locality test together. What a run returned is kept by the hash of the table
and of the code; ``fresh`` runs it again in the sandbox instead (a rebuild)."""

from __future__ import annotations

import hashlib
import json
import re
import threading
import unicodedata
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, time
from typing import Any

import numpy as np
import pandas as pd

from logos_data.harmonise import as_pointed, decimal_marks, number_in
from logos_data.masks import MISSING_TOKENS
from logos_data.objects import StepClass
from logos_dataset import structured_text
from logos_dataset.layers import frame_sha256
from logos_dataset.structured_text import map_once

LOCALITY_TRIALS = 5
LOCALITY_SAMPLE = 4000
RTOL = 1e-9
ATOL = 1e-12


class StepRefused(ValueError):
    """The step cannot be part of layer 2; ``reason`` names the rule."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


class OutcomeUsed(StepRefused):
    """The step reads the outcome or was chosen from it."""


#: The outcome a step is kept from: one column, or every column declared an outcome (the first is
#: the outcome the cleaning follows; each is hidden alike).
Outcomes = str | Sequence[str] | None


def protected_of(outcome: Outcomes) -> list[str]:
    """The columns of ``outcome``, in their order, each once."""
    if outcome is None:
        return []
    names = [outcome] if isinstance(outcome, str) else [str(o) for o in outcome]
    return list(dict.fromkeys(names))


# ---- cells --------------------------------------------------------------------------------------


def cell_key(value: Any) -> str | None:
    """A cell as the text a mapping or a code list compares: a whole number in its short form
    (``999`` for 999.0), other numbers as Python writes them, text without its edge spaces."""
    if value is None or value is pd.NA or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, bool | np.bool_):
        return str(bool(value))
    if isinstance(value, int | np.integer):
        return str(int(value))
    if isinstance(value, float | np.floating):
        number = float(value)
        return str(int(number)) if number.is_integer() else repr(number)
    return str(value).strip()


def _typed(values: list[Any], index: pd.Index) -> pd.Series:
    """A column from Python values: booleans, whole numbers (``Int64``), numbers (``float64``)
    or text (``string``), missing kept missing."""
    values = [None if v is pd.NA or (isinstance(v, float) and np.isnan(v)) else v for v in values]
    present = [v for v in values if v is not None]
    if present and all(isinstance(v, bool | np.bool_) for v in present):
        return pd.Series(values, index=index, dtype="boolean")
    if present and all(
        isinstance(v, int | np.integer) and not isinstance(v, bool) for v in present
    ):
        return pd.Series(values, index=index, dtype="Int64")
    if present and all(
        isinstance(v, int | float | np.integer | np.floating) and not isinstance(v, bool)
        for v in present
    ):
        return pd.Series([np.nan if v is None else float(v) for v in values], index=index)
    return pd.Series([None if v is None else str(v) for v in values], index=index, dtype="string")


def _numbers(series: pd.Series, decimal: str | None = None) -> pd.Series:
    """The cells as numbers, empty where they are none; ``decimal``: read as ``number_in`` does,
    with thousands grouped by the other mark."""
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        return series.astype("float64")
    if decimal is not None:
        read = map_once(series, lambda v: None if pd.isna(v) else number_in(str(v), decimal))
        return read.astype("float64")
    return pd.to_numeric(series.astype("string").str.strip(), errors="coerce").astype("float64")


# ---- the catalogue ------------------------------------------------------------------------------


#: Why a cell is missing: the kinds of missing value of the design (survey practice).
MISSING_REASONS = ("not_applicable", "no_answer", "not_measured", "invalid", "unknown")


def missing_flag(column: str, reason: str) -> str:
    """The column ``to_missing`` adds beside ``column``: true where a cell held the code."""
    return f"{column}__{reason}"


def flag_columns(columns: Iterable[Any]) -> set[str]:
    """The columns of a table that are flags ``to_missing`` wrote beside another of its columns."""
    names = {str(c) for c in columns}
    return {f"{c}__{r}" for c in names for r in MISSING_REASONS if f"{c}__{r}" in names}


def _kept_to(frame: pd.DataFrame, params: Mapping[str, Any]) -> np.ndarray:
    """The rows that meet every condition of ``where`` (``column`` with ``at_least``, ``at_most``
    or ``is``); every row without one. An empty cell meets none; one that is no number refuses a
    condition on numbers, or the rule would reach only part of the rows it names."""
    kept = np.ones(len(frame), dtype=bool)
    for one in params.get("where") or []:
        cells = frame[one["column"]]
        if one.get("is"):
            kept &= map_once(cells, cell_key).isin({cell_key(v) for v in one["is"]}).to_numpy()
        if one.get("at_least") is None and one.get("at_most") is None:
            continue
        numbers = _numbers(cells)
        if lost := not_numbers(frame, [one["column"]]):
            raise StepRefused(
                "condition_not_numbers",
                f"{sum(lost.values())} cells of {one['column']} are no number: cast it first",
            )
        if one.get("at_least") is not None:
            kept &= numbers.ge(one["at_least"]).to_numpy(dtype=bool, na_value=False)
        if one.get("at_most") is not None:
            kept &= numbers.le(one["at_most"]).to_numpy(dtype=bool, na_value=False)
    return kept


def _to_missing(frame: pd.DataFrame, columns: list[str], params: Mapping[str, Any]) -> pd.DataFrame:
    """Cells equal to the code in ``values`` become missing, for ``reason`` (one of
    ``MISSING_REASONS``). A flag beside each column (``missing_flag``) is true where the cell held
    the code, so no information is lost: the cell, its flag and the code give back layer 1. One
    number per step; the words a column writes for one reason ("N/A", "NULL") go in one, since the
    flag then says what each of them says. ``below`` and ``above``, for the outcome alone, empty
    the numbers beyond what it can be."""
    codes = {cell_key(v) for v in params.get("values") or []}
    out = frame.copy()
    for name in columns:
        hit = map_once(frame[name], cell_key).isin(codes).to_numpy()
        if "below" in params or "above" in params:
            numbers = pd.to_numeric(frame[name], errors="coerce")
            low, high = params.get("below", -np.inf), params.get("above", np.inf)
            beyond = numbers.lt(low) | numbers.gt(high)
            hit = hit | beyond.to_numpy(dtype=bool, na_value=False)
        hit = hit & _kept_to(frame, params)
        out[name] = frame[name].mask(hit)
        flag = missing_flag(name, params["reason"])
        flagged = pd.Series(hit, index=frame.index, dtype="boolean")
        if flag in frame.columns:  # a code found later for the same reason joins the flag
            if not pd.api.types.is_bool_dtype(frame[flag]):
                raise StepRefused("bad_flag", f"{flag} is a column of the data: rename it first")
            flagged |= frame[flag]
        out[flag] = flagged
    return out


def _flag_value(frame: pd.DataFrame, columns: list[str], params: Mapping[str, Any]) -> pd.DataFrame:
    """Cells equal to ``value`` mean something else than a number (999: never contacted): a new
    column ``flag`` says so, and the cell becomes missing (not applicable). ``to_missing`` does the
    same and states the reason: one or the other, never both."""
    (name,) = columns
    code = cell_key(params["value"])
    hit = map_once(frame[name], cell_key).eq(code).to_numpy()
    out = frame.copy()
    out[params["flag"]] = pd.Series(hit, index=frame.index, dtype="boolean")
    out[name] = frame[name].mask(hit)
    return out


def _map_values(frame: pd.DataFrame, columns: list[str], params: Mapping[str, Any]) -> pd.DataFrame:
    """Each cell found in ``mapping`` (by its text) becomes the mapped value; others stay."""
    mapping = {str(k): v for k, v in params["mapping"].items()}
    out = frame.copy()
    for name in columns:
        values = []
        for cell in frame[name].tolist():
            key = cell_key(cell)
            values.append(mapping.get(key, None if key is None else cell))
        out[name] = _typed(values, frame.index)
    return out


def _whole(cell: Any, decimal: str | None) -> int:
    """The whole number a cell writes, exact at any size, read as ``_numbers`` reads it."""
    text = re.sub(r"[^-+\d.eE]", "", as_pointed(str(cell).strip(), decimal or "."))
    digits = re.fullmatch(r"([-+]?\d+)(?:\.0*)?", text)
    return int(digits[1]) if digits else int(float(text))


def _cast(frame: pd.DataFrame, columns: list[str], params: Mapping[str, Any]) -> pd.DataFrame:
    """``to``: ``int``, ``float`` or ``text``; a cell that does not convert is refused.
    ``decimal``: the decimal mark of numbers written with grouped thousands ("1,879" under ".",
    "3.662,94" under ",")."""
    out = frame.copy()
    for name in columns:
        cells = frame[name]
        if params["to"] == "text":
            out[name] = _typed([cell_key(c) for c in cells.tolist()], frame.index)
            continue
        numbers = _numbers(cells, params.get("decimal"))
        lost = numbers.isna() & cells.notna()
        if lost.any():
            raise StepRefused(
                "cast_loses_cells", f"{int(lost.sum())} cells of {name} are no number"
            )
        if params["to"] == "int":
            if not (numbers.dropna() == np.round(numbers.dropna())).all():
                raise StepRefused("cast_loses_cells", f"{name} holds numbers that are not whole")
            # past 2^53 a float holds a neighbour of the number written: its digits are read
            if (numbers.abs() > 2**53).any():
                numbers = pd.Series(
                    [None if pd.isna(c) else _whole(c, params.get("decimal")) for c in cells],
                    index=frame.index, dtype="Int64",
                )  # fmt: skip
            out[name] = numbers.round().astype("Int64")
        else:
            out[name] = numbers
    return out


def _normalize_text(
    frame: pd.DataFrame, columns: list[str], params: Mapping[str, Any]
) -> pd.DataFrame:
    """Edge spaces removed, inner runs of spaces made one, and ``case`` (``lower``) applied."""
    out = frame.copy()
    for name in columns:
        text = frame[name].astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
        if params.get("case") == "lower":
            text = text.str.lower()
        out[name] = text.where(text != "")
    return out


def _convert_units(
    frame: pd.DataFrame, columns: list[str], params: Mapping[str, Any]
) -> pd.DataFrame:
    """Each number times ``factor`` (thousands to units, pounds to kilograms); with ``above`` or
    ``below``, only the numbers beyond that fixed bound (grams among kilograms: above 1000)."""
    out = frame.copy()
    for name in columns:
        numbers = _numbers(frame[name])
        if params.get("above") is None and params.get("below") is None:
            out[name] = numbers * float(params["factor"])
            continue
        hit = pd.Series(True, index=frame.index)
        if params.get("above") is not None:
            hit &= numbers > float(params["above"])
        if params.get("below") is not None:
            hit &= numbers < float(params["below"])
        # a bounded conversion changes only the numbers past the bound; every other cell stays
        out[name] = frame[name].astype(object).mask(hit, numbers * float(params["factor"]))
        out[name] = _typed(out[name].tolist(), frame.index)
    return out


def not_numbers(frame: pd.DataFrame, columns: list[str]) -> dict[str, int]:
    """The cells of each column that hold text no conversion of numbers reads."""
    lost = {
        c: int(
            (_numbers(frame[c]).isna() & frame[c].notna() & ~frame[c].isin(MISSING_TOKENS)).sum()
        )
        for c in columns
    }
    return {c: n for c, n in lost.items() if n}


def two_numbers(frame: pd.DataFrame, columns: list[str]) -> list[str]:
    """The text columns whose cells are numbers under either decimal mark, and not the same ones:
    "51.082" is 51.082 or 51082."""
    texts = {
        c: {str(v).strip() for v in frame[c].dropna().unique()} - {"", *MISSING_TOKENS}
        for c in columns
        if not pd.api.types.is_numeric_dtype(frame[c])
    }
    return [c for c, held in texts.items() if len(decimal_marks(held)) > 1]


#: The directives a date format may use: the same in every locale, a whole day at least.
DATE_DIRECTIVES = frozenset("YymdHMS%")


def _date_format_problem(form: str) -> str | None:
    """Why ``form`` cannot read a day the same way everywhere, or None."""
    used = re.findall(r"%(.)", form)
    if not used or any(d not in DATE_DIRECTIVES for d in used):
        return f"{form!r} uses a directive outside %Y %y %m %d %H %M %S"
    if not {"Y", "y"} & set(used) or "m" not in used or "d" not in used:
        return f"{form!r} does not name a year, a month and a day"
    if len(used) != len(set(used)):
        return f"{form!r} names a directive twice"
    return None


def _times_of(text: str, formats: Sequence[str]) -> list[datetime]:
    """``text`` as each format that reads it does."""
    times = []
    for form in formats:
        try:
            times.append(datetime.strptime(text, form))
        except ValueError:
            continue
    return times


def _dates_of(text: str, formats: Sequence[str]) -> set[str]:
    """The days ``text`` reads as under each format, written ``YYYY-MM-DD``: none, one, or more
    when the formats disagree (03/04 as the 3rd of April and as the 4th of March)."""
    return {t.date().isoformat() for t in _times_of(text, formats)}


def dates_read(cells: pd.Series, formats: Sequence[str]) -> dict[str, int]:
    """What ``parse_date`` makes of a column that no count of cells tells: the first and the last
    year (%y reads 45 as 2045), and the cells that lose a time of day."""
    texts = [t for c in cells.tolist() if (t := cell_key(c)) is not None]
    read = [times for t in texts if (times := _times_of(t, formats))]
    years = [t.year for times in read for t in times]
    lost = sum(any(t.time() != time() for t in times) for times in read)
    return {"first_year": min(years), "last_year": max(years), "times_lost": lost} if years else {}


def _parse_date(frame: pd.DataFrame, columns: list[str], params: Mapping[str, Any]) -> pd.DataFrame:
    """Each cell read under the declared ``formats`` (``strptime`` codes, the whole text must
    match) and written as one day, ``YYYY-MM-DD``. A cell no format reads, or that two formats read
    as different days, refuses the step, with the counts and never a cell: make it missing first,
    or declare fewer formats when the document settles the order of day and month."""
    formats = [str(f) for f in params["formats"]]
    out = frame.copy()
    for name in columns:
        values: list[Any] = []
        unread = ambiguous = 0
        for cell in frame[name].tolist():
            text = cell_key(cell)
            if text is None:
                values.append(None)
                continue
            days = _dates_of(text, formats)
            unread += not days
            ambiguous += len(days) > 1
            values.append(next(iter(days)) if len(days) == 1 else None)
        if unread or ambiguous:
            raise StepRefused(
                "date_not_read",
                f"{name}: {unread} cells no format reads, {ambiguous} read as more than one day "
                f"under {formats}",
            )
        out[name] = pd.Series(values, index=frame.index, dtype="string")
    return out


def _clip(frame: pd.DataFrame, columns: list[str], params: Mapping[str, Any]) -> pd.DataFrame:
    """Numbers held between the fixed ``lower`` and ``upper`` bounds (either may be absent)."""
    out = frame.copy()
    for name in columns:
        out[name] = _numbers(frame[name]).clip(lower=params.get("lower"), upper=params.get("upper"))
    return out


def _drop_duplicates(
    frame: pd.DataFrame, columns: list[str], params: Mapping[str, Any]
) -> pd.DataFrame:
    """Rows equal to an earlier row in ``columns`` are dropped; the first stays."""
    return frame.loc[~frame[columns].duplicated(keep="first")]


def _fill_mean(frame: pd.DataFrame, columns: list[str], params: Mapping[str, Any]) -> pd.DataFrame:
    """Missing numbers filled with the column's mean: it learns from the other rows."""
    out = frame.copy()
    for name in columns:
        numbers = _numbers(frame[name])
        out[name] = numbers.fillna(numbers.mean())
    return out


def _standardize(
    frame: pd.DataFrame, columns: list[str], params: Mapping[str, Any]
) -> pd.DataFrame:
    """Numbers less their mean over their standard deviation: it learns from the other rows."""
    out = frame.copy()
    for name in columns:
        numbers = _numbers(frame[name])
        spread = numbers.std()
        out[name] = (numbers - numbers.mean()) / (spread if spread else 1.0)
    return out


def _frequency_encode(
    frame: pd.DataFrame, columns: list[str], params: Mapping[str, Any]
) -> pd.DataFrame:
    """Each level replaced by its share of the rows: it learns from the other rows."""
    out = frame.copy()
    for name in columns:
        keys = map_once(frame[name], cell_key)
        out[name] = keys.map(keys.value_counts(normalize=True)).astype("float64")
    return out


@dataclass(frozen=True)
class Kind:
    apply: Callable[[pd.DataFrame, list[str], Mapping[str, Any]], pd.DataFrame]
    step_class: StepClass
    words: str  # what the step did, as a person reads it on a card
    params: tuple[str, ...] = ()  # the parameters the step needs
    options: tuple[str, ...] = ()  # the parameters it may take besides
    on_outcome: bool = False  # may change the outcome's own type or codes
    learns: bool = False  # learns from the other rows, whatever the locality test says


CATALOGUE: dict[str, Kind] = {
    "to_missing": Kind(
        _to_missing,
        "value",
        "values read as missing",
        ("reason",),
        ("values", "below", "above", "where"),
        on_outcome=True,
    ),
    "flag_value": Kind(
        _flag_value, "value", "a code moved to a column of its own", ("value", "flag")
    ),
    "map_values": Kind(_map_values, "value", "values renamed", ("mapping",), on_outcome=True),
    "cast": Kind(_cast, "format", "type changed", ("to",), ("decimal",), on_outcome=True),
    "normalize_text": Kind(
        _normalize_text, "format", "spelling made the same", (), ("case",), on_outcome=True
    ),
    "convert_units": Kind(
        _convert_units,
        "value",
        "numbers put in one unit",
        ("factor",),
        ("above", "below"),
        on_outcome=True,
    ),
    "parse_date": Kind(_parse_date, "format", "dates written one way", ("formats",)),
    "clip": Kind(_clip, "value", "values held within limits", (), ("lower", "upper")),
    "drop_duplicates": Kind(_drop_duplicates, "rows", "repeated rows taken out", ()),
    # text with a structure read into new columns beside it (``structured_text``)
    "structure_text": Kind(
        structured_text.apply, "format", "text read into new columns", ("kind", "spec")
    ),
    "fill_mean": Kind(_fill_mean, "value", "empty cells filled with the average", (), learns=True),
    "standardize": Kind(_standardize, "value", "numbers put on one scale", (), learns=True),
    "frequency_encode": Kind(
        _frequency_encode, "value", "values replaced by how often they occur", (), learns=True
    ),
}


# ---- what a step is -----------------------------------------------------------------------------


def spec(
    kind: str,
    columns: list[str],
    params: Mapping[str, Any] | None,
    frame_columns: list[str],
    outcome: Outcomes,
    derived_from: list[str] | None = None,
) -> tuple[StepClass, dict[str, Any]]:
    """The class of a step and its parameters, after checking the step against the catalogue and
    the outcome rule. Raises ``StepRefused`` or ``OutcomeUsed`` with the reason."""
    if kind not in CATALOGUE:
        raise StepRefused("unknown_kind", f"no step {kind}; one of {', '.join(CATALOGUE)}")
    entry = CATALOGUE[kind]
    params = dict(params or {})
    missing = [n for n in entry.params if n not in params]
    if missing:
        raise StepRefused("missing_params", f"{kind} needs {', '.join(missing)}")
    if not columns:
        raise StepRefused("no_columns", f"{kind} names no column")
    absent = [c for c in columns if c not in frame_columns]
    if absent:
        raise StepRefused(
            "no_column", f"no column {absent[0]}; the columns are: {', '.join(frame_columns)}"
        )
    if kind == "flag_value" and (len(columns) != 1 or params["flag"] in frame_columns):
        raise StepRefused("bad_flag", "flag_value takes one column and a new column name")
    if kind == "to_missing":
        values, bounds = params.get("values", []), [k for k in ("below", "above") if k in params]
        of_outcome = set(columns) <= set(protected_of(outcome))
        if bounds and not (of_outcome and all(isinstance(params[k], int | float) for k in bounds)):
            raise StepRefused(
                "bad_bound",
                "below and above are numbers the outcome cannot pass; another column takes values",
            )
        if not isinstance(values, list) or not (values or bounds):
            raise StepRefused(
                "one_code_per_step",
                "to_missing takes the values that stand for one reason together, as a list; a "
                "value with another reason is a step of its own",
            )
        if params["reason"] not in MISSING_REASONS:
            raise StepRefused(
                "bad_missing_reason",
                f"to_missing needs a reason, one of {', '.join(MISSING_REASONS)}",
            )
    if kind == "map_values":
        # a cell is read without its edge spaces (``cell_key``): so is the key that names it
        mapping: dict[str, Any] = {}
        for key, value in params["mapping"].items():
            if mapping.setdefault(str(key).strip(), value) != value:
                raise StepRefused(
                    "mapping_conflict",
                    f"'{str(key).strip()}' is mapped twice: edge spaces do not tell keys apart",
                )
        params["mapping"] = mapping
    if kind == "cast" and params.get("decimal", ".") not in (".", ","):
        raise StepRefused("bad_decimal", "decimal is the decimal mark, '.' or ','")
    if kind == "parse_date":
        formats = params["formats"]
        if (
            not isinstance(formats, list)
            or not formats
            or not all(isinstance(f, str) for f in formats)
        ):
            raise StepRefused(
                "bad_formats", "parse_date takes a list of strptime formats, such as ['%d/%m/%Y']"
            )
        problem = next((p for p in map(_date_format_problem, formats) if p), None)
        if problem:
            raise StepRefused("bad_formats", problem)
    if kind == "structure_text":
        if len(columns) != 1 or not isinstance(params["spec"], dict):
            raise StepRefused("bad_structure", "structure_text takes one column and a spec")
        try:
            structured_text.validate(columns[0], params["kind"], params["spec"], frame_columns)
        except structured_text.StructureRefused as error:
            raise StepRefused(error.reason, str(error)) from error
    protected = protected_of(outcome)
    for one in params.get("where") or []:
        ends = [one[k] for k in ("at_least", "at_most") if one.get(k) is not None]
        if (
            kind != "to_missing"
            or not set(columns) <= set(protected)
            or one.get("column") not in frame_columns
            or not (one.get("is") or ends)
            or not all(isinstance(v, int | float) for v in ends)
        ):
            raise StepRefused(
                "bad_condition",
                "where is for to_missing on the outcome alone: another column of the table, with "
                "at_least or at_most (numbers) or is; write any other change as a code step",
            )
    for name in protected:
        outcome_rule(kind, columns, params, name, derived_from or [])
    step_class: StepClass = (
        "outcome" if any(name in columns for name in protected) else (entry.step_class)
    )
    return step_class, params


def outcome_rule(
    kind: str,
    columns: list[str],
    params: Mapping[str, Any],
    outcome: str | None,
    derived_from: list[str],
) -> None:
    """No step is chosen by the outcome: its parameters are not computed from it, it names it as
    no column to read, and only a change of the outcome's own type, codes, unit or
    impossible values touches it. A parameter outside the step's own (``Kind.params`` and
    ``Kind.options``) is no value the step uses: when it names the outcome, the step
    reads the outcome through it."""
    if outcome is None:
        return
    if outcome in derived_from:
        raise OutcomeUsed(
            "params_from_outcome",
            f"the parameters of this {kind} step were computed from the outcome {outcome}: "
            "cleaning is never chosen by its relation with the outcome",
        )
    entry = CATALOGUE.get(kind)
    own = {*entry.params, *entry.options} if entry else set()
    if outcome in [one.get("column") for one in params.get("where") or []]:
        raise OutcomeUsed(
            "reads_outcome",
            f"this {kind} step picks rows by the outcome {outcome}: its conditions are of the "
            "other columns, and its own bounds are above and below",
        )
    for name, value in params.items():
        if name not in own and value == outcome:
            raise OutcomeUsed(
                "reads_outcome",
                f"this {kind} step reads the outcome {outcome} through '{name}': cleaning is "
                "never chosen by its relation with the outcome",
            )
    if outcome in columns:
        if columns != [outcome] or not CATALOGUE[kind].on_outcome:
            raise OutcomeUsed(
                "changes_outcome",
                f"a {kind} step may not change the outcome {outcome}: only a change of its own "
                "type or codes (map_values, cast, normalize_text), its unit (convert_units), or "
                "emptying the values it cannot have (to_missing), on it alone is allowed",
            )
        if kind == "map_values":
            targets = [cell_key(v) for v in params["mapping"].values()]
            if len(set(targets)) != len(targets):
                raise OutcomeUsed(
                    "merges_outcome_classes",
                    f"this mapping merges classes of the outcome {outcome}: only a recoding "
                    "that keeps every class apart is allowed",
                )


def apply_step(frame: pd.DataFrame, step: Mapping[str, Any], outcome: Outcomes) -> pd.DataFrame:
    """``step`` (``kind``, ``columns``, ``params``) on ``frame``. A step that is not of class
    ``outcome`` never sees an outcome (every column of ``outcome``); their cells follow their rows
    back. A step of class ``outcome`` sees only the outcome it changes and the columns of its
    ``where``."""
    columns, params = list(step["columns"]), step.get("params", {})
    if step["kind"] == CODE:
        apply: Callable[[pd.DataFrame, list[str], Mapping[str, Any]], pd.DataFrame] = _code
    else:
        apply = CATALOGUE[step["kind"]].apply
    present = [o for o in protected_of(outcome) if o in frame.columns]
    if not present:
        return apply(frame, columns, params)
    if step.get("step_class") == "outcome" and step["kind"] != CODE:
        target = [c for c in columns if c in present]
        read = [one["column"] for one in params.get("where") or []]
        if late := set(read) & set(present):  # named as an outcome after the step was approved
            raise OutcomeUsed("reads_outcome", f"this step picks rows by an outcome: {min(late)}")
        changed = apply(frame[list(dict.fromkeys([*target, *read]))], columns, params)
        out = frame.copy()
        for name in target:
            out[name] = changed[name]
        return out
    hidden = frame.drop(columns=present)
    changed = apply(hidden, columns, params)
    written = [o for o in present if o in changed.columns]
    if written:
        raise OutcomeUsed(
            "changes_outcome", f"this step writes a column named as the outcome {written[0]}"
        )
    out = changed.copy()
    order = list(frame.columns)
    for name in sorted(present, key=order.index):
        position = order.index(name)
        out.insert(min(position, out.shape[1]), name, frame.loc[changed.index, name])
    return out


def apply_recipe(
    frame: pd.DataFrame, recipe: list[Mapping[str, Any]], outcome: Outcomes
) -> pd.DataFrame:
    """The table after every step in order. A code that a step emptied is no measurement in the
    finished table either: part of a column put back in its unit is read for it again (99 emptied,
    then 990 divided by ten is 99 once more, on rows nobody may have seen). Only a code still past
    the bound of the conversion: 9 made from 90 is in its place, and a measurement."""
    out = frame
    for i, step in enumerate(recipe):
        out = apply_step(out, step, outcome)
        for code in _codes_of(recipe[:i], step) if part_converted(step) else ():
            out = apply_step(out, code, outcome)
    return out


def _codes_of(
    recipe: list[Mapping[str, Any]], step: Mapping[str, Any]
) -> list[Mapping[str, Any]]:
    """The steps of ``recipe`` that emptied a code of a column of ``step``, on those columns, for
    the codes past the bound of ``step``."""
    above, below = (step["params"].get(k) for k in ("above", "below"))

    def past(code: Any) -> bool:
        try:
            v = float(code)
        except (TypeError, ValueError):
            return False
        return (above is None or v > float(above)) and (below is None or v < float(below))

    return [
        {**s, "columns": both, "params": {**s["params"], "values": codes}}
        for s in recipe
        if s["kind"] == "to_missing"
        and (codes := [v for v in s["params"].get("values") or [] if past(v)])
        and (both := [c for c in s["columns"] if c in step["columns"]])
    ]  # fmt: skip


def part_converted(step: Mapping[str, Any]) -> bool:
    """Whether the step changed the unit of some rows of a column and not of the others: which
    ones were in another unit is a judgement, and the values as recorded are the other reading."""
    limits = step.get("params") or {}
    return step["kind"] == "convert_units" and any(
        limits.get(k) is not None for k in ("above", "below")
    )


def as_recorded(
    frame: pd.DataFrame, recipe: list[Mapping[str, Any]], outcome: Outcomes, column: str
) -> pd.DataFrame | None:
    """The table ``recipe`` gives with no part of ``column`` converted, every other step kept.
    None when a later step rests on the converted values: the rows are then no longer the same
    ones, or a cell holds neither its value as recorded nor that value converted."""
    factors = [
        float(s["params"]["factor"]) for s in recipe if part_converted(s) and column in s["columns"]
    ]
    kept = [
        {**s, "columns": [c for c in s["columns"] if c != column]} if part_converted(s) else s
        for s in recipe
    ]
    raw = apply_recipe(frame, [s for s in kept if s["columns"] or not part_converted(s)], outcome)
    clean = apply_recipe(frame, recipe, outcome)
    if not raw.index.equals(clean.index):
        return None
    known = same_cells(raw[column], clean[column])
    codes = {cell_key(v) for i, s in enumerate(recipe) if part_converted(s)
             for code in _codes_of(recipe[:i], s) if column in code["columns"]
             for v in code["params"]["values"]}  # fmt: skip
    was, now = _numbers(raw[column]), _numbers(clean[column])
    for factor in factors:
        known |= np.isclose(was * factor, now, rtol=RTOL, atol=ATOL)
        gone = clean[column].isna().to_numpy()  # a code again once converted: emptied with it
        known |= gone & map_once(was * factor, cell_key).isin(codes).to_numpy()
    return raw if known.all() else None


# ---- row locality -------------------------------------------------------------------------------


def _text(value: Any) -> str:
    return unicodedata.normalize("NFC", str(value)).strip()


#: Rows left out only because one like them stays: allowed in layer 2, and not local.
DROPS_COPIES = "drops_copies"
#: A step of the catalogue that drops rows: not tested.
ROWS_BY_IMPACT = "rows_step_measured_by_impact"

_NUMBER = (int, float, np.integer, np.floating)


def _missing(values: np.ndarray) -> np.ndarray:
    """``cell_key(v) is None`` for each cell: None, ``pd.NA`` or a float NaN (``pd.isna`` finds
    them and a few more, such as ``NaT``, which a cell key still names)."""
    maybe = np.flatnonzero(pd.isna(values))
    out = np.zeros(len(values), dtype=bool)
    out[maybe] = [cell_key(values[i]) is None for i in maybe]
    return out


def _of_types(values: list[Any], *kinds: type) -> np.ndarray:
    """Whether each cell is an instance of ``kinds``, decided once per Python type."""
    types = list(map(type, values))
    known = {t: issubclass(t, kinds) for t in set(types)}
    return np.fromiter(map(known.__getitem__, types), dtype=bool, count=len(types))


def _texts(values: np.ndarray) -> pd.Series:
    """``_text`` of each cell."""
    return pd.Series(values, dtype=object).map(str).str.normalize("NFC").str.strip()


def same_cells(a: pd.Series, b: pd.Series) -> np.ndarray:
    """True for each pair of cells equal by meaning: both missing, numbers within a tolerance, or
    the same text once edge spaces are removed."""
    left, right = a.astype(object).tolist(), b.astype(object).tolist()
    if len(left) != len(right):
        raise ValueError("the two columns differ in length")
    x, y = np.array(left + [None], dtype=object)[:-1], np.array(right + [None], dtype=object)[:-1]
    x_missing, y_missing = _missing(x), _missing(y)
    out = x_missing & y_missing
    present = ~(x_missing | y_missing)
    numbers = present & _of_types(left, *_NUMBER) & _of_types(right, *_NUMBER)
    numbers &= ~_of_types(left, bool)
    if numbers.any():
        out[numbers] = np.isclose(
            x[numbers].astype(float), y[numbers].astype(float), rtol=RTOL, atol=ATOL
        )
    texts = present & ~numbers
    if texts.any():
        same = _texts(x[texts]).to_numpy() == _texts(y[texts]).to_numpy()
        out[texts] = same.astype(bool)
    return out


def _sample(n: int, seed: int, sample: int) -> np.ndarray:
    """The positions the locality test reads: all of them, or ``sample`` drawn by ``seed``."""
    if n <= sample:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, sample, replace=False))


def _halves(n: int, seed: int, trials: int) -> list[np.ndarray]:
    """For each trial, the positions (among ``n``) of a random half."""
    return [
        np.sort(np.random.default_rng(seed + trial + 1).choice(n, max(1, n // 2), replace=False))
        for trial in range(trials)
    ]


def _compared(
    full: pd.DataFrame, parts: Iterable[pd.DataFrame], trials: int, rows: int
) -> dict[str, Any]:
    """The locality signal: each part's rows against the same rows of ``full``; it stops at the
    first part that differs."""
    compared = 0
    for trial, part in enumerate(parts):
        common = part.index.intersection(full.index)
        for name in part.columns:
            if name not in full.columns:
                return {"local": False, "reason": "learns_from_other_rows", "column": str(name),
                        "rows_differing": len(common), "trial": trial, "trials": trials,
                        "rows": rows}  # fmt: skip
            same = same_cells(full.loc[common, name], part.loc[common, name])
            compared += len(same)
            if not same.all():
                return {
                    "local": False,
                    "reason": "learns_from_other_rows",
                    "column": str(name),
                    "rows_differing": int((~same).sum()),
                    "trial": trial,
                    "trials": trials,
                    "rows": rows,
                }
    return {"local": True, "trials": trials, "rows": rows, "cells_compared": compared}


def _copied_in(full: pd.DataFrame, extra: list[pd.DataFrame]) -> list[str] | None:
    """The columns that say why the rows of ``extra``, kept by a run on fewer rows, are not in
    ``full``: ``full`` keeps one row for each of their values, and holds the values of every such
    row. None when no one column does, nor all of them together."""
    names = [c for c in full.columns if all(c in rows.columns for rows in extra)]
    for by in [names, *([c] for c in names)]:
        if not by or full.duplicated(by).any():
            continue
        held = _row_keys(full[by])
        if all(_row_keys(rows[by]) <= held for rows in extra):
            return [str(c) for c in by]
    return None


def _row_keys(rows: pd.DataFrame) -> set[tuple]:
    return set(zip(*(map(cell_key, rows[c].tolist()) for c in rows.columns), strict=True))


def _kept(
    full: pd.DataFrame, outs: list[pd.DataFrame], parts: list[pd.Index], rows: int
) -> dict[str, Any] | None:
    """What a step that dropped rows says of the others: each part's kept rows against the rows of
    that part ``full`` kept. None when they are the same."""
    extra, trials = [], len(outs)
    for trial, (out, part) in enumerate(zip(outs, parts, strict=True)):
        stay = part.intersection(full.index)
        lost, more = stay.difference(out.index), out.index.difference(stay)
        extra.append(out.loc[more])
        if len(lost) or (len(more) and _copied_in(full, extra) is None):
            return {"local": False, "reason": "learns_from_other_rows",
                    "rows_kept_differing": len(lost) + len(more), "trial": trial,
                    "trials": trials, "rows": rows}  # fmt: skip
    if not any(len(e) for e in extra):
        return None
    return {"local": None, "reason": DROPS_COPIES, "one_row_per": _copied_in(full, extra),
            "trials": trials, "rows": rows}  # fmt: skip


def locality(
    step: Mapping[str, Any],
    frame: pd.DataFrame,
    outcome: Outcomes,
    *,
    seed: int,
    trials: int = LOCALITY_TRIALS,
    sample: int = LOCALITY_SAMPLE,
    apply: Callable[[pd.DataFrame, Mapping[str, Any], Outcomes], pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """Whether ``step`` gives each row of ``frame`` the same result in any company. ``local`` is
    None for a step that drops rows: its effect on the rows is measured instead.
    ``apply`` replaces ``apply_step`` for what is not a step of the catalogue (a feature)."""
    apply = apply or apply_step
    if step.get("step_class") == "rows":
        return {"local": None, "reason": ROWS_BY_IMPACT}
    table = frame.iloc[_sample(len(frame), seed, sample)]
    full = apply(table, step, outcome)
    parts = (
        apply(table.iloc[positions], step, outcome)
        for positions in _halves(len(table), seed, trials)
    )
    return _compared(full, parts, trials, len(table))


# ---- a step written as code ---------------------------------------------------------------------

CODE = "code"
#: every kind of step in words
STEP_WORDS = {**{k: v.words for k, v in CATALOGUE.items()}, CODE: "a change written for this table"}
ROW_KEY = "__logos_row__"
UNAVAILABLE = "sandbox_unavailable"
CACHE_SIZE = 32

#: ``runner(table, code, parts)``: ``step(df)`` of ``code`` applied in the sandbox to ``table``
#: (its index the row key) and to the rows of each part (lists of keys), in one run; the results in
#: that order, each indexed by the row key.
CodeRunner = Callable[[pd.DataFrame, str, list[list[int]]], list[pd.DataFrame]]

_runner: ContextVar[CodeRunner | None] = ContextVar("logos_code_runner", default=None)
_fresh: ContextVar[bool] = ContextVar("logos_code_fresh", default=False)
_cache: OrderedDict[str, list[pd.DataFrame]] = OrderedDict()
_cache_lock = threading.Lock()


@contextmanager
def code_runner(runner: CodeRunner | None) -> Iterator[None]:
    """Steps written as code run through ``runner`` inside the block."""
    token = _runner.set(runner)
    try:
        yield
    finally:
        _runner.reset(token)


@contextmanager
def fresh() -> Iterator[None]:
    """Inside the block a step written as code runs again in the sandbox, never from the cache."""
    token = _fresh.set(True)
    try:
        yield
    finally:
        _fresh.reset(token)


def code_sha256(code: str) -> str:
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


def _cached(key: str) -> list[pd.DataFrame] | None:
    if _fresh.get():
        return None
    with _cache_lock:
        found = _cache.get(key)
        if found is not None:
            _cache.move_to_end(key)
        return None if found is None else [f.copy() for f in found]


def _keep(key: str, frames: list[pd.DataFrame]) -> None:
    with _cache_lock:
        _cache[key] = [f.copy() for f in frames]
        _cache.move_to_end(key)
        while len(_cache) > CACHE_SIZE:
            _cache.popitem(last=False)


def _key(table_sha: str, code: str, parts: list[list[int]]) -> str:
    return hashlib.sha256(json.dumps([table_sha, code_sha256(code), parts]).encode()).hexdigest()


def _rows_back(out: Any, allowed: set[int], index: pd.Index) -> pd.DataFrame:
    """A result of the sandbox with the index of ``frame`` back; refused when it lost the key."""
    if not isinstance(out, pd.DataFrame) or out.index.name != ROW_KEY:
        raise StepRefused(
            "code_row_key",
            f"step(df) must return a DataFrame that keeps the index {ROW_KEY} (the row key) of "
            "the rows it keeps",
        )
    keys = pd.to_numeric(pd.Series(out.index), errors="coerce")
    if keys.isna().any() or not keys.is_unique or not set(keys.astype(int)) <= allowed:
        raise StepRefused(
            "code_row_key", "step(df) added rows or changed the row key: it may only drop rows"
        )
    back = out.copy()
    back.index = index[keys.astype(int).to_numpy()]
    return back


def run_code(
    frame: pd.DataFrame, code: str, parts: Sequence[Sequence[int]] = ()
) -> list[pd.DataFrame]:
    """``step(df)`` of ``code`` on ``frame`` (no outcome in it) and on the rows at each part's
    positions, in one run of the sandbox; each result has ``frame``'s index."""
    asked = [sorted(int(p) for p in part) for part in parts]
    keyed = frame.copy()
    keyed.index = pd.RangeIndex(len(frame), name=ROW_KEY)
    table_sha = frame_sha256(keyed)
    found = _cached(_key(table_sha, code, asked))
    if found is not None:
        return [_rows_back(f, set(range(len(frame))), frame.index) for f in found]
    runner = _runner.get()
    if runner is None:
        raise StepRefused(
            UNAVAILABLE, "no sandbox: a step written as code runs only in the sandbox"
        )
    outs = runner(keyed, code, asked)
    if len(outs) != 1 + len(asked):
        raise StepRefused("code_failed", "the sandbox did not return every result")
    allowed = [set(range(len(frame))), *(set(part) for part in asked)]
    for out, keys in zip(outs, allowed, strict=True):
        _rows_back(out, keys, frame.index)
    _keep(_key(table_sha, code, asked), outs)
    _keep(_key(table_sha, code, []), outs[:1])
    return [_rows_back(out, keys, frame.index) for out, keys in zip(outs, allowed, strict=True)]


def _code(frame: pd.DataFrame, columns: list[str], params: Mapping[str, Any]) -> pd.DataFrame:
    return run_code(frame, str(params["code"]))[0]


def code_locality(
    frame: pd.DataFrame,
    code: str,
    outcome: Outcomes,
    *,
    seed: int,
    eligible: np.ndarray | None = None,
    trials: int = LOCALITY_TRIALS,
    sample: int = LOCALITY_SAMPLE,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """A step written as code on ``frame`` (the outcome taken out) and its locality signal, from
    one run: the whole table and the random halves of a sample of the ``eligible`` positions (the
    exploration rows)."""
    hidden = frame.drop(columns=[o for o in protected_of(outcome) if o in frame.columns])
    pool = np.arange(len(hidden)) if eligible is None else np.asarray(eligible)
    table = pool[_sample(len(pool), seed, sample)]
    parts = [table[positions] for positions in _halves(len(table), seed, trials)]
    full, *outs = run_code(hidden, code, parts)
    cells = _compared(full, outs, trials, len(table))
    if not cells["local"]:
        return full, cells
    return full, _kept(full, outs, [hidden.index[p] for p in parts], len(table)) or cells
