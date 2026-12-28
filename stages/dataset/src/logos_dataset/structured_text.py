"""Text that carries a structure inside the cells of a table: an order of words ("new", "mid",
"old"), a number with a unit ("5 kg"), money ("$1,200"), a percent ("45%"), a band ("25-34",
"65+"), a duration ("3 years 2 months"), a list ("a;b;c"), the spellings of yes and no
("Y", "yes", "TRUE") and a date written as text.

The agent proposes which structure a column holds, with its evidence; code never decides it and
holds no list of words such as "new < mid < old". Code checks a proposal mechanically before it is
taken: every level of an order is placed or named as outside it, and every distinct cell of the
other kinds is read or listed as unreadable. Reading turns a cell into a number only when the text
says it: no cell becomes missing in silence. A cell that cannot be read keeps its text in the
original column (which stays) and is flagged in a column beside it.

The conversion is a step of the cleaning recipe (``structure_text``): row by row, so it can enter
the clean layer, and only once a person approved it."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import pandas as pd

from logos_data.checks import level_text
from logos_data.harmonise import as_pointed, decimal_marks
from logos_data.masks import MISSING_WORDS
from logos_data.params import Params
from logos_data.scales import OUTSIDE, band, read_scale

KINDS = (
    "ordinal",
    "number_with_unit",
    "currency",
    "percent",
    "range",
    "duration",
    "list",
    "boolean_variants",
    "date_text",
)

#: What each kind's ``spec`` must hold.
NEEDS: dict[str, tuple[str, ...]] = {
    "ordinal": ("order",),
    "number_with_unit": ("units",),
    "currency": ("symbols",),
    "percent": (),
    "range": (),
    "duration": ("units",),
    "list": ("separator",),
    "boolean_variants": ("true", "false"),
    "date_text": ("format",),
}

UNREADABLE = "unreadable"
OTHER = "other"


class StructureRefused(ValueError):
    """The proposal does not hold on the column; ``reason`` names the rule."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


# ---- names of the new columns -------------------------------------------------------------------


def flag_column(column: str) -> str:
    """The column beside ``column`` that is true where a cell could not be read."""
    return f"{column}__{UNREADABLE}"


def item_column(column: str, item: str) -> str:
    return f"{column}__{item}"


def new_columns(column: str, kind: str, spec: Mapping[str, Any]) -> list[str]:
    """The columns the conversion adds beside ``column`` (which stays as it is)."""
    if kind == "range":
        added = [f"{column}__low", f"{column}__high", f"{column}__open"]
    elif kind == "list":
        added = [item_column(column, str(i)) for i in spec.get("items", [])]
        added.append(item_column(column, OTHER))
    elif kind == "ordinal":
        added = [f"{column}__rank", f"{column}__outside"]
    else:
        added = [f"{column}__{kind}"]
    return [*added, flag_column(column)]


def validate(column: str, kind: str, spec: Mapping[str, Any], names: list[str]) -> None:
    """Refuses a proposal whose kind or spec is not one code can read, or whose new columns are
    taken already."""
    if kind not in KINDS:
        raise StructureRefused(
            "unknown_structure", f"no structure {kind}; one of {', '.join(KINDS)}"
        )
    absent = [n for n in NEEDS[kind] if n not in spec]
    if absent:
        raise StructureRefused("missing_spec", f"{kind} needs {', '.join(absent)} in its spec")
    if kind == "ordinal":
        order = [str(x) for x in spec["order"]]
        outside = [str(x) for x in spec.get("outside", [])]
        if len(order) < 2 or len(set(order)) != len(order):
            raise StructureRefused("bad_order", "an order names at least two distinct levels")
        if set(order) & set(outside):
            raise StructureRefused("bad_order", "a level is either in the order or outside it")
    taken = [c for c in new_columns(column, kind, spec) if c in names]
    if taken:
        raise StructureRefused("column_taken", f"{taken[0]} is a column already")


# ---- reading one cell ---------------------------------------------------------------------------

_NUMBER = r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_WITH_UNIT = re.compile(rf"^({_NUMBER})\s*([^\d\s][^\d]*?)?$")
_DURATION_PART = re.compile(r"(\d+(?:\.\d+)?)\s*([a-z]+)", re.I)
_DURATION_GLUE = re.compile(r"^(?:\s|,|and)*$", re.I)


def _number(text: str) -> float:
    return float(text.replace(",", ""))


def _unit_key(unit: str) -> str:
    unit = unit.strip().lower().rstrip(".")
    return unit[:-1] if len(unit) > 2 and unit.endswith("s") else unit


def _units(spec: Mapping[str, Any]) -> dict[str, float]:
    return {_unit_key(str(u)): float(f) for u, f in spec["units"].items()}


def _with_unit(text: str, spec: Mapping[str, Any]) -> float | None:
    match = _WITH_UNIT.match(text)
    if match is None:
        return None
    factor = _units(spec).get(_unit_key(match.group(2) or ""))
    return None if factor is None else _number(match.group(1)) * factor


def _currency(text: str, spec: Mapping[str, Any]) -> float | None:
    body = text.replace(" ", "")
    negative = body.startswith("-") or (body.startswith("(") and body.endswith(")"))
    body = body.strip("-()")
    found = False
    for symbol in sorted((str(s) for s in spec["symbols"] if str(s)), key=len, reverse=True):
        if body.startswith(symbol):
            body, found = body[len(symbol) :], True
        elif body.endswith(symbol):
            body, found = body[: -len(symbol)], True
        if found:
            break
    if not found and spec.get("symbol_required", False):
        return None
    if not re.fullmatch(_NUMBER, body):
        return None
    value = _number(body)
    return -value if negative else value


def _percent(text: str, spec: Mapping[str, Any]) -> float | None:
    body = text.replace(" ", "")
    if body.endswith("%"):
        body = body[:-1]
    elif spec.get("sign_required", False):
        return None
    if not re.fullmatch(_NUMBER, body):
        return None
    value = _number(body)
    return value / 100 if spec.get("as_fraction", False) else value


def _range(text: str) -> tuple[float | None, float | None] | None:
    found = band(text)
    if found is None:
        return None
    low, high, _ = found
    return (None if low is None else float(low), None if high is None else float(high))


def _duration(text: str, spec: Mapping[str, Any]) -> float | None:
    units = _units(spec)
    total, end, parts = 0.0, 0, 0
    for match in _DURATION_PART.finditer(text):
        if not _DURATION_GLUE.match(text[end : match.start()]):
            return None
        factor = units.get(_unit_key(match.group(2)))
        if factor is None:
            return None
        total += float(match.group(1)) * factor
        end, parts = match.end(), parts + 1
    if parts == 0 or not _DURATION_GLUE.match(text[end:]):
        return None
    return total


def _boolean(text: str, spec: Mapping[str, Any]) -> bool | None:
    key = text.lower()
    if key in {str(x).strip().lower() for x in spec["true"]}:
        return True
    if key in {str(x).strip().lower() for x in spec["false"]}:
        return False
    return None


def _date(text: str, spec: Mapping[str, Any]) -> pd.Timestamp | None:
    value = pd.to_datetime(text, format=str(spec["format"]), errors="coerce")
    return None if pd.isna(value) else value


def _items(text: str, spec: Mapping[str, Any]) -> list[str]:
    return [i.strip() for i in text.split(str(spec["separator"])) if i.strip()]


def read(kind: str, spec: Mapping[str, Any], text: str) -> Any:
    """What one filled cell says under ``kind``; None when it cannot be read. For an order the
    level's rank (1 for the first) or ``OUTSIDE`` for a level named as outside; for a range the
    pair (lowest, highest), an open end as None; for a list its items."""
    if kind == "ordinal":
        order = [str(x).strip() for x in spec["order"]]
        if text in order:
            return order.index(text) + 1
        return "outside" if text in {str(x).strip() for x in spec.get("outside", [])} else None
    if kind in ("number_with_unit", "currency", "percent"):
        text = as_pointed(text, str(spec.get("decimal", ".")))  # "€ 1.234,56" under ","
    if kind == "number_with_unit":
        return _with_unit(text, spec)
    if kind == "currency":
        return _currency(text, spec)
    if kind == "percent":
        return _percent(text, spec)
    if kind == "range":
        return _range(text)
    if kind == "duration":
        return _duration(text, spec)
    if kind == "list":
        return _items(text, spec)
    if kind == "boolean_variants":
        return _boolean(text, spec)
    return _date(text, spec)


def _key(value: Any) -> str | None:
    if value is None or value is pd.NA or (isinstance(value, float) and np.isnan(value)):
        return None
    text = level_text(value)
    return text or None


def map_once(series: pd.Series, fn: Callable[[Any], Any]) -> pd.Series:
    """``series.map(fn)``, with ``fn`` called once per distinct value (``None`` for a missing
    cell). Only a column of one kind of value is read so: in a mixed one 1, 1.0 and True are one
    value to a hash but not to ``fn``, so each cell is read on its own."""
    if series.dtype == object and pd.api.types.infer_dtype(series, skipna=True) not in (
        "string",
        "empty",
    ):
        return series.map(fn)
    codes, distinct = pd.factorize(series, use_na_sentinel=True)
    values = np.array([fn(v) for v in distinct] + [fn(None)], dtype=object)
    return pd.Series(values[codes], index=series.index, dtype=object)


# ---- the mechanical check -----------------------------------------------------------------------


def check(series: pd.Series, kind: str, spec: Mapping[str, Any], min_cell: int) -> dict[str, Any]:
    """Applies ``kind`` to every distinct filled cell of ``series``. Refused when an order leaves a
    level out (neither placed nor named outside), or when no cell can be read. Otherwise the
    counts: cells filled, read and not read; the unreadable levels that at least ``min_cell`` rows
    hold by name, the rarer ones as counts only."""
    keys = map_once(series, _key)
    counts = keys.dropna().value_counts()
    unread = {
        str(level): int(n) for level, n in counts.items() if read(kind, spec, str(level)) is None
    }
    named = {level: n for level, n in unread.items() if n >= min_cell}
    rare = {level: n for level, n in unread.items() if n < min_cell}
    if kind == "ordinal" and unread:
        listed = ", ".join(f"'{x}'" for x in named) or "none by name"
        raise StructureRefused(
            "levels_left_out",
            f"{len(unread)} levels of the column are neither in the order nor outside it "
            f"({listed}; {len(rare)} rarer levels): every level is placed or named outside",
        )
    filled = int(counts.sum())
    unreadable = int(sum(unread.values()))
    if filled and unreadable == filled:
        raise StructureRefused("nothing_readable", f"no cell of the column reads as {kind}")
    report: dict[str, Any] = {
        "kind": kind,
        "cells": filled,
        "read": filled - unreadable,
        "unreadable": unreadable,
        "unreadable_levels": named,
        "rare_unreadable": {"levels": len(rare), "cells": int(sum(rare.values()))},
    }
    if kind == "ordinal":
        outside = {str(x).strip() for x in spec.get("outside", [])}
        report["outside_cells"] = int(counts[counts.index.isin(outside)].sum())
    return report


def list_items(series: pd.Series, separator: str, min_cell: int) -> list[str]:
    """The items of a list column that at least ``min_cell`` rows hold, most common first: each
    becomes a column; the rest are counted under ``other``."""
    spec = {"separator": separator}
    tally: dict[str, int] = {}
    for key in map_once(series, _key).dropna():
        for item in dict.fromkeys(_items(str(key), spec)):
            tally[item] = tally.get(item, 0) + 1
    kept = [i for i, n in tally.items() if n >= min_cell]
    return sorted(kept, key=lambda i: (-tally[i], i))


def library_hint(labels: list[str], min_levels: int) -> dict[str, Any] | None:
    """The order the scale library reads from the labels alone, as a proposal the agent may take:
    source ``library``. It passes the same check as any proposal."""
    scale = read_scale(labels, p=Params(scale_min_levels=min_levels))
    if scale is None:
        return None
    return {
        "kind": "ordinal",
        "spec": {"order": list(scale.order), "outside": list(scale.outside)},
        "source": "library",
        "family": scale.family,
    }


# ---- in plain words -----------------------------------------------------------------------------


def explain(
    column: str, kind: str, spec: Mapping[str, Any], report: Mapping[str, Any]
) -> list[str]:
    """What the conversion changes, in sentences a person can say yes or no to."""
    out: list[str] = []
    if kind == "ordinal":
        order = [str(x) for x in spec["order"]]
        out.append(f"{column} becomes an order: {' < '.join(repr(x) for x in order)}.")
        for before, level, after in zip(order, order[1:], order[2:], strict=False):
            out.append(f"'{level}' will sit between '{before}' and '{after}'.")
        outside = [str(x) for x in spec.get("outside", [])]
        if outside:
            out.append(
                f"{', '.join(repr(x) for x in outside)} stay outside the order: no rank, "
                "flagged as outside."
            )
    elif kind == "list":
        items = [str(i) for i in spec.get("items", [])]
        out.append(
            f"{column} becomes one yes/no column for each of {len(items)} items "
            f"({', '.join(items) or 'none'}); every rarer item counts under 'other'."
        )
    else:
        out.append(f"{column} is read as {kind.replace('_', ' ')} into a new column beside it.")
    for level, n in report.get("unreadable_levels", {}).items():
        out.append(f"{n} cells reading '{level}' cannot be read: kept as they are and flagged.")
    rare = report.get("rare_unreadable", {})
    if rare.get("cells"):
        out.append(
            f"{rare['cells']} more cells ({rare['levels']} rare spellings) cannot be read: kept "
            "as they are and flagged."
        )
    out.append(f"The column {column} stays as it is.")
    return out


# ---- the step -----------------------------------------------------------------------------------


def apply(frame: pd.DataFrame, columns: list[str], params: Mapping[str, Any]) -> pd.DataFrame:
    """The step ``structure_text``: the column read under ``params['kind']`` into new columns
    beside it, row by row. A filled cell that cannot be read is flagged; a missing cell stays
    missing and is not flagged."""
    (column,) = columns
    kind, spec = str(params["kind"]), params["spec"]
    keys = map_once(frame[column], _key)
    cache = {k: read(kind, spec, k) for k in keys.dropna().unique()}
    values = [None if k is None else cache[k] for k in keys]
    flag = pd.Series(
        [k is not None and v is None for k, v in zip(keys, values, strict=True)],
        index=frame.index,
        dtype="boolean",
    )
    out = frame.copy()
    index = frame.index
    if kind == "ordinal":
        ranks = [v if isinstance(v, int) else None for v in values]
        out[f"{column}__rank"] = pd.Series(ranks, index=index, dtype="Int64")
        out[f"{column}__outside"] = pd.Series(
            [v == "outside" for v in values], index=index, dtype="boolean"
        )
    elif kind == "range":
        lows = [np.nan if v is None or v[0] is None else v[0] for v in values]
        highs = [np.nan if v is None or v[1] is None else v[1] for v in values]
        opens = [
            None if v is None else ("low" if v[0] is None else "high" if v[1] is None else None)
            for v in values
        ]
        out[f"{column}__low"] = pd.Series(lows, index=index, dtype="float64")
        out[f"{column}__high"] = pd.Series(highs, index=index, dtype="float64")
        out[f"{column}__open"] = pd.Series(opens, index=index, dtype="string")
    elif kind == "list":
        items = [str(i) for i in spec.get("items", [])]
        for item in items:
            out[item_column(column, item)] = pd.Series(
                [None if v is None else item in v for v in values], index=index, dtype="boolean"
            )
        out[item_column(column, OTHER)] = pd.Series(
            [None if v is None else any(i not in items for i in v) for v in values],
            index=index,
            dtype="boolean",
        )
    elif kind == "boolean_variants":
        out[f"{column}__{kind}"] = pd.Series(values, index=index, dtype="boolean")
    elif kind == "date_text":
        out[f"{column}__{kind}"] = pd.to_datetime(pd.Series(values, index=index, dtype=object))
    else:
        out[f"{column}__{kind}"] = pd.Series(
            [np.nan if v is None else float(v) for v in values], index=index, dtype="float64"
        )
    out[flag_column(column)] = flag
    return out


# ---- candidates ---------------------------------------------------------------------------------

_DIGIT_AND_LETTER = re.compile(r"(?=.*\d)(?=.*[a-z])", re.I)
_SYMBOL = re.compile(r"[$€£¥%]")
_SEPARATORS = (";", "|", ",", "/")


def signals(levels: pd.Series, max_levels: int, min_cell: int) -> list[str]:
    """What makes a text column look structured, from its distinct cells (``levels``: the rows
    of each): digits with letters, a sign of money or percent, a separator repeated inside cells,
    or few levels. It says nothing of which structure: that is for the agent to propose."""
    texts = [str(t) for t in levels.index]
    found: list[str] = []
    if any(_DIGIT_AND_LETTER.search(t) for t in texts):
        found.append("digits_with_letters")
    if any(_SYMBOL.search(t) for t in texts):
        found.append("money_or_percent_sign")
    for sep in _SEPARATORS:
        if sum(int(n) for t, n in levels.items() if sep in str(t)) >= min_cell:
            found.append(f"separator:{sep}")
            break
    if 2 <= len(texts) <= max_levels and found == []:
        nonword = [t for t in texts if not OUTSIDE.search(t)]
        if len(nonword) >= 3:
            found.append("few_levels")
    return found


def grouped(cells: pd.Series, column: str, based_on: list[str], **more: Any) -> list[Any]:
    """The finding ``grouped_numbers`` of a text column whose cells, but the words for a missing
    value, are all numbers with their thousands grouped (``decimal_marks``)."""
    from logos_dataset.findings import make

    texts = cells.astype("string").str.strip().replace("", pd.NA).dropna()
    marks = decimal_marks([t for t in texts.unique() if t.lower() not in MISSING_WORDS])
    if not marks:
        return []
    return [
        make(
            "structured_text",
            "grouped_numbers",
            [column],
            counts={"n_rows": len(texts)},
            statistics={"decimal_marks": marks},
            based_on=based_on,
            **more,
        )
    ]


def candidates(raw: pd.DataFrame, columns: list[str], p: Params, based_on: list[str]) -> list[Any]:
    """A finding ``structured_text_candidate`` for each text column whose cells look structured
    (``signals``), with its levels as the publication rule lets them out: by name with their rows
    when at least ``min_cell`` rows hold them, the rarer ones as counts. The scale library's hint
    rides along when it reads an order. No structure is concluded: the agent proposes one."""
    from logos_dataset.findings import make

    found = []
    for column in columns:
        cells = raw[column]
        if not (pd.api.types.is_string_dtype(cells) or cells.dtype == object):
            continue
        if numbers := grouped(cells, column, based_on):
            found += numbers
            continue
        levels = map_once(cells, _key).dropna().value_counts()
        if levels.empty or (len(levels) > p.max_levels and not _many_structured(levels)):
            continue  # nothing filled, or free text and names
        found_signals = signals(levels, p.max_levels, p.min_cell)
        if not found_signals:
            continue
        named = {str(t): int(n) for t, n in levels.items() if n >= p.min_cell}
        rare = levels[levels < p.min_cell]
        statistics: dict[str, Any] = {"signals": found_signals}
        hint = library_hint(list(named), p.scale_min_levels) if not len(rare) else None
        if hint is not None:
            statistics["hint"] = hint
        found.append(
            make(
                "structured_text",
                "structured_text_candidate",
                [column],
                counts={
                    "n_rows": int(levels.sum()),
                    "n_levels": len(levels),
                    "levels": named,
                    "rare_levels": {"levels": len(rare), "cells": int(rare.sum())},
                },
                statistics=statistics,
                params={"min_cell": p.min_cell, "max_levels": p.max_levels},
                based_on=based_on,
            )
        )
    return found


def _many_structured(levels: pd.Series) -> bool:
    """Whether most distinct cells of a column with many levels hold digits beside text, a sign
    or a separator: a column of amounts or durations, not free text."""
    texts = [str(t) for t in levels.index]
    hits = sum(1 for t in texts if _DIGIT_AND_LETTER.search(t) or _SYMBOL.search(t) or ";" in t)
    return hits * 2 > len(texts)


# ---- a proposal ---------------------------------------------------------------------------------


def propose(
    work: Any,
    column: str,
    kind: str,
    spec: Mapping[str, Any],
    *,
    evidence: str,
    reason: str,
    by: str,
) -> dict[str, Any]:
    """Records the agent's proposal on ``work`` (a ``Cleaning``) as a step ``structure_text``
    waiting for a person, once it passed the check on the column of the Working Revision's
    approved steps.
    The items of a list are those of the exploration rows (``min_cell`` rows each), so the
    confirmation rows never choose them. Refused (``StructureRefused``) with no evidence, or when
    the check fails. Returns the step, the check's counts and the sentences of its card."""
    from logos_dataset.steps import apply_recipe

    if not evidence.strip():
        raise StructureRefused(
            "no_evidence",
            "a structure is proposed with its evidence: the level names, a quote of a document "
            "or the settled data context",
        )
    min_cell = work.p.min_cell
    frame = apply_recipe(work.frame, work.recipe(), work.outcome)
    if column not in frame.columns:
        raise StructureRefused("no_column", f"no column {column}")
    spec = dict(spec)
    validate(column, kind, spec, [str(c) for c in frame.columns])
    if kind == "list":
        spec["items"] = list_items(
            work.exploration(frame)[column], str(spec["separator"]), min_cell
        )
    report = check(frame[column], kind, spec, min_cell)
    sentences = explain(column, kind, spec, report)
    step = work.propose(
        "structure_text",
        [column],
        {"kind": kind, "spec": spec},
        reason=f"{reason} Evidence: {evidence}. " + " ".join(sentences),
        by=by,
    )
    return {"step": step, "check": report, "explanation": sentences}
