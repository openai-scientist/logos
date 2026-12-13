"""The scorer's own replay of what the platform does to a table, from its public description: the
bench imports no code of the system, and the platform hands out no row. So the Intake's table and
the recipe of a clean version are built again here, and checked against what the platform states
(the unreadable cells of each column) before any score rests on them.

- Intake: a cell of a column typed ``integer`` or ``float`` that is no number written back the way
  the column writes numbers (``"007"``, ``"1,5"``, ``"N/A"``) is empty in the table, its text kept
  in the ledger; an empty cell is missing.
- Recipe: the steps of the catalogue, applied to the table without the outcome. A step of another
  kind cannot be replayed: ``Unreplayable``."""

from __future__ import annotations

import io
from collections.abc import Mapping
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

NUMBER_TYPES = ("integer", "float")


class Unreplayable(ValueError):
    """A step the scorer cannot apply by itself."""


def key(value: Any) -> str | None:
    """A cell as text: a whole number in its short form, text without edge spaces."""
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


def intake_cell(text: str, kind: str) -> float | None:
    """The number a cell holds in a column of this type, or None when its text is kept apart."""
    try:
        number = float(text)
    except ValueError:
        return None
    if kind == "integer":
        return number if number.is_integer() and str(int(number)) == text else None
    return number if repr(number) == text or key(number) == text else None


def intake(data: bytes, types: Mapping[str, str]) -> tuple[pd.DataFrame, dict[str, int]]:
    """The typed table of a CSV file and the unreadable cells of each column."""
    text = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False)
    frame, unreadable = pd.DataFrame(index=text.index), {}
    for column in text.columns:
        kind = types.get(column, "text")
        if kind not in NUMBER_TYPES:
            frame[column] = text[column].where(text[column] != "")
            continue
        values = [None if t == "" else intake_cell(t, kind) for t in text[column]]
        lost = sum(1 for t, v in zip(text[column], values, strict=True) if t != "" and v is None)
        if lost:
            unreadable[column] = lost
        frame[column] = pd.Series(values, index=text.index, dtype="float64")
    return frame, unreadable


def _numbers(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        return series.astype("float64")
    return pd.to_numeric(series.astype("string").str.strip(), errors="coerce").astype("float64")


def _day(text: str | None, formats: list[str]) -> str | None:
    """The one day ``text`` reads as under the formats, ``YYYY-MM-DD``; a text read as no day or
    as two cannot be replayed (the platform refuses such a step)."""
    if text is None:
        return None
    days = set()
    for form in formats:
        try:
            days.add(datetime.strptime(text, form).date().isoformat())
        except ValueError:
            continue
    if len(days) != 1:
        raise Unreplayable(f"a parse_date step reads a cell as {len(days)} days")
    return days.pop()


def _step(frame: pd.DataFrame, kind: str, columns: list[str], params: Mapping[str, Any]):
    out = frame.copy()
    if kind == "drop_duplicates":
        return frame.loc[~frame[columns].duplicated(keep="first")]
    for name in columns:
        cells = frame[name]
        if kind == "to_missing":
            codes = {key(v) for v in params["values"]}
            hit = cells.map(key).isin(codes).to_numpy()
            out[name] = cells.mask(hit)
            if params.get("reason"):  # the flag the platform writes beside the column
                out[f"{name}__{params['reason']}"] = hit
        elif kind == "flag_value":
            hit = cells.map(key).eq(key(params["value"])).to_numpy()
            out[params["flag"]] = hit
            out[name] = cells.mask(hit)
        elif kind == "map_values":
            mapping = {str(k): v for k, v in params["mapping"].items()}
            out[name] = [mapping.get(key(c), c if key(c) is not None else None) for c in cells]
        elif kind == "cast" and params["to"] != "text":
            out[name] = _numbers(cells)
        elif kind in ("cast", "normalize_text"):
            text = cells.map(key).astype("string").str.replace(r"\s+", " ", regex=True)
            if params.get("case") == "lower":
                text = text.str.lower()
            out[name] = text.where(text != "")
        elif kind == "convert_units":
            numbers, hit = _numbers(cells), pd.Series(True, index=cells.index)
            if params.get("above") is None and params.get("below") is None:
                out[name] = numbers * float(params["factor"])
                continue
            if params.get("above") is not None:
                hit &= numbers > float(params["above"])
            if params.get("below") is not None:
                hit &= numbers < float(params["below"])
            out[name] = cells.astype(object).mask(hit, numbers * float(params["factor"]))
        elif kind == "clip":
            out[name] = _numbers(cells).clip(lower=params.get("lower"), upper=params.get("upper"))
        elif kind == "parse_date":
            days = [_day(key(c), params["formats"]) for c in cells]
            out[name] = pd.Series(days, index=cells.index, dtype="string")
        elif kind == "structure_text":
            continue  # the column stays as it is; what is read goes to new columns, not scored
        elif kind == "fill_mean":
            out[name] = _numbers(cells).fillna(_numbers(cells).mean())
        else:
            raise Unreplayable(f"the scorer cannot replay a step of kind {kind}")
    return out


def recipe(frame: pd.DataFrame, steps: list[Mapping[str, Any]], outcome: str | None):
    """The steps applied in order, each to the table without the outcome; a step on the outcome
    alone sees only it."""
    out = frame
    for step in steps:
        kind, columns, params = step["kind"], list(step["columns"]), step.get("params") or {}
        if columns == [outcome]:
            out = out.assign(**{outcome: _step(out[columns], kind, columns, params)[outcome]})
            continue
        hidden = out.drop(columns=[outcome]) if outcome in out.columns else out
        absent = [c for c in columns if c not in hidden.columns]
        if absent:
            raise Unreplayable(f"a {kind} step works on {absent[0]}, a column not replayed")
        changed = _step(hidden, kind, columns, params)
        if outcome in out.columns:
            changed = changed.assign(**{outcome: out.loc[changed.index, outcome]})
        out = changed
    return out
