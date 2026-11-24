"""How much of one column lies between the units of a repeated column.

The operation reads one column and the column that names the units, never a second variable: its
arguments hold no other column, so no answer can relate two columns. Over the rows it reads (with
``rows``, those of the named parts of the split, so a confirmation row stays out; without it every
row) it answers the number of units, the number of rows and the intraclass correlation of the
column: the share of its variance that lies between units. Only counts and that share leave.

The estimator is the one-way analysis of variance estimator for groups of unequal size
(Donner 1986; Wu, Crespi and Wong 2012): (MSB - MSW) / (MSB + (n0 - 1) MSW), with n0 the adjusted
mean group size. A categorical column is read as the indicators of its levels, whose mean squares
are summed; a column with two levels gives the intraclass correlation of the indicator of either.
A share below zero is reported as zero."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from logos_tables.relations import (
    DECIMALS,
    UNKNOWN_COLUMN,
    Column,
    Rows,
    _numbers,
    _part_rows,
    _texts,
)

Answer = dict[str, Any]

TOO_FEW_ROWS = "too_few_rows"
CONSTANT = "constant"
MANY_LEVELS = "many_levels"


class UnitIccArgs(BaseModel):
    column: Column
    unit: str  # the column whose values name the units
    max_levels: int = Field(ge=2)  # most levels of a categorical column
    rows: Rows | None = None  # absent: every row of the table


def _mean_squares(values: np.ndarray, codes: np.ndarray, units: int) -> tuple[float, float]:
    """The between-unit and within-unit mean squares of ``values`` grouped by ``codes``."""
    sizes = np.bincount(codes, minlength=units).astype(float)
    means = np.bincount(codes, weights=values, minlength=units) / sizes
    grand = float(values.mean())
    between = float((sizes * (means - grand) ** 2).sum())
    within = float(((values - means[codes]) ** 2).sum())
    return between / (units - 1), within / (len(values) - units)


def intraclass(columns: list[np.ndarray], codes: np.ndarray, units: int) -> float | None:
    """The intraclass correlation of the columns taken together (one column: its own), or None
    when none of them varies."""
    total = len(codes)
    sizes = np.bincount(codes, minlength=units).astype(float)
    adjusted = (total - float((sizes**2).sum()) / total) / (units - 1)
    between = within = 0.0
    for values in columns:
        b, w = _mean_squares(values, codes, units)
        between, within = between + b, within + w
    denominator = between + (adjusted - 1.0) * within
    if between + within == 0.0 or denominator <= 0.0:
        return None
    return min(1.0, max(0.0, (between - within) / denominator))


def unit_icc(frame: pd.DataFrame, args: dict[str, Any]) -> Answer:
    """The operation ``unit_icc``: the units, the rows and the intraclass correlation of one
    column, or the fixed reason it is not defined."""
    a = UnitIccArgs.model_validate(args)
    if not {a.column.name, a.unit} <= {str(c) for c in frame.columns}:
        return {"error": UNKNOWN_COLUMN}
    rows = _part_rows(frame, a.rows)
    unit = _texts(rows[a.unit], [])
    if a.column.kind == "numeric":
        cells = _numbers(rows[a.column.name], a.column.missing)
    else:
        cells = _texts(rows[a.column.name], a.column.missing)
    kept = unit.notna() & cells.notna()
    codes, labels = pd.factorize(unit[kept])
    units = len(labels)
    answer: Answer = {
        "column": a.column.name,
        "unit": a.unit,
        "n_units": units,
        "n_rows": len(codes),
    }
    if units < 2 or len(codes) <= units:
        return {"unit_icc": {**answer, "reason": TOO_FEW_ROWS}}
    if a.column.kind == "numeric":
        indicators = [cells[kept].to_numpy(dtype=float)]
    else:
        levels = cells[kept]
        if levels.nunique() > a.max_levels:
            return {"unit_icc": {**answer, "reason": MANY_LEVELS}}
        indicators = [(levels == level).to_numpy(dtype=float) for level in sorted(levels.unique())]
    share = intraclass(indicators, np.asarray(codes), units)
    if share is None:
        return {"unit_icc": {**answer, "reason": CONSTANT}}
    return {"unit_icc": {**answer, "icc": round(share, DECIMALS)}}
