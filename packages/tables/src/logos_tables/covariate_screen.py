"""The relation of each candidate column with one exposure, for a default adjustment set.

The operation reads the exposure and the candidates, never an outcome: its arguments hold no
outcome column, so no answer can relate a column to a result. Over the rows it reads (with
``rows``, those of the named parts of the split, so a confirmation row stays out; without it every
row) it answers, for each candidate, the two-sided p value of the test of its relation with the
exposure, or the fixed reason it was not tested. Only column names, p values and row counts leave.

The test of a pair is the one the analysis registry gives it: Pearson's correlation of two
numbers, Welch's t test (two groups) or the one-way F test (three or more) of a number across the
levels of a categorical column, Pearson's chi-square of two categorical columns (no continuity
correction)."""

from __future__ import annotations

import math
import warnings
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field
from scipy import stats

from logos_tables.relations import UNKNOWN_COLUMN, Column, Rows, _numbers, _part_rows, _texts

Answer = dict[str, Any]

MOSTLY_MISSING = "mostly_missing"
CONSTANT = "constant"
MANY_LEVELS = "many_levels"
TOO_FEW_ROWS = "too_few_rows"
NO_EXPOSURE_VARIATION = "no_exposure_variation"


class CovariateScreenArgs(BaseModel):
    exposure: Column
    candidates: list[Column]
    min_cell: int = Field(ge=1)  # complete rows a test needs
    max_levels: int = Field(ge=2)  # most levels of a categorical candidate
    filled_min: float = Field(0.5, gt=0, le=1)  # least share of the rows a candidate must fill
    rows: Rows | None = None  # absent: every row of the table


def _cells(frame: pd.DataFrame, column: Column) -> pd.Series:
    return (
        _numbers(frame[column.name], column.missing)
        if column.kind == "numeric"
        else _texts(frame[column.name], column.missing)
    )


def _finite(p: float) -> float | None:
    return float(p) if math.isfinite(p) else None


def _numbers_by_group(number: pd.Series, group: pd.Series) -> float | None:
    parts = [number[group == level].to_numpy(dtype=float) for level in sorted(group.unique())]
    total = sum(len(p) for p in parts)
    if len(parts) < 2 or total - len(parts) < 1:
        return None
    if len(parts) == 2:
        if min(len(p) for p in parts) < 2:
            return None
        if all(p.var(ddof=1) == 0 for p in parts):
            return None
        return _finite(stats.ttest_ind(parts[0], parts[1], equal_var=False).pvalue)
    if sum(((p - p.mean()) ** 2).sum() for p in parts) == 0:
        return None
    return _finite(stats.f_oneway(*parts).pvalue)


def related_p(x: pd.Series, x_numeric: bool, c: pd.Series, c_numeric: bool) -> float | None:
    """The p value of the relation of two aligned columns without a missing cell; ``None`` when
    the test is not defined for them (no spread, a single group, too few rows)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if x_numeric and c_numeric:
            if x.nunique() < 2 or c.nunique() < 2:
                return None
            return _finite(stats.pearsonr(x.to_numpy(float), c.to_numpy(float)).pvalue)
        if x_numeric or c_numeric:
            number, group = (x, c) if x_numeric else (c, x)
            return _numbers_by_group(number, group)
        table = pd.crosstab(x, c)
        if min(table.shape) < 2:
            return None
        return _finite(stats.chi2_contingency(table.to_numpy(), correction=False).pvalue)


def covariate_screen(frame: pd.DataFrame, args: dict[str, Any]) -> Answer:
    """The operation ``covariate_screen``: per candidate, its test p value against the exposure
    (``tests``, with the rows used) or the reason it was left out (``skipped``)."""
    a = CovariateScreenArgs.model_validate(args)
    names = [a.exposure.name, *(c.name for c in a.candidates)]
    if not set(names) <= {str(c) for c in frame.columns}:
        return {"error": UNKNOWN_COLUMN}
    rows = _part_rows(frame, a.rows)
    exposure = _cells(rows, a.exposure)
    x_numeric = a.exposure.kind == "numeric"
    tests: list[Answer] = []
    skipped: list[Answer] = []
    for column in a.candidates:
        values = _cells(rows, column)
        reason = None
        if len(rows) == 0 or values.notna().mean() < a.filled_min:
            reason = MOSTLY_MISSING
        elif values.nunique() < 2:
            reason = CONSTANT
        elif column.kind != "numeric" and values.nunique() > a.max_levels:
            reason = MANY_LEVELS
        elif exposure.nunique() < 2:
            reason = NO_EXPOSURE_VARIATION
        p = None
        if reason is None:
            both = exposure.notna() & values.notna()
            n = int(both.sum())
            if n >= a.min_cell:
                p = related_p(exposure[both], x_numeric, values[both], column.kind == "numeric")
            reason = TOO_FEW_ROWS if n < a.min_cell else (None if p is not None else CONSTANT)
        if reason is not None:
            skipped.append({"column": column.name, "reason": reason})
        else:
            tests.append({"column": column.name, "p_value": p, "n": n})
    return {"covariate_screen": {"exposure": a.exposure.name, "tests": tests, "skipped": skipped}}
