"""The aggregates a twin of a table is built from: the distribution of each asked column within
a population, the number of rows of that population with every asked cell filled, and the rank
correlations among a subset of the columns.

What leaves the operation, and why. A numeric column leaves as 99 quantiles (1% to 99%), a mean
and a spread. With at least ``MIN_QUANTILE_ROWS`` filled values the quantiles are those of the
values. With fewer, 99 quantiles of the values would pin down each value, so the sorted values are
cut into ``blocks`` of at least ``min_cell`` values each, and the quantiles join the block means
placed at the middle of their blocks; no number that leaves then rests on fewer than ``min_cell``
rows, and the mean and the spread leave to three significant digits. A column with fewer than
two such blocks answers an error. The smallest and the largest value never leave, because one row
alone is an extreme. A categorical column leaves as
its level labels with their counts; a level that fewer than ``min_cell`` rows hold has no label and
joins one merged group. That group always holds at least ``min_cell`` rows: when the rare levels
hold fewer, the smallest shown level joins them, so the group count cannot be subtracted from the
total to find a rare level. A cell is read as the analysis reads it: stripped, a stored number
``1.0`` equal to ``1``, and a missing code of the column spec counted as missing. A correlation
leaves as a rounded rank coefficient, and as nothing when fewer than ``min_cell`` rows hold both
columns. With ``exposure_fit`` the answer also holds one rounded R squared: that of an exposure on
the other columns it names (categorical ones as indicators), all of them among ``related``. No row,
no cell of a single row and no relation to any column
outside ``related`` leaves. A population or a complete-case set with fewer than ``min_cell`` rows
answers with an error.

Which rows. With ``rows`` the answer reads only the rows of the named parts of the exploration
split, chosen before the population filter, so a release can leave the confirmation rows out;
without it every row of the table is read."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from logos_tables.masks import number_text
from logos_tables.split import LEGACY_COPY_RULE, PART_NAMES, split_labels

Answer = dict[str, Any]

#: The quantile levels of a numeric column: 0.01 to 0.99.
QUANTILE_LEVELS = [round(i / 100, 2) for i in range(1, 100)]
UNKNOWN_COLUMN = "a column of the request is not in the table"
TOO_FEW_ROWS = "the population has fewer than min_cell rows"
TOO_FEW_VALUES = (
    "a numeric column holds fewer than twice min_cell filled values in the population, so no "
    "distribution of it can leave without showing single values"
)
DECIMALS = 6
#: Fewest filled values for which the quantiles of the values leave. With fewer, 99 interpolated
#: quantiles to six decimals pin down the order statistics, the smallest and the largest included,
#: so the quantiles of block means leave instead.
MIN_QUANTILE_ROWS = 100


class Column(BaseModel):
    name: str
    kind: Literal["numeric", "categorical"]
    levels: list[str] = []  # the order of a categorical column; empty: most frequent first
    missing: list[str | int | float] = []  # codes whose cells count as missing


class Filter(BaseModel):
    """Rows kept: those whose cell is one of ``levels`` and, when bounds are given, a number
    within them (both ends included)."""

    variable: str
    levels: list[str] = []
    min: float | None = None
    max: float | None = None


class Rows(BaseModel):
    """The parts of the exploration split the answer reads: the rows whose label (from
    ``split_labels`` of the table's length, the file's sha256, the fractions and, for a split by
    unit, the ``unit_column``; the table itself tells the copies) is in ``parts``."""

    seed_sha256: str
    fractions: dict[str, float]
    unit_column: str | None = None  # absent: the split drew every row on its own
    outcomes: list[str] = []  # the columns the split left out when it told the copies
    copy_rule: str | None = None  # the rule that drew the split; absent: the legacy rule
    parts: list[Literal["exploration", "confirmation", "reserve"]]


class ExposureFit(BaseModel):
    """The linear fit of one exposure on covariates whose R squared the answer states. Every
    name is a column of ``related``, so no outcome is read."""

    exposure: str
    covariates: list[str]


class RelationsArgs(BaseModel):
    columns: list[Column]
    related: list[str] = []
    exposure_fit: ExposureFit | None = None
    population: list[Filter] = []
    # a count only: how many complete rows these filters keep, under ``complete_within``
    complete_within: list[Filter] = []
    min_cell: int = Field(ge=1)
    max_levels: int = Field(ge=2)
    rows: Rows | None = None  # absent: every row of the table


def _code_text(code: str | int | float) -> str:
    return number_text(float(code)) if isinstance(code, (int, float)) else str(code).strip()


def _is_number(code: str | int | float) -> bool:
    try:
        float(code)
    except ValueError:
        return False
    return True


def _alias(text: str) -> str:
    """A number written as text in its short form (``1.0`` is ``1``); other text as it is."""
    try:
        return number_text(float(text))
    except (ValueError, OverflowError):
        return text


def _texts(series: pd.Series, missing: list[str | int | float]) -> pd.Series:
    """The cells as stripped text; an empty cell, a missing cell and a missing code are NaN. A
    stored number ``7.0`` is ``7``. The same reading as ``logos_analysis.frame``, which this
    package cannot import (that package imports this one)."""
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        mapping = {u: number_text(float(u)) for u in series.dropna().unique()}
        text = series.map(mapping).astype(object)
    else:
        text = series.map(lambda x: np.nan if pd.isna(x) else str(x).strip()).astype(object)
    text = text.mask(text == "")
    if missing:
        coded = text.isin({_code_text(c) for c in missing})
        numbers = [float(c) for c in missing if _is_number(c)]
        if numbers:
            coded = coded | pd.to_numeric(text, errors="coerce").isin(numbers)
        text = text.mask(coded)
    return text


def _numbers(series: pd.Series, missing: list[str | int | float]) -> pd.Series:
    numbers = pd.to_numeric(_texts(series, missing), errors="coerce").astype(float)
    return numbers.mask(~np.isfinite(numbers))


class MissingUnit(ValueError):
    """The split is by a unit column the table lacks."""


def _part_rows(frame: pd.DataFrame, rows: Rows | None) -> pd.DataFrame:
    """The rows of the named parts; every row when none are named. ``MissingUnit`` when the
    split is by a unit column the table lacks."""
    if rows is None:
        return frame
    if rows.unit_column is not None and rows.unit_column not in frame.columns:
        raise MissingUnit(f"the split is by unit {rows.unit_column}, a column the table lacks")
    units = None if rows.unit_column is None else frame[rows.unit_column]
    labels = split_labels(
        len(frame),
        rows.seed_sha256,
        rows.fractions,
        units,
        frame,
        rows.outcomes,
        rows.copy_rule or LEGACY_COPY_RULE,
    )
    wanted = [code for code, name in PART_NAMES.items() if name in rows.parts]
    return frame[np.isin(labels, wanted)]


def _population(frame: pd.DataFrame, a: RelationsArgs, filters: list[Filter]) -> pd.DataFrame:
    keep = pd.Series(True, index=frame.index)
    codes = {c.name: c.missing for c in a.columns}
    for f in filters:
        cells = frame[f.variable]
        missing = codes.get(f.variable, [])
        if f.levels:
            wanted = {_alias(_code_text(v)) for v in f.levels}
            aliased = _texts(cells, missing).map(lambda t: t if pd.isna(t) else _alias(t))
            keep &= aliased.isin(wanted)
        if f.min is not None or f.max is not None:
            values = _numbers(cells, missing)
            keep &= values.notna()
            if f.min is not None:
                keep &= values >= f.min
            if f.max is not None:
                keep &= values <= f.max
    return frame[keep]


def _round(value: float) -> float:
    return round(float(value), DECIMALS)


def _block_quantiles(present: np.ndarray, min_cell: int) -> tuple[list[float], int]:
    """The 99 quantiles of the means of the sorted values cut into blocks of at least
    ``min_cell`` values (as even as can be), each mean at the share of the rows below its block's
    middle, and the number of blocks. Every quantile is a mix of two block means, so none rests on
    fewer than ``min_cell`` rows; below the first middle and above the last the end means hold."""
    ordered = np.sort(present)
    n = len(ordered)
    blocks = n // min_cell
    edges = np.linspace(0, n, blocks + 1).round().astype(int)
    means = [float(ordered[a:b].mean()) for a, b in zip(edges[:-1], edges[1:], strict=True)]
    middles = [(a + b) / 2 / n for a, b in zip(edges[:-1], edges[1:], strict=True)]
    return [_round(v) for v in np.interp(QUANTILE_LEVELS, middles, means)], blocks


def _numeric(values: pd.Series, min_cell: int) -> Answer:
    present = values.dropna().to_numpy(dtype=float)
    out: Answer = {
        "kind": "numeric",
        "n_missing": int(len(values) - len(present)),
        "quantiles": None,
        "mean": None,
        "sd": None,
        "integer": bool(len(present) > 0 and np.all(np.mod(present, 1) == 0)),
    }
    if len(present) < MIN_QUANTILE_ROWS:
        if len(present) >= 2 * min_cell:
            points, blocks = _block_quantiles(present, min_cell)
            out["quantiles"] = {"levels": QUANTILE_LEVELS, "values": points}
            out["blocks"] = blocks
            out["mean"] = float(f"{present.mean():.3g}")
            out["sd"] = float(f"{present.std(ddof=1):.3g}")
        return out
    points = np.quantile(present, QUANTILE_LEVELS)
    out["quantiles"] = {"levels": QUANTILE_LEVELS, "values": [_round(v) for v in points]}
    # three significant digits: an exact mean with the quantiles solves for the order statistics
    out["mean"] = float(f"{present.mean():.3g}")
    out["sd"] = _round(present.std(ddof=1))
    return out


def _level_order(counts: pd.Series, given: list[str], min_cell: int, max_levels: int) -> list[str]:
    """The labels that may show, in order: the given levels that at least ``min_cell`` rows hold,
    then the others by descending count (ties by label); at most ``max_levels``. A given level
    that fewer rows hold, none included, does not show, so the answer never tells whether a
    given value is in the table."""
    shown: list[str] = []
    for level in given:
        n = int(counts.get(level, 0))
        if n >= min_cell and level not in shown:
            shown.append(level)
    rest = sorted(
        (str(k) for k, n in counts.items() if n >= min_cell and k not in shown),
        key=lambda k: (-int(counts[k]), k),
    )
    return (shown + rest)[:max_levels]


def _categorical(values: pd.Series, column: Column, a: RelationsArgs) -> tuple[Answer, pd.Series]:
    """The answer for one categorical column, and its codes (the index in the shown order, the
    merged levels sharing the next code after the shown ones; missing stays missing)."""
    values = _texts(values, column.missing)
    text = values.dropna()
    counts = text.value_counts()
    shown = _level_order(counts, column.levels, a.min_cell, a.max_levels)
    total = int(counts[~counts.index.isin(shown)].sum())
    while 0 < total < a.min_cell:
        # a small merged group would give its size away as the rows left over: a shown level joins
        joinable = [k for k in shown if int(counts.get(k, 0)) > 0]
        if not joinable:
            break
        smallest = min(reversed(joinable), key=lambda k: int(counts[k]))
        shown.remove(smallest)
        total += int(counts[smallest])
    hidden = counts[~counts.index.isin(shown)]
    merged = {"levels": int(len(hidden)), "count": total} if len(hidden) else None
    out: Answer = {
        "kind": "categorical",
        "n_missing": int(len(values) - len(text)),
        "levels": [{"label": k, "count": int(counts.get(k, 0))} for k in shown],
        "merged": merged,
    }
    code = {k: i for i, k in enumerate(shown)}
    codes = values.map(lambda v: np.nan if pd.isna(v) else code.get(v, len(shown)))
    return out, codes.astype(float)


def _spearman(x: pd.Series, y: pd.Series) -> float | None:
    rx, ry = x.rank(method="average").to_numpy(), y.rank(method="average").to_numpy()
    if rx.std() == 0 or ry.std() == 0:
        return None
    return _round(np.corrcoef(rx, ry)[0, 1])


def _correlation(coded: dict[str, pd.Series], related: list[str], a: RelationsArgs) -> Answer:
    matrix: list[list[float | None]] = []
    n_min: int | None = None
    for i, first in enumerate(related):
        row: list[float | None] = []
        for j, second in enumerate(related):
            if i == j:
                row.append(1.0)
                continue
            both = coded[first].notna() & coded[second].notna()
            n = int(both.sum())
            n_min = n if n_min is None else min(n_min, n)
            row.append(
                _spearman(coded[first][both], coded[second][both]) if n >= a.min_cell else None
            )
        matrix.append(row)
    if n_min is None:  # fewer than two columns: no pair
        n_min = int(coded[related[0]].notna().sum()) if related else 0
    return {"columns": related, "matrix": matrix, "n_min": n_min, "method": "spearman"}


def exposure_r2(
    exposure: pd.Series, covariates: dict[str, pd.Series], numeric: dict[str, bool]
) -> tuple[float, int] | None:
    """The R squared of the linear fit of ``exposure`` on ``covariates`` with an intercept, and the
    complete rows it used. A numeric covariate enters as its value, any other as one indicator per
    level but the first. ``None`` when the exposure has no spread or no row is complete. The VIF of
    the exposure is ``1 / (1 - R squared)``: the factor by which its covariates inflate the
    variance of its coefficient in a linear model."""
    complete = exposure.notna()
    for values in covariates.values():
        complete &= values.notna()
    y = exposure[complete].to_numpy(dtype=float)
    if len(y) == 0 or y.std() == 0:
        return None
    parts = [np.ones((len(y), 1))]
    for name, values in covariates.items():
        kept = values[complete]
        if numeric[name]:
            parts.append(kept.to_numpy(dtype=float).reshape(-1, 1))
        else:
            parts.append(pd.get_dummies(kept, drop_first=True).to_numpy(dtype=float))
    design = np.hstack(parts)
    beta = np.linalg.lstsq(design, y, rcond=None)[0]
    residual = float(np.sum((y - design @ beta) ** 2))
    total = float(np.sum((y - y.mean()) ** 2))
    return min(1.0, max(0.0, 1.0 - residual / total)), int(len(y))


def _exposure_answer(coded: dict[str, pd.Series], a: RelationsArgs) -> Answer | None:
    """The ``exposure_r2`` answer, or ``None`` when no fit was asked. ``r2`` is ``None`` when the
    exposure is not numeric, or the complete rows number fewer than ``min_cell`` more than the
    fitted terms (a fit with as many terms as rows would give the rows away)."""
    fit = a.exposure_fit
    if fit is None:
        return None
    numeric = {c.name: c.kind == "numeric" for c in a.columns}
    out: Answer = {"exposure": fit.exposure, "r2": None, "n": 0}
    if not numeric[fit.exposure]:
        return out
    covariates = {name: coded[name] for name in fit.covariates}
    result = exposure_r2(coded[fit.exposure], covariates, numeric)
    if result is None:
        return out
    terms = 1 + sum(
        1 if numeric[n] else max(0, int(coded[n].nunique()) - 1) for n in fit.covariates
    )
    r2, n = result
    out["n"] = n
    if n - terms >= a.min_cell:
        out["r2"] = _round(r2)
    return out


def relations(frame: pd.DataFrame, args: dict[str, Any]) -> Answer:
    a = RelationsArgs.model_validate(args)
    names = [c.name for c in a.columns]
    wanted = {*names, *a.related, *(f.variable for f in [*a.population, *a.complete_within])}
    if not wanted <= {str(c) for c in frame.columns} or not set(a.related) <= set(names):
        return {"error": UNKNOWN_COLUMN}
    if a.exposure_fit is not None and not {
        a.exposure_fit.exposure,
        *a.exposure_fit.covariates,
    } <= set(a.related):
        return {"error": UNKNOWN_COLUMN}
    rows = _population(_part_rows(frame, a.rows), a, a.population)
    if len(rows) < a.min_cell:
        return {"error": TOO_FEW_ROWS}
    columns: Answer = {}
    coded: dict[str, pd.Series] = {}
    for column in a.columns:
        if column.kind == "numeric":
            values = _numbers(rows[column.name], column.missing)
            if int(values.notna().sum()) < min(MIN_QUANTILE_ROWS, 2 * a.min_cell):
                return {"error": TOO_FEW_VALUES}
            columns[column.name] = _numeric(values, a.min_cell)
            coded[column.name] = values
        else:
            columns[column.name], coded[column.name] = _categorical(rows[column.name], column, a)
    whole = pd.DataFrame(coded, index=rows.index).notna().all(axis=1)
    filled = int(whole.sum())
    if filled < a.min_cell:
        return {"error": TOO_FEW_ROWS}
    within: Answer = {}
    if a.complete_within:
        kept = int(whole.loc[_population(rows, a, a.complete_within).index].sum())
        if kept < a.min_cell:
            return {"error": TOO_FEW_ROWS}
        within = {"complete_within": kept}
    fitted = _exposure_answer(coded, a)
    return {
        "n": int(len(rows)),
        "complete": filled,
        **within,
        "columns": columns,
        "correlation": _correlation(coded, a.related, a),
        **({} if fitted is None else {"exposure_r2": fitted}),
    }
