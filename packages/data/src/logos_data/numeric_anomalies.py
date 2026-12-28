"""Measurable oddities of numeric columns that code reports, so that no agent has to notice them:
a code that many rows share at an end of a column, far from every other value, and rows recorded in
another unit.

Each function returns names, levels and counts only. A value leaves only when at least five rows
hold it."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from logos_data.masks import number_of
from logos_data.params import Params
from logos_data.quality import suppress_counts

#: The thresholds of these checks are fields of ``Params``, which each function takes as ``p``.
# nines and the 97/98 "refused" and "don't know" codes beside them: 9, 99, 98, 997, 999
#: The digits of a code of nines (99, 999, 998, 997): the one pattern of such codes.
NINES = re.compile(r"^9+[78]?$")
MAD_SCALE = 1.4826  # makes the median absolute deviation a standard deviation for normal data
IQR_SCALE = 0.7413  # makes the interquartile range a standard deviation for normal data


def _numbers(series: pd.Series) -> pd.Series:
    """The finite numbers of a column; a cell that is not a number is missing."""
    numbers = pd.to_numeric(series, errors="coerce")
    return numbers[np.isfinite(numbers)].astype(float)


def _spread(values: pd.Series) -> float:
    """The robust spread of a column: the median absolute deviation, or the interquartile range
    when half the rows share one value. Both are scaled to a standard deviation of normal data."""
    mad = float((values - values.median()).abs().median())
    if mad > 0:
        return MAD_SCALE * mad
    return IQR_SCALE * float(values.quantile(0.75) - values.quantile(0.25))


def _lone_negatives(numbers: pd.Series, floor: int, p: Params) -> set[float]:
    """The negative values of a column that is otherwise never negative, when they are few, each
    shared by at least ``floor`` rows and a small part of the column, and the highest stands at
    least ``pattern_gap_steps`` steps of the column's own grid below its lowest other value: they
    look like codes. The -1 of a scale from -1 to 1 is one step from 0, an answer."""
    counts = numbers[numbers < 0].value_counts()
    if (
        counts.empty
        or len(counts) > p.max_negative_codes
        or (counts < floor).any()
        or counts.sum() > p.max_negative_share * len(numbers)
    ):
        return set()
    rest = numbers[numbers >= 0]
    steps = np.diff(np.sort(rest.unique()))
    gap = float(rest.min()) - float(counts.index.max()) if not rest.empty else 0.0
    if steps.size == 0 or gap < p.pattern_gap_steps * float(np.median(steps)):
        return set()
    return {float(v) for v in counts.index}


def _is_pattern_code(value: float, rest: pd.Series, total: int, rows: int, p: Params) -> bool:
    """A value that looks typed in as a code: nines or a 97/98 sibling (9, 99, 98, 997) above every
    other value, in a small part of the column. It stands at least ``pattern_gap_steps`` steps of
    the column's own grid (the median gap between neighbouring distinct values) from the next
    value, so a count that runs on up to 99 does not count. Such a code can lie within ten
    spreads. Only a candidate: the researcher's data says whether it is a code."""
    steps = np.diff(np.sort(rest.unique()))
    gap = value - float(rest.max())
    if steps.size == 0 or gap < p.pattern_gap_steps * float(np.median(steps)):
        return False
    return (
        rows <= p.pattern_max_share * total
        and value > 0
        and value.is_integer()
        and bool(NINES.match(str(int(value))))
    )


def _stranded(numbers: pd.Series, floor: int, side: int, p: Params) -> list[tuple[float, int]]:
    """The values at one end of a column (``side`` 1 the top, -1 the bottom) that each hold at
    least ``floor`` rows and stand more than ``code_distance`` spreads from every other value, or
    are the only negative values of the column, or look typed in as a code
    (``_is_pattern_code``)."""
    found: list[tuple[float, int]] = []
    rest = numbers
    lone = _lone_negatives(numbers, floor, p) if side < 0 else set()
    while not rest.empty:
        value = float(rest.max() if side > 0 else rest.min())
        rows = int((rest == value).sum())
        rest = rest[rest != value]
        if rows < floor or rest.empty:
            break
        spread = _spread(rest)
        nearest = float(rest.max() if side > 0 else rest.min())
        if spread <= 0:
            break
        # a shared negative value below a column that is otherwise never negative is a code,
        # however near it stands: a spread of hundreds hides -99
        far = abs(value - nearest) > p.code_distance * spread
        if (
            value not in lone
            and not far
            and not (side > 0 and _is_pattern_code(value, rest, len(numbers), rows, p))
        ):
            break
        found.append((value, rows))
    return found


def suspect_codes(
    frame: pd.DataFrame,
    numeric: Sequence[str],
    declared: Mapping[str, Sequence[str]],
    min_cell: int,
    *,
    p: Params | None = None,
) -> list[dict[str, Any]]:
    """A value at an end of a column that at least ``min_code_rows`` rows (and ``min_code_share``
    of the filled ones) share, with more than ``code_distance`` robust spreads between it and every
    other value, or that is negative where no other value is, or that is a short row of nines (or
    97/98) above the rest of the column (``_is_pattern_code``). A value inside the column's range
    is never a suspect, so a rounded salary with higher salaries above it is left alone; nor is a
    zero. A declared missing code is no suspect, and a column
    whose other rows barely vary is left alone. A negative value leaves as its magnitude with
    ``negative`` true."""
    p = p or Params()
    found: list[dict[str, Any]] = []
    for column in numeric:
        if column not in frame.columns or pd.api.types.is_bool_dtype(frame[column]):
            continue
        numbers = _numbers(frame[column])
        codes = [c for c in (number_of(str(t)) for t in declared.get(column, [])) if c is not None]
        numbers = numbers[~numbers.isin(codes)]
        floor = max(p.min_code_rows, math.ceil(p.min_code_share * len(numbers)))
        for side in (1, -1):
            for value, rows in _stranded(numbers, floor, side, p):
                if value == 0:  # an amount like any other: its rows are counted, not suspected
                    continue
                found.append(
                    {
                        "column": str(column),
                        "value": abs(value),
                        "negative": value < 0,
                        "n_rows": suppress_counts({"n": rows}, min_cell)["n"],
                    }
                )
    return found


def _without_codes(series: pd.Series, codes: Sequence[float], p: Params) -> pd.Series:
    """The numbers of a column without its declared missing codes and its suspect codes."""
    numbers = _numbers(series)
    numbers = numbers[~numbers.isin(codes)]
    floor = max(p.min_code_rows, math.ceil(p.min_code_share * len(numbers)))
    for side in (1, -1):
        for value, _ in _stranded(numbers, floor, side, p):
            numbers = numbers[numbers != value]
    return numbers


def _far_from_median(numbers: pd.Series, distance: float) -> pd.Series:
    """Which numbers lie more than ``distance`` robust spreads from the median."""
    spread = _spread(numbers)
    if spread <= 0:
        return pd.Series(False, index=numbers.index)
    return (numbers - float(numbers.median())).abs() > distance * spread


def _declared_numbers(declared: Sequence[str]) -> list[float]:
    """The declared missing codes of a column that are numbers."""
    return [c for c in (number_of(str(t)) for t in declared) if c is not None]


def _power(ratio: float, p: Params) -> int | None:
    """The power of ten a ratio measures: ``log10`` of the ratio rounded to a whole number of at
    least one, when the ratio lies within ``scale_tolerance`` of that power."""
    if not ratio > 0 or not math.isfinite(ratio):
        return None
    power = 10 ** round(math.log10(ratio))
    tolerance = 1 + p.scale_tolerance
    if power < 10 or not power / tolerance <= ratio <= power * tolerance:
        return None
    return power


def scaled_rows(
    frame: pd.DataFrame,
    numeric: Sequence[str],
    declared: Mapping[str, Sequence[str]],
    distance: float,
    min_cell: int,
    max_columns: int,
    *,
    p: Params | None = None,
) -> list[dict[str, Any]]:
    """Rows of a positive numeric column recorded in another unit, with no column that names
    them: the values more than ``distance`` robust spreads of the column's logarithm above (or
    below) its median, when at least ``min_cell`` rows and ``min_cell`` distinct values sit there
    (one repeated value is a code, not a unit), the ratio of their median to the rest's lies
    within ``scale_tolerance`` of a power of ten, and once divided by it their median falls in
    the middle half of the rest (between its quartiles): grams among kilograms, thousands among
    units. ``bound`` lies between the two groups, for a conversion of the values past it;
    ``power`` is the factor; ``edges``: the last value of the rest and the first of the moved rows,
    with no row between; ``back_median``: the moved rows' median brought back by ``power``,
    within ``quartiles``, those of the rest."""
    p = p or Params()
    found: list[dict[str, Any]] = []
    for column in list(numeric)[:max_columns]:
        if column not in frame.columns or pd.api.types.is_bool_dtype(frame[column]):
            continue
        numbers = _without_codes(frame[column], _declared_numbers(declared.get(column, [])), p)
        positive = numbers[numbers > 0]
        if len(positive) < p.near_copy_rows:
            continue
        logs = np.log10(positive)
        far = _far_from_median(logs, distance)
        for side, rows in (
            ("above", far & (logs > logs.median())),
            ("below", far & (logs < logs.median())),
        ):
            moved, rest = positive[rows], positive[~far]
            if len(moved) < min_cell or moved.nunique() < min_cell or len(rest) < min_cell:
                continue
            high, low = (moved, rest) if side == "above" else (rest, moved)
            power = _power(float(high.median() / low.median()), p)
            if power is None:
                continue
            back = (
                float(moved.median()) / power if side == "above" else float(moved.median()) * power
            )
            q1, q3 = (float(q) for q in rest.quantile([0.25, 0.75]))
            if not q1 <= back <= q3:
                continue
            # another unit leaves a gap; a tail of real values goes on: the gap between the two
            # groups is the widest of the column, or they are one tail
            ordered = np.sort(logs.to_numpy())
            steps = np.diff(ordered)
            # the step from the last of the rest to the first of the moved rows, read in place
            edge = float(np.log10(rest.max() if side == "above" else moved.max()))
            at = int(np.searchsorted(ordered, edge, side="right")) - 1
            if steps[at] < steps.max():
                continue
            # the last value of the rest and the first of the moved rows: no row lies between
            edges = (
                (float(rest.max()), float(moved.min()))
                if side == "above"
                else (float(rest.min()), float(moved.max()))
            )
            found.append(
                {
                    "column": str(column),
                    "side": side,
                    "n_rows": int(len(moved)),
                    "n_filled": int(len(numbers)),
                    "power": power,
                    "bound": float(f"{math.sqrt(edges[0] * edges[1]):.6g}"),
                    "edges": [float(f"{e:.6g}") for e in edges],
                    "back_median": float(f"{back:.6g}"),
                    "quartiles": [float(f"{q1:.6g}"), float(f"{q3:.6g}")],
                }
            )
    return found
