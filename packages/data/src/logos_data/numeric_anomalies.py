"""Measurable oddities of numeric columns that code reports, so that no agent has to notice them:
a code that many rows share at an end of a column, far from every other value, values far from
the median or a lopsided middle in one column, two columns that move almost together, and a
column recorded in another unit in some groups of rows or from one point of an ordered column on.

Each function returns names, levels and counts only. A value leaves only when at least five rows
hold it; a relation between a column and another leaves as the fact that they move together, with
no coefficient."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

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


def _code_of(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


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


def _is_pattern_code(
    value: float, side: int, rest: pd.Series, total: int, rows: int, p: Params
) -> bool:
    """A value that looks typed in as a code: nines or a 97/98 sibling (9, 99, 98, 997) above every
    other value, in a small part of the column, or zero below every other value, in any share of
    it: a measure that cannot be 0 (a blood pressure, a glucose) holds 0 as often as it was not
    taken, so no share rules it out. It stands at least ``pattern_gap_steps`` steps of the column's
    own grid (the median gap between neighbouring distinct values) from the next value, so a scale
    or a count that runs on from 0 or up to 99 does not count. Such a code can lie within ten
    spreads. Only a candidate: the researcher's data says whether it is a code."""
    steps = np.diff(np.sort(rest.unique()))
    nearest = float(rest.max() if side > 0 else rest.min())
    if steps.size == 0 or abs(value - nearest) < p.pattern_gap_steps * float(np.median(steps)):
        return False
    if side > 0:
        return (
            rows <= p.pattern_max_share * total
            and value > 0
            and value.is_integer()
            and bool(NINES.match(str(int(value))))
        )
    return value == 0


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
            and not _is_pattern_code(value, side, rest, len(numbers), rows, p)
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
    97/98) above the rest of the column or a zero below it (``_is_pattern_code``). A value inside
    the column's range is
    never a suspect, so a rounded salary with
    higher salaries above it is left alone. A declared missing code is no suspect, and a column
    whose other rows barely vary is left alone. A negative value leaves as its magnitude with
    ``negative`` true."""
    p = p or Params()
    found: list[dict[str, Any]] = []
    for column in numeric:
        if column not in frame.columns or pd.api.types.is_bool_dtype(frame[column]):
            continue
        numbers = _numbers(frame[column])
        codes = [c for c in (_code_of(str(t)) for t in declared.get(column, [])) if c is not None]
        numbers = numbers[~numbers.isin(codes)]
        floor = max(p.min_code_rows, math.ceil(p.min_code_share * len(numbers)))
        for side in (1, -1):
            for value, rows in _stranded(numbers, floor, side, p):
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


def _apart(numbers: pd.Series, p: Params) -> int:
    """How many numbers stand apart from the rest: past Tukey's fence and across an empty stretch
    at least as wide as the middle half of the column. A long tail goes on from the rest with no
    such stretch, so a lopsided column of real values has none; a few rows in another unit, or a
    code just past the largest value, do."""
    ordered = np.sort(numbers.to_numpy(dtype=float))
    first, third = np.quantile(ordered, [0.25, 0.75])
    middle = third - first
    if not middle > 0:
        return 0
    steps = np.diff(ordered) >= p.apart_stretch * middle
    above = np.flatnonzero(steps & (ordered[1:] > third + p.apart_fence * middle))
    below = np.flatnonzero(steps & (ordered[:-1] < first - p.apart_fence * middle))
    return (len(ordered) - 1 - int(above[0]) if len(above) else 0) + (
        int(below[-1]) + 1 if len(below) else 0
    )


def _declared_numbers(declared: Sequence[str]) -> list[float]:
    """The declared missing codes of a column that are numbers."""
    return [c for c in (_code_of(str(t)) for t in declared) if c is not None]


def extreme_values(
    frame: pd.DataFrame,
    numeric: Sequence[str],
    declared: Mapping[str, Sequence[str]],
    distance: float,
    skew_max: float,
    min_cell: int,
    max_columns: int,
    ordinal_max_levels: int = 11,
    *,
    p: Params | None = None,
) -> list[dict[str, Any]]:
    """Numeric columns with values far from the rest or with a lopsided middle, by two robust
    measures that need no assumption of a normal shape. Both are in units of the column's own
    spread, so one setting serves every scale.

    ``n_beyond`` counts the values more than ``distance`` robust spreads from the median (the
    median absolute deviation, scaled to a standard deviation of normal data; see Leys et al.
    2013, J Exp Soc Psychol). ``skew`` is Bowley's quartile skewness, (Q3 + Q1 - 2 Q2) / (Q3 - Q1),
    between -1 and 1; a column is lopsided when its size reaches ``skew_max``. The skew leaves as
    its size with ``negative`` true for a long left tail, because an answer never holds a negative
    number. A column of whole numbers with at most ``ordinal_max_levels`` distinct values is a
    coded scale, whose quartiles sit on a few steps, so it is never lopsided. A column with fewer
    than ``near_copy_rows`` filled rows is left alone. A declared
    missing code and a suspect code (``suspect_codes``) are set aside first, so that a code is
    reported once. ``n_apart`` counts the values an empty stretch parts from the rest (``_apart``).
    At most ``max_columns`` columns are read; a count is None when it lies between 1 and
    ``min_cell - 1``."""
    p = p or Params()
    found: list[dict[str, Any]] = []
    for column in list(numeric)[:max_columns]:
        if column not in frame.columns or pd.api.types.is_bool_dtype(frame[column]):
            continue
        numbers = _without_codes(frame[column], _declared_numbers(declared.get(column, [])), p)
        if len(numbers) < p.near_copy_rows:
            continue
        median = float(numbers.median())
        beyond = int(_far_from_median(numbers, distance).sum())
        q1, q3 = (float(q) for q in numbers.quantile([0.25, 0.75]))
        skew = (q3 + q1 - 2 * median) / (q3 - q1) if q3 > q1 else 0.0
        coded = numbers.nunique() <= ordinal_max_levels and bool((numbers == numbers.round()).all())
        lopsided = abs(skew) >= skew_max and not coded
        apart = _apart(numbers, p)
        if beyond == 0 and apart == 0 and not lopsided:
            continue
        found.append(
            {
                "column": str(column),
                "n_beyond": suppress_counts({"n": beyond}, min_cell)["n"],
                "n_apart": suppress_counts({"n": apart}, min_cell)["n"],
                "skew": round(abs(skew), 2),
                "negative": skew < 0,
                "lopsided": lopsided,
            }
        )
    return found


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


