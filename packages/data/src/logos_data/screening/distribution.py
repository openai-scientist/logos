"""The shape of each measured column and the defects a shape can show: too many zeros, values piled
at an end of the scale, numbers rounded by hand, a rare class, levels with few rows.

A shape says how the numbers lie, never what they mean. A count starts at 0 or 1 in whole numbers;
a bounded column is a share, a percent with decimals, a scale of whole numbers from 1 with every
step used, or a column whose bounds the caller declared."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import nbinom

from logos_data.screening.model import DECIMALS, Found, Hit, Table, shown_share

CONTINUOUS = "continuous"
COUNT = "count"
ZERO_INFLATED = "zero_inflated"
BOUNDED = "bounded"
_START_SIZES = (1.0, 30.0)  # starting dispersions of the fit; the better fit of the two is kept
_LOG_SIZE = (-5.0, 12.0)  # bounds of the log dispersion: e**12 is a Poisson for any table
_ROUNDED_SHARE = 0.99  # share of a column's values that must sit on a grid of decimals
_MAX_DECIMALS = 4
_GRID_TOLERANCE = 1e-9
_RELATIVE_TOLERANCE = 1e-12  # thousands of float steps of the scaled value, far below one unit


def _rounded(value: float) -> float:
    return round(float(value), DECIMALS)


def _filled(table: Table, column: str) -> np.ndarray:
    return table.frame[column].dropna().to_numpy(dtype=float)


def expected_zero_share(values: np.ndarray) -> float | None:
    """The share of zeros a negative binomial would have, fitted by maximum likelihood to the
    values above zero alone (a zero-truncated fit), so that extra zeros cannot inflate the
    dispersion that is meant to explain them. None with fewer than two distinct values above
    zero."""
    levels, sizes = np.unique(values[values > 0].astype(np.int64), return_counts=True)
    if len(levels) < 2:
        return None
    return _zero_truncated_zero_share(levels.tobytes(), sizes.tobytes())


@lru_cache(maxsize=512)
def _zero_truncated_zero_share(level_bytes: bytes, size_bytes: bytes) -> float:
    """The fit of ``expected_zero_share`` for one histogram of the values above zero. The fit reads
    nothing but the histogram, and a screening that runs again on the same column fits the same
    one, so the result is kept."""
    levels = np.frombuffer(level_bytes, dtype=np.int64)
    sizes = np.frombuffer(size_bytes, dtype=np.int64)

    def zero(theta: np.ndarray) -> float:
        mu, size = np.exp(theta)
        return float(nbinom.pmf(0, size, size / (size + mu)))

    def loss(theta: np.ndarray) -> float:
        mu, size = np.exp(theta)
        fitted = nbinom.logpmf(levels, size, size / (size + mu))
        return -float((sizes * (fitted - np.log1p(-min(zero(theta), 1 - 1e-12)))).sum())

    start = float(np.log(np.average(levels, weights=sizes)))
    fits = [
        minimize(
            loss,
            np.array([start, np.log(s)]),
            method="L-BFGS-B",
            bounds=[(-12.0, 25.0), _LOG_SIZE],
        )
        for s in _START_SIZES
    ]
    return zero(min(fits, key=lambda f: f.fun).x)


def _zero_inflated(values: np.ndarray, whole: bool, table: Table) -> bool:
    a = table.args
    zeros = int((values == 0).sum())
    if zeros < a.min_cell or values.min() < 0:
        return False
    share = zeros / len(values)
    if not whole:
        return share >= a.zero_share_min
    expected = expected_zero_share(values)
    return expected is not None and share - expected >= a.zero_excess_min


def _shape(values: np.ndarray, column: str, table: Table) -> str | None:
    a = table.args
    distinct = np.unique(values)
    if len(distinct) < 3:
        return None
    if column in a.bounds:
        return BOUNDED
    low, high = float(distinct[0]), float(distinct[-1])
    whole = bool((values == np.round(values)).all())
    if _zero_inflated(values, whole, table):
        return ZERO_INFLATED
    if low >= 0 and (high <= 1 or (high == 100 and not whole)):
        return BOUNDED
    if whole and low in (0.0, 1.0):
        scale = low == 1.0 and high <= a.ordinal_max_levels and len(distinct) == int(high)
        return BOUNDED if scale else COUNT
    return CONTINUOUS


def shapes(table: Table) -> dict[str, str]:
    """The shape of each numeric measured column with at least three distinct values."""
    found = {c: _shape(_filled(table, c), c, table) for c in table.numeric}
    return {c: kind for c, kind in found.items() if kind is not None}


def zero_inflation(table: Table) -> list[Found]:
    """Each column of the shape ``zero_inflated``: a count with at least ``zero_excess_min`` more
    zeros than the fit to its values above zero gives, or a column with decimals and at least
    ``zero_share_min`` zeros."""
    found: list[Found] = []
    for column, kind in table.shapes.items():
        if kind == ZERO_INFLATED:
            values = _filled(table, column)
            zeros = int((values == 0).sum())
            counts = {"n_rows": len(values), "n_zero": zeros}
            share = shown_share(zeros, len(values), table.args.min_cell)
            statistic = {"name": "zero_share", "value": share}
            found.append(Hit([column], counts, statistic))
    return found


def floor_ceiling(table: Table) -> list[Found]:
    """Each end of a column with at least ``floor_ceiling_min_levels`` distinct values that at least
    ``floor_ceiling_share`` of its rows hold: the declared bound or the observed end. The share is
    a rule of thumb for the lowest or highest possible score of a questionnaire (Terwee et al.
    2007, J Clin Epidemiol, after McHorney and Tarlov 1995); an observed end only stands in for
    that score. An end is also reported when the data itself shows a pile there: more than one
    row holds it and it holds more rows than any other value of the column (a value capped at a
    limit, such as a top-coded price, piles there whatever its share). A zero already reported as
    zero inflation is not reported again.

    An outcome with more than two distinct values is reported at each end it holds and at a zero
    inside its range whatever its share and number of levels: a few rows at an end of the outcome
    change what it can show. The end must be a pile: a declared bound, or an observed end that
    more than one row holds, because the one row at the lowest value of a continuous column is
    no floor. A column of two values or fewer is never read: it is two groups."""
    a = table.args
    found: list[Found] = []
    for column in table.numeric:
        values = _filled(table, column)
        outcome = column in a.outcomes
        distinct, counts = np.unique(values, return_counts=True)
        levels = len(distinct)
        # the most rows one value holds, and whether a single value holds them
        top = int(counts.max()) if levels else 0
        alone = levels > 0 and int((counts == top).sum()) == 1
        if levels <= 2 or (not outcome and levels < a.floor_ceiling_min_levels):
            continue  # two values are two groups: a share at an end says nothing of a scale
        low, high = a.bounds.get(column, (float(values.min()), float(values.max())))
        for name, end in (("floor_share", low), ("ceiling_share", high)):
            if name == "floor_share" and end == 0 and table.shapes.get(column) == ZERO_INFLATED:
                continue
            at = int((values == end).sum())
            piled = at > 1 or (at > 0 and column in a.bounds)
            mode = at > 1 and at == top and alone  # the end is the column's one most common value
            if at / len(values) >= a.floor_ceiling_share or mode or (outcome and piled):
                counts = {"n_rows": len(values), "n_at_end": at}
                found.append(
                    Hit(
                        [column],
                        counts,
                        {"name": name, "value": shown_share(at, len(values), a.min_cell)},
                    )
                )
        zeros = int((values == 0).sum())
        if outcome and zeros > 0 and low < 0 < high:
            counts = {"n_rows": len(values), "n_zero": zeros}
            share = shown_share(zeros, len(values), a.min_cell)
            found.append(Hit([column], counts, {"name": "zero_share", "value": share}))
    return found


def whipple(values: np.ndarray) -> tuple[float, int] | None:
    """Whipple's index over the last digit of a column on a grid of up to four decimals: five times
    the share of the values ending in 0 or 5, so 1 means no preference and 5 means nothing else.
    A zero says nothing about rounding and is left out, and so are the two ends of the column: a
    pile at a floor or a ceiling is one repeated value, not a preference for a digit. None when the
    values lie on no such grid."""
    numbers = values[(values != 0) & (values != values.min()) & (values != values.max())]
    if len(numbers) == 0:
        return None
    for decimals in range(_MAX_DECIMALS + 1):
        scaled = numbers * 10**decimals
        # a float misses the grid by a step that grows with its size: 131072.37 * 100 is 2e-9 off
        tolerance = np.maximum(_GRID_TOLERANCE, np.abs(scaled) * _RELATIVE_TOLERANCE)
        if np.mean(np.abs(scaled - np.round(scaled)) < tolerance) >= _ROUNDED_SHARE:
            digits = np.abs(np.round(scaled).astype(np.int64)) % 10
            on_five = int(np.isin(digits, (0, 5)).sum())
            return 5 * on_five / len(numbers), on_five
    return None


def rounding(table: Table) -> list[Found]:
    """Each column with at least ``rounding_min_levels`` distinct values whose Whipple index reaches
    ``rounding_whipple``."""
    a = table.args
    found: list[Found] = []
    for column in table.numeric:
        values = _filled(table, column)
        result = None if len(np.unique(values)) < a.rounding_min_levels else whipple(values)
        if result is not None and result[0] >= a.rounding_whipple:
            counts = {"n_rows": len(values), "n_on_five": result[1]}
            # the index is five times a share of rows: a small count leaves as min_cell rows
            index, on_five = result
            if 0 < on_five < a.min_cell:
                index = index * a.min_cell / on_five
            found.append(Hit([column], counts, {"name": "whipple", "value": _rounded(index)}))
    return found


def rare_event(table: Table) -> list[Found]:
    """Each two-valued column whose smaller class holds less than ``rare_event_share`` of the
    filled rows."""
    a = table.args
    frame = table.frame
    found: list[Found] = []
    for column in [*table.numeric, *table.categorical]:
        counts = frame[column].value_counts()
        if len(counts) != 2:
            continue
        minor, rows = int(counts.min()), int(counts.sum())
        if minor / rows < a.rare_event_share:
            statistic = {"name": "minor_share", "value": shown_share(minor, rows, a.min_cell)}
            found.append(Hit([column], {"n_rows": rows, "n_minor": minor}, statistic))
    return found


def _thin_levels(sizes: pd.Series, table: Table) -> pd.Series:
    """The levels that leave most of what a model estimates for this column unreliable, or none.
    A level adds one parameter, and its contrast has a variance of about sigma**2 / rows: below
    ``sparse_level_thin_rows`` rows it cannot show even a difference of half a standard deviation
    with 80% power at two-sided 5%, since (1.96 + 0.84)**2 / 0.5**2 is 31.4. A level is thin only
    when it also holds less than ``sparse_level_thin_even_ratio`` of the rows an even split would
    give it, so a small table with even levels is not called sparse. One thin level costs one
    parameter; the column is reported when thin levels are more than ``sparse_level_thin_share`` of
    the parameters of the column."""
    a = table.args
    thin = sizes[
        sizes < min(a.sparse_level_thin_rows, a.sparse_level_thin_even_ratio * sizes.mean())
    ]
    return thin if len(thin) > a.sparse_level_thin_share * (len(sizes) - 1) else thin.iloc[:0]


def sparse_levels(table: Table) -> list[Found]:
    """Each categorical column of three to ``max_levels`` levels with a level of fewer than
    ``sparse_level_rows`` rows, or most of whose parameters rest on thin levels (see
    ``_thin_levels``). The levels are not named: a rare label can single out a row."""
    a = table.args
    found: list[Found] = []
    for column in table.categorical:
        sizes: pd.Series = (
            table.frame[column].astype(str).where(table.frame[column].notna()).value_counts()
        )
        if not 3 <= len(sizes) <= a.max_levels:
            continue
        sparse = sizes[sizes < a.sparse_level_rows]
        if not len(sparse):
            sparse = _thin_levels(sizes, table)
        if len(sparse):
            rows = int(sizes.sum())
            in_sparse = int(sparse.sum())
            counts = {
                "n_rows": rows,
                "n_levels": len(sizes),
                "n_sparse": len(sparse),
                "n_in_sparse": in_sparse,
            }
            statistic = {"name": "sparse_share", "value": shown_share(in_sparse, rows, a.min_cell)}
            found.append(Hit([column], counts, statistic))
    return found
