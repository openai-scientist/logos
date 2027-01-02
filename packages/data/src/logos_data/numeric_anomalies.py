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


def _is_pattern_code(
    value: float, rest: pd.Series, total: int, rows: int, side: int, p: Params
) -> bool:
    """A value that looks typed in as a code: a whole number at the end of the column (``side``),
    in a small part of it, that repeats where values are few. Whatever its digits, it holds
    ``repeat_ratio`` times the rows of any value of the tenth of the column's values beside it, and
    stands ``repeat_gap_steps`` steps of the column's own grid (the median gap between neighbouring
    distinct values) from the next one. Nines or a 97/98 sibling (9, 99, 98, 997) above the rest
    are read as a code from ``pattern_gap_steps`` steps on, so a count that runs on up to 99 does
    not count. Such a code can lie within ten spreads. Only a candidate: the researcher's data says
    whether it is a code."""
    held = rest.value_counts()
    steps = np.diff(np.sort(held.index.to_numpy()))
    if steps.size == 0 or rows > p.pattern_max_share * total or not value.is_integer():
        return False
    gap = abs(value - float(rest.max() if side > 0 else rest.min())) / float(np.median(steps))
    gap *= 1 + 1e-9  # ten steps of a tenth are 9.999999 in floating point
    if side > 0 and value > 0 and NINES.match(str(int(value))) and gap >= p.pattern_gap_steps:
        return True
    levels = held.index.to_series()
    beside = held[levels >= levels.quantile(0.9) if side > 0 else levels <= levels.quantile(0.1)]
    return gap >= p.repeat_gap_steps and rows >= p.repeat_ratio * int(beside.max())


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
            and not _is_pattern_code(value, rest, len(numbers), rows, side, p)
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
    other value, or that is negative where no other value is, or that repeats apart from the few
    values beside it, nines most readily (``_is_pattern_code``). A value inside the column's range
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


def _usual(logs: pd.Series, numbers: pd.DataFrame, ranks: pd.DataFrame) -> tuple[Any, pd.Series]:
    """The usual value of the rows like each row, as a logarithm: like on the one of ``numbers``
    the column goes with most (by their ``ranks``), read in twenty parts; of the whole column when
    there is none."""
    known = ranks.loc[logs.index]
    known = known.loc[:, known.nunique() > 2]
    goes = known.corrwith(logs.rank()).abs().dropna()
    if goes.empty:
        return None, pd.Series(float(logs.median()), index=logs.index)
    like = goes.idxmax()
    by = numbers.loc[logs.index, like]
    cuts = np.unique(by.quantile(np.arange(1, 20) / 20))
    part = pd.Series(np.searchsorted(cuts, by), index=by.index).where(by.notna(), -1)
    return like, logs.groupby(part).transform("median")


def _parted(moved: pd.Series, rest: pd.Series, side: str) -> tuple[float, int, int]:
    """The bound that parts the two groups best, how many of the moved rows it leaves among the
    others, and how many of the others it takes with them."""
    high, low = (moved, rest) if side == "above" else (rest, moved)
    values = np.unique(np.concatenate([high, low]))
    highs = np.searchsorted(np.sort(high), values[:-1], side="right")
    lows = len(low) - np.searchsorted(np.sort(low), values[:-1], side="right")
    at = int(np.argmin(highs + lows))
    missed, taken = (highs, lows) if side == "above" else (lows, highs)
    bound = math.sqrt(values[at] * values[at + 1])
    return bound, int(missed[at]), int(taken[at])


def scaled_rows(
    frame: pd.DataFrame,
    numeric: Sequence[str],
    declared: Mapping[str, Sequence[str]],
    distance: float,
    min_cell: int,
    max_columns: int,
    *,
    others: Sequence[str] = (),
    p: Params | None = None,
) -> list[dict[str, Any]]:
    """Rows of a positive numeric column recorded in another unit, with no column that names
    them. Each value is read as a ratio to a usual one: the column's own, and where that shows
    nothing the one of the rows alike on ``others`` (``_usual``), since a small thing written in
    a small unit need not be far out in the whole column. Another unit leaves a gap: the rows
    are those past the widest one of their side that enough rows lie past (``min_cell``, or
    ``min_code_share`` of the column when that is more), wider than the column's robust spread
    and than ``scale_gap`` of the factor (as logarithms): the far rows of a long tail lie apart
    too, but not by a part of the factor they happen to be at. Their median lies more than
    ``distance`` spreads out, within ``scale_tolerance`` of a power of ten, and once divided by
    it in the middle half of the rest; ``min_cell`` distinct values sit there (one repeated
    value is a code, not a unit): grams among kilograms, thousands among units. A tail of real
    values goes on.
    ``like``: the column that says which rows are alike, None when each was read beside the whole
    column; ``power``: the factor; ``bound``: the value that parts the two groups best, for a
    conversion of those past it, which misses ``n_missed`` of them and takes ``n_taken`` others;
    ``edges``: the ratio of the last of the rest and of the first of the moved; ``rows``: the index
    of the moved, for whoever follows them through a cleaning, never told."""
    p = p or Params()
    found: list[dict[str, Any]] = []
    beside_them = [c for c in others if c in frame.columns]
    measures = frame[beside_them].apply(pd.to_numeric, errors="coerce").astype("float64")
    ranks = measures.rank()
    for column in list(numeric)[:max_columns]:
        if column not in frame.columns or pd.api.types.is_bool_dtype(frame[column]):
            continue
        numbers = _without_codes(frame[column], _declared_numbers(declared.get(column, [])), p)
        positive = numbers[numbers > 0].astype("float64")
        if len(positive) < p.near_copy_rows:
            continue
        logs = np.log10(positive)
        # a few odd rows are no unit: the share that makes a pile of one value a code
        enough = max(min_cell, math.ceil(p.min_code_share * len(positive)))
        whole = pd.Series(float(logs.median()), index=logs.index)
        like, usual = _usual(logs, measures, ranks.drop(columns=column, errors="ignore"))
        for side in ("above", "below"):
            for by, middle in ((None, whole), *(((like, usual),) if like is not None else ())):
                item = _moved(positive, logs - middle, side, distance, enough, p)
                if item is None:
                    continue
                found.append({"column": str(column), "side": side, "like": by,
                              "n_filled": int(len(numbers)), **item})  # fmt: skip
                break
    return found


def _moved(
    positive: pd.Series, beside: pd.Series, side: str, distance: float, min_cell: int, p: Params
) -> dict[str, Any] | None:
    """The rows of ``positive`` past the widest gap of ``beside`` (each value's distance from its
    usual one, as a logarithm) on one side, when they read as another unit: see ``scaled_rows``."""
    sign = 1 if side == "above" else -1
    out = np.sort(sign * (beside - float(beside.median())).to_numpy())
    out = out[out >= 0]
    # a gap with fewer than min_cell rows past it is a stray value's
    steps = np.diff(out)[: max(len(out) - min_cell, 0)]
    spread = _spread(beside)
    if not len(steps) or spread <= 0:
        return None
    at = int(np.argmax(steps))
    past = sign * (beside - float(beside.median())) > (out[at] + out[at + 1]) / 2
    moved, rest = beside[past], beside[~past]
    if abs(float(moved.median() - beside.median())) <= distance * spread:
        return None
    if positive[past].nunique() < p.min_cell or len(rest) < min_cell:
        return None
    times = 10 ** (sign * float(moved.median() - rest.median()))
    power = _power(times, p)
    if power is None or steps[at] <= max(spread, p.scale_gap * math.log10(power)):
        return None
    q1, q3 = (float(q) for q in rest.quantile([0.25, 0.75]))
    if not q1 <= float(moved.median()) - sign * math.log10(power) <= q3:
        return None
    bound, missed, taken = _parted(positive[past], positive[~past], side)
    if 2 * missed > len(moved):  # the bound marks other rows than these
        return None
    return {
        "n_rows": int(len(moved)),
        "power": power,
        "times": float(f"{times:.3g}"),
        "bound": float(f"{bound:.6g}"),
        "n_missed": missed,
        "n_taken": taken,
        "edges": [float(f"{10 ** float(sign * e):.3g}") for e in (out[at], out[at + 1])],
        "rows": moved.index,
    }
