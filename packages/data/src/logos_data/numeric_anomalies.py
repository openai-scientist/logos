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

from logos_data.quality import suppress_counts

MIN_CODE_ROWS = 5  # fewest rows that share a suspect code
MIN_CODE_SHARE = 0.002  # least share of the non-missing rows that share a suspect code
MAX_NEGATIVE_CODES = 3  # most different negative values that can all be codes
MAX_NEGATIVE_SHARE = 0.25  # most of the non-missing rows that negative codes can hold
CODE_DISTANCE = 10.0  # robust spreads between a suspect code and the rest of the column
PATTERN_GAP_STEPS = 2.0  # steps of the column's own grid between a pattern code and the next value
PATTERN_MAX_SHARE = 0.05  # most of the non-missing rows that a code of nines can hold
# nines and the 97/98 "refused" and "don't know" codes beside them: 9, 99, 98, 997, 999
#: The digits of a code of nines (99, 999, 998, 997): the one pattern of such codes.
NINES = re.compile(r"^9+[78]?$")
MAD_SCALE = 1.4826  # makes the median absolute deviation a standard deviation for normal data
IQR_SCALE = 0.7413  # makes the interquartile range a standard deviation for normal data
NEAR_COPY_R = 0.98  # least absolute Pearson correlation of two columns that move together
NEAR_COPY_ROWS = 30  # fewest rows that hold both columns
SCALE_GROUP_ROWS = 30  # fewest rows of a group that is compared
SCALE_MAX_LEVELS = 20  # most levels of a column that groups the rows
SCALE_TOLERANCE = 0.25  # a ratio from a fifth less to a quarter more counts as that power
SCALE_POWERS = (10, 100, 1000)
BREAK_MIN_RATIO = 1.5  # least change of the median at the point where the unit changes
BREAK_TOLERANCE = 0.25  # how far the whole sides and the spreads may stray from that change
BREAK_WINDOW = 3  # levels of the ordered column on each side of the point
BREAK_MIN_SHARE = 0.1  # least share of the filled rows on each side of the point
BREAK_LEVEL_ROWS = 5  # fewest filled rows of a level of the ordered column
BREAK_MIN_LEVELS = 8  # fewest values of a column that orders the rows
BREAK_MAX_LEVELS = 120  # most values of a column that orders the rows
BREAK_MAX_ORDERS = 20  # most columns tried as the one that orders the rows
MONEY_POSITIVE_SHARE = 0.95  # least share of the filled rows of an amount that are above zero
MONEY_SPREAD_MIN = 10.0  # least ratio of the 90th to the 10th percentile of an amount
MONEY_MIN_GROUPS = 3  # fewest currencies compared
MONEY_CODED_SHARE = 0.8  # share of the levels of a column that start with a code to be a currency
RANK_MIN_ITEMS = 3  # fewest columns of one name stem that make a ranking question
RANK_MAX = 20  # highest rank of an item of a ranking question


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


def _lone_negatives(numbers: pd.Series, floor: int) -> set[float]:
    """The negative values of a column that is otherwise never negative, when they are few, each
    shared by at least ``floor`` rows and a small part of the column, and the highest stands at
    least ``PATTERN_GAP_STEPS`` steps of the column's own grid below its lowest other value: they
    look like codes. The -1 of a scale from -1 to 1 is one step from 0, an answer."""
    counts = numbers[numbers < 0].value_counts()
    if (
        counts.empty
        or len(counts) > MAX_NEGATIVE_CODES
        or (counts < floor).any()
        or counts.sum() > MAX_NEGATIVE_SHARE * len(numbers)
    ):
        return set()
    rest = numbers[numbers >= 0]
    steps = np.diff(np.sort(rest.unique()))
    gap = float(rest.min()) - float(counts.index.max()) if not rest.empty else 0.0
    if steps.size == 0 or gap < PATTERN_GAP_STEPS * float(np.median(steps)):
        return set()
    return {float(v) for v in counts.index}


def _is_pattern_code(value: float, side: int, rest: pd.Series, total: int, rows: int) -> bool:
    """A value that looks typed in as a code: nines or a 97/98 sibling (9, 99, 98, 997) above every
    other value, in a small part of the column, or zero below every other value, in any share of
    it: a measure that cannot be 0 (a blood pressure, a glucose) holds 0 as often as it was not
    taken, so no share rules it out. It stands at least ``PATTERN_GAP_STEPS`` steps of the column's
    own grid (the median gap between neighbouring distinct values) from the next value, so a scale
    or a count that runs on from 0 or up to 99 does not count. Such a code can lie within ten
    spreads. Only a candidate: the researcher's data says whether it is a code."""
    steps = np.diff(np.sort(rest.unique()))
    nearest = float(rest.max() if side > 0 else rest.min())
    if steps.size == 0 or abs(value - nearest) < PATTERN_GAP_STEPS * float(np.median(steps)):
        return False
    if side > 0:
        return (
            rows <= PATTERN_MAX_SHARE * total
            and value > 0
            and value.is_integer()
            and bool(NINES.match(str(int(value))))
        )
    return value == 0


def _stranded(numbers: pd.Series, floor: int, side: int) -> list[tuple[float, int]]:
    """The values at one end of a column (``side`` 1 the top, -1 the bottom) that each hold at
    least ``floor`` rows and stand more than ``CODE_DISTANCE`` spreads from every other value, or
    are the only negative values of the column, or look typed in as a code
    (``_is_pattern_code``)."""
    found: list[tuple[float, int]] = []
    rest = numbers
    lone = _lone_negatives(numbers, floor) if side < 0 else set()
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
        far = abs(value - nearest) > CODE_DISTANCE * spread
        if (
            value not in lone
            and not far
            and not _is_pattern_code(value, side, rest, len(numbers), rows)
        ):
            break
        found.append((value, rows))
    return found


def suspect_codes(
    frame: pd.DataFrame,
    numeric: Sequence[str],
    declared: Mapping[str, Sequence[str]],
    min_cell: int,
) -> list[dict[str, Any]]:
    """A value at an end of a column that at least ``MIN_CODE_ROWS`` rows (and ``MIN_CODE_SHARE``
    of the filled ones) share, with more than ``CODE_DISTANCE`` robust spreads between it and every
    other value, or that is negative where no other value is, or that is a short row of nines (or
    97/98) above the rest of the column or a zero below it (``_is_pattern_code``). A value inside
    the column's range is
    never a suspect, so a rounded salary with
    higher salaries above it is left alone. A declared missing code is no suspect, and a column
    whose other rows barely vary is left alone. A negative value leaves as its magnitude with
    ``negative`` true."""
    found: list[dict[str, Any]] = []
    for column in numeric:
        if column not in frame.columns or pd.api.types.is_bool_dtype(frame[column]):
            continue
        numbers = _numbers(frame[column])
        codes = [c for c in (_code_of(str(t)) for t in declared.get(column, [])) if c is not None]
        numbers = numbers[~numbers.isin(codes)]
        floor = max(MIN_CODE_ROWS, math.ceil(MIN_CODE_SHARE * len(numbers)))
        for side in (1, -1):
            for value, rows in _stranded(numbers, floor, side):
                found.append(
                    {
                        "column": str(column),
                        "value": abs(value),
                        "negative": value < 0,
                        "n_rows": suppress_counts({"n": rows}, min_cell)["n"],
                    }
                )
    return found


def holds_suspect_code(numbers: pd.Series) -> bool:
    """Whether a column's numbers hold a value ``suspect_codes`` would name, at the same floor."""
    floor = max(MIN_CODE_ROWS, math.ceil(MIN_CODE_SHARE * len(numbers)))
    return any(_stranded(numbers, floor, side) for side in (1, -1))


def _without_codes(series: pd.Series, codes: Sequence[float]) -> pd.Series:
    """The numbers of a column without its declared missing codes and its suspect codes."""
    numbers = _numbers(series)
    numbers = numbers[~numbers.isin(codes)]
    floor = max(MIN_CODE_ROWS, math.ceil(MIN_CODE_SHARE * len(numbers)))
    for side in (1, -1):
        for value, _ in _stranded(numbers, floor, side):
            numbers = numbers[numbers != value]
    return numbers


def _far(numbers: pd.Series, distance: float) -> pd.Series:
    """Which numbers lie more than ``distance`` robust spreads from the median."""
    spread = _spread(numbers)
    if spread <= 0:
        return pd.Series(False, index=numbers.index)
    return (numbers - float(numbers.median())).abs() > distance * spread


def _declared_numbers(declared: Sequence[str]) -> list[float]:
    """The declared missing codes of a column that are numbers."""
    return [c for c in (_code_of(str(t)) for t in declared) if c is not None]


def far_from_middle(series: pd.Series, distance: float, declared: Sequence[str] = ()) -> pd.Series:
    """For each row of a column, whether ``extreme_values`` counts its value as far from the rest:
    a number more than ``distance`` robust spreads from the median, the declared missing codes
    (``declared``) and the suspect codes set aside. A column with too few filled rows to be judged
    has no such row."""
    numbers = _without_codes(series, _declared_numbers(declared))
    if len(numbers) < NEAR_COPY_ROWS:
        return pd.Series(False, index=series.index)
    return _far(numbers, distance).reindex(series.index, fill_value=False)


def extreme_values(
    frame: pd.DataFrame,
    numeric: Sequence[str],
    declared: Mapping[str, Sequence[str]],
    distance: float,
    skew_max: float,
    min_cell: int,
    max_columns: int,
    ordinal_max_levels: int = 11,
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
    than ``NEAR_COPY_ROWS`` filled rows is left alone. A declared
    missing code and a suspect code (``suspect_codes``) are set aside first, so that a code is
    reported once. At most ``max_columns`` columns are read; ``n_beyond`` is None when it lies
    between 1 and ``min_cell - 1``."""
    found: list[dict[str, Any]] = []
    for column in list(numeric)[:max_columns]:
        if column not in frame.columns or pd.api.types.is_bool_dtype(frame[column]):
            continue
        numbers = _without_codes(frame[column], _declared_numbers(declared.get(column, [])))
        if len(numbers) < NEAR_COPY_ROWS:
            continue
        median = float(numbers.median())
        beyond = int(_far(numbers, distance).sum())
        q1, q3 = (float(q) for q in numbers.quantile([0.25, 0.75]))
        skew = (q3 + q1 - 2 * median) / (q3 - q1) if q3 > q1 else 0.0
        coded = numbers.nunique() <= ordinal_max_levels and bool((numbers == numbers.round()).all())
        lopsided = abs(skew) >= skew_max and not coded
        if beyond == 0 and not lopsided:
            continue
        found.append(
            {
                "column": str(column),
                "n_beyond": suppress_counts({"n": beyond}, min_cell)["n"],
                "skew": round(abs(skew), 2),
                "negative": skew < 0,
                "lopsided": lopsided,
            }
        )
    return found


def near_copies(
    frame: pd.DataFrame,
    numeric: Sequence[str],
    identifiers: Sequence[str],
    max_columns: int,
) -> dict[str, Any]:
    """Pairs of numeric columns whose absolute Pearson correlation is at least ``NEAR_COPY_R`` over
    at least ``NEAR_COPY_ROWS`` rows that hold both. A pair of identifiers is left out. Only the
    first ``max_columns`` numeric columns are compared; ``limited`` says when more were there."""
    columns = [
        c for c in numeric if c in frame.columns and not pd.api.types.is_bool_dtype(frame[c])
    ]
    compared = columns[:max_columns]
    data = pd.DataFrame({c: pd.to_numeric(frame[c], errors="coerce") for c in compared})
    data = data.replace([np.inf, -np.inf], np.nan)
    matrix = data.corr(min_periods=NEAR_COPY_ROWS).abs()
    skip = set(identifiers)
    pairs = [
        [a, b]
        for i, a in enumerate(compared)
        for b in compared[i + 1 :]
        if not (a in skip and b in skip) and matrix.loc[a, b] >= NEAR_COPY_R
    ]
    return {"pairs": pairs, "compared": len(compared), "limited": len(columns) > len(compared)}


def _power(ratio: float) -> int | None:
    for power in SCALE_POWERS:
        if power / (1 + SCALE_TOLERANCE) <= ratio <= power * (1 + SCALE_TOLERANCE):
            return power
    return None


def scale_shifts(
    frame: pd.DataFrame, numeric: Sequence[str], max_columns: int
) -> list[dict[str, Any]]:
    """A numeric column that looks recorded in another unit in some levels of a categorical column
    of 2 to ``SCALE_MAX_LEVELS`` levels. Groups of at least ``SCALE_GROUP_ROWS`` filled rows are
    compared; every compared group needs a positive median and a spread. When the ratio of the
    largest median to the smallest and the ratio of the spreads of those two groups both lie
    within ``SCALE_TOLERANCE`` of the same power of ten, the levels on the side with fewer levels
    (the lower side on a tie) are the ones in the other unit."""
    numerics = [c for c in numeric if c in frame.columns][:max_columns]
    groupers = [
        c
        for c in frame.columns
        if c not in numeric
        and not pd.api.types.is_numeric_dtype(frame[c])
        and not pd.api.types.is_datetime64_any_dtype(frame[c])
        and 2 <= frame[c].nunique() <= SCALE_MAX_LEVELS
    ][:max_columns]
    found: list[dict[str, Any]] = []
    # each grouper is read once, as the sorted position of each row's level as text
    levels = {by: pd.factorize(frame[by].astype(str), sort=True) for by in groupers}
    for column in numerics:
        numbers = _numbers(frame[column])
        rows = frame.index.get_indexer(numbers.index)
        values = numbers.to_numpy(dtype=float)
        by_value = np.argsort(values, kind="stable")  # once per column, not per grouper
        for by in groupers:
            codes, names = levels[by]
            held = codes[rows].astype(np.int16)  # a row with no level (-1) is in no group
            centres, counts = _centres(values, held, by_value, len(names))
            compared = centres[counts >= SCALE_GROUP_ROWS]
            # the spreads cost a sort each: read them only when the medians can make a finding
            if (
                len(compared) < 2
                or compared.min() <= 0
                or _power(float(compared.max() / compared.min())) is None
            ):
                continue
            stats = _group_stats(values[held >= 0], held[held >= 0], [str(n) for n in names])
            if len(stats) < 2 or any(m <= 0 or d == 0 for m, d in stats.values()):
                continue
            low = min(stats, key=lambda g: stats[g][0])
            high = max(stats, key=lambda g: stats[g][0])
            power = _power(stats[high][0] / stats[low][0])
            if power is None or power != _power(stats[high][1] / stats[low][1]):
                continue
            middle = math.sqrt(stats[low][0] * stats[high][0])
            lower = [g for g in stats if stats[g][0] < middle]
            upper = [g for g in stats if stats[g][0] >= middle]
            affected = upper if len(upper) < len(lower) else lower
            found.append(
                {"column": str(column), "by": str(by), "levels": sorted(affected), "power": power}
            )
    return found


def _level_medians(numbers: pd.Series, order: pd.Series) -> pd.Series:
    """The median of each value of ``order`` with enough filled rows, in the order of its values."""
    groups = numbers.groupby(order.loc[numbers.index])
    return groups.median()[groups.size() >= BREAK_LEVEL_ROWS].sort_index()


def _deviation(numbers: pd.Series) -> float:
    return float((numbers - numbers.median()).abs().median())


def _unit_break(numbers: pd.Series, order: pd.Series) -> tuple[float, float] | None:
    """The ratio and the place of the one jump of ``numbers`` along ``order``: the point with the
    largest change of the median between the levels just before and just after it. It counts when
    that change is at least ``BREAK_MIN_RATIO``, the medians within each side stay closer together
    than that change, and the whole sides and their spreads change by the same ratio."""
    medians = _level_medians(numbers, order)
    if len(medians) < 2 * BREAK_WINDOW or (medians <= 0).any():
        return None
    logs = np.log(medians.to_numpy(dtype=float))
    jumps = [
        abs(logs[i : i + BREAK_WINDOW].mean() - logs[i - BREAK_WINDOW : i].mean())
        for i in range(BREAK_WINDOW, len(logs) - BREAK_WINDOW + 1)
    ]
    cut = medians.index[BREAK_WINDOW + int(np.argmax(jumps))]
    near = float(np.exp(max(jumps)))
    held = order.loc[numbers.index]
    before, after = numbers[held < cut], numbers[held >= cut]
    least = max(SCALE_GROUP_ROWS, BREAK_MIN_SHARE * len(numbers))
    if near < BREAK_MIN_RATIO or min(len(before), len(after)) < least:
        return None
    place = medians.index.get_loc(cut)
    wander = max(np.ptp(logs[:place]), np.ptp(logs[place:]))
    if wander >= float(np.log(near)):
        return None
    low, high = sorted((before, after), key=lambda side: float(side.median()))
    if float(low.median()) <= 0 or _deviation(low) == 0:
        return None
    ratio = float(high.median()) / float(low.median())
    tolerance = 1 + BREAK_TOLERANCE
    if not near / tolerance <= ratio <= near * tolerance:
        return None
    if not ratio / tolerance <= _deviation(high) / _deviation(low) <= ratio * tolerance:
        return None
    return ratio, float(cut)


def ranking_items(numbers: Mapping[str, pd.Series]) -> set[str]:
    """The columns that are the items of one ranking question: at least ``RANK_MIN_ITEMS`` columns
    that share a name before a trailing number and hold only whole numbers from 1 to ``RANK_MAX``.
    The ranks of a respondent who ranks only some items lean on each other by construction, which
    looks like a jump but is no unit."""
    stems: dict[str, list[str]] = {}
    for name, values in numbers.items():
        if (
            not values.empty
            and bool((values == values.round()).all())
            and values.min() >= 1
            and (values.max() <= RANK_MAX)
        ):
            stems.setdefault(re.sub(r"[\s_.-]*\d+$", "", name), []).append(name)
    return {
        name
        for stem, names in stems.items()
        if stem and len(names) >= RANK_MIN_ITEMS
        for name in names
    }


def unit_breaks(
    frame: pd.DataFrame,
    numeric: Sequence[str],
    identifiers: Sequence[str],
    missing_codes: Mapping[str, Sequence[str]],
    max_columns: int,
) -> list[dict[str, Any]]:
    """A numeric column that looks recorded in another unit from one point of an ordered column on
    (a month, a year, a wave): one of the first ``BREAK_MAX_ORDERS`` columns of whole numbers of at
    least zero with ``BREAK_MIN_LEVELS`` to ``BREAK_MAX_LEVELS`` values, not an identifier, and the
    strongest such jump. Declared missing codes are left out. A steady trend has no single jump,
    and a change of the median alone leaves the spread as it was, so neither counts. The answer
    names the columns and the point: the size of a jump is a relation between two columns, and it
    stays here."""
    numbers: dict[str, pd.Series] = {}
    for name in numeric[:max_columns]:
        if name in frame.columns and name not in identifiers:
            values = _numbers(frame[name])
            codes = {_code_of(text) for text in missing_codes.get(name, ())} - {None}
            numbers[str(name)] = values[~values.isin(codes)]
    orders = [
        c
        for c, values in numbers.items()
        if BREAK_MIN_LEVELS <= values.nunique() <= BREAK_MAX_LEVELS
        and bool((values == values.round()).all())
        and float(values.min()) >= 0
    ][:BREAK_MAX_ORDERS]
    ordered = {by: numbers[by].reindex(frame.index) for by in orders}  # once, not per column
    found: list[dict[str, Any]] = []
    ranks = ranking_items(numbers)
    for column, values in numbers.items():
        if column in ranks:
            continue
        hits = [
            (*hit, by)
            for by in orders
            if by != column and (hit := _unit_break(values, ordered[by]))
        ]
        if hits:
            _, cut, by = max(hits)
            found.append({"column": column, "by": by, "cut": cut})
    return found


def _medians(values: np.ndarray, codes: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """The median and the row count of ``values`` in each of the ``size`` groups of ``codes``, in
    one sort: the middle value of a group, or the mean of its two middle values."""
    return _middles(values[np.lexsort((values, codes))], np.bincount(codes, minlength=size), size)


def _centres(
    values: np.ndarray, held: np.ndarray, by_value: np.ndarray, size: int
) -> tuple[np.ndarray, np.ndarray]:
    """``_medians`` of the rows with a level (``held`` >= 0), from ``by_value``, the positions of
    ``values`` in increasing order: a stable sort of small integers keeps that order in each group
    and takes one pass."""
    kept = by_value[held[by_value] >= 0]
    codes = held[kept]
    ranked = values[kept[np.argsort(codes, kind="stable")]]
    return _middles(ranked, np.bincount(codes, minlength=size), size)


def _middles(ranked: np.ndarray, counts: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """The middle of each group of ``ranked``, which holds the groups in turn, each increasing."""
    starts = np.cumsum(counts) - counts
    last = np.maximum(counts, 1) - 1
    low = ranked[np.minimum(starts + last // 2, len(ranked) - 1)] if len(ranked) else np.zeros(size)
    high = ranked[np.minimum(starts + (last + 1) // 2, len(ranked) - 1)] if len(ranked) else low
    return (low + high) / 2, counts


def _group_stats(
    values: np.ndarray, codes: np.ndarray, names: list[str]
) -> dict[str, tuple[float, float]]:
    """Median and median absolute deviation of each group with enough filled rows. ``codes`` is the
    position in ``names`` (sorted) of the level of each of the ``values``."""
    centre, counts = _medians(values, codes, len(names))
    spread, _ = _medians(np.abs(values - centre[codes]), codes, len(names))
    return {
        names[k]: (float(centre[k]), float(spread[k]))
        for k in range(len(names))
        if counts[k] >= SCALE_GROUP_ROWS
    }


def _is_currency_column(name: str, column: pd.Series) -> bool:
    """A column of text that names a currency: its name says so, or most of its levels start with
    a three-letter capital code ("USD", "EUR United States dollar")."""
    if "currenc" in name.lower():
        return True
    levels = column.dropna().astype(str).unique()
    coded = sum(bool(re.match(r"[A-Z]{3}\b", level)) for level in levels)
    return len(levels) >= MONEY_MIN_GROUPS and coded >= MONEY_CODED_SHARE * len(levels)


def mixed_units(
    frame: pd.DataFrame, numeric: Sequence[str], ratio_min: float, max_columns: int
) -> list[dict[str, Any]]:
    """An amount of money that may be recorded in many units: a numeric column that is positive and
    spread over a wide range, read together with a column that names a currency
    (``_is_currency_column``). The median of each currency with at least ``SCALE_GROUP_ROWS`` filled
    rows is taken; when at least ``MONEY_MIN_GROUPS`` currencies are compared and the 90th
    percentile of those medians is at least ``ratio_min`` times their 10th percentile, the column is
    reported with that ratio. The table suggests it: the column may not hold one unit, and which
    column to read or which currency to keep is the researcher's choice."""
    currencies = [
        c for c in frame.columns if c not in numeric and _is_currency_column(str(c), frame[c])
    ]
    found: list[dict[str, Any]] = []
    for column in list(numeric)[:max_columns]:
        if column not in frame.columns or pd.api.types.is_bool_dtype(frame[column]):
            continue
        numbers = _numbers(frame[column])
        if len(numbers) < NEAR_COPY_ROWS or (numbers > 0).mean() < MONEY_POSITIVE_SHARE:
            continue
        positive = numbers[numbers > 0]
        low, high = (float(q) for q in positive.quantile([0.1, 0.9]))
        if high < MONEY_SPREAD_MIN * low:
            continue
        for by in currencies:
            groups = positive.groupby(frame[by].loc[positive.index].astype(str))
            medians = groups.median()[groups.size() >= SCALE_GROUP_ROWS].to_numpy()
            if len(medians) < MONEY_MIN_GROUPS or (medians <= 0).any():
                continue
            ratio = float(np.quantile(medians, 0.9) / np.quantile(medians, 0.1))
            if ratio >= ratio_min:
                found.append({"column": str(column), "by": str(by), "ratio": round(ratio, 0)})
                break
    return found
