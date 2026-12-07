"""How the rows of a table depend on each other and on their place: columns that repeat within a
unit, columns that change along the file or along a date, and columns that other columns
reproduce."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import kolmogorov

from logos_data.collinearity import factors
from logos_data.screening.model import (
    DECIMALS,
    NOT_READ,
    TOO_FEW_ROWS,
    Clear,
    Found,
    Hit,
    Skip,
    Table,
)
from logos_data.unit_icc import intraclass

_ATTRIBUTE_OF_UNIT = 1 - 1e-9  # a share this high means the column is one value per unit
_SORTED_BY = 0.999  # a rank correlation with the row order this high means the file is sorted on it
_TOO_FEW_UNITS = "too_few_units"  # a column of fewer units than the check reads
_TOO_FEW_ROWS_PER_UNIT = "too_few_rows_per_unit"  # fewer than two rows a unit: no ICC to read


def _rounded(value: float) -> float:
    return round(float(value), DECIMALS)


def _numbered(codes: np.ndarray) -> tuple[np.ndarray, int]:
    """``codes`` numbered from 0 without a gap, and how many there are."""
    held = np.bincount(codes, minlength=1) > 0
    return (np.cumsum(held) - 1)[codes], int(held.sum())


def _level_indicators(table: Table) -> dict[str, list[np.ndarray]]:
    """For each categorical exposure of at most ``max_levels`` levels, the indicator of each level
    with at least ``min_cell`` rows, empty where the exposure is. An outcome is not among the
    categorical columns, so its values are never read. A level's indicator is read by the analysis
    of variance estimator, as the method ``aov`` of ``iccbin`` in the R package ICCbin reads a
    binary outcome."""
    a = table.args
    wanted = dict.fromkeys(p.exposure for p in a.positivity)
    read: dict[str, list[np.ndarray]] = {}
    for column in (c for c in wanted if c in table.categorical and c not in a.not_groups):
        cells = table.frame[column]
        counts = cells.dropna().astype(str).value_counts()
        if len(counts) > a.max_levels:
            continue
        filled = cells.notna().to_numpy()
        text = cells.astype(str).to_numpy()
        read[column] = [
            np.where(filled, (text == level).astype(float), np.nan)
            for level, n in counts.items()
            if n >= a.min_cell
        ]
    return read


def _icc_of(values: np.ndarray, codes: np.ndarray) -> float | None:
    """The intraclass correlation of ``values`` over the rows with a value and a group."""
    keep = (codes >= 0) & ~np.isnan(values)
    kept, present = _numbered(codes[keep])
    if present < 2 or len(kept) <= present:
        return None
    return intraclass([values[keep]], kept, present)


def cluster_icc(table: Table) -> list[Found]:
    """Each column of ``groupings``, which someone stated groups rows, with at least
    ``cluster_min_units`` units and two rows per unit on average, in which a measured column has
    an intraclass correlation of at least ``cluster_icc_min``. A column with one value per unit
    describes the unit and repeats nothing, so it is not counted, and a column of ``not_groups``
    names no group. The check reads the numeric measured columns and, level by level, the
    categorical exposures, each with its largest correlation: for each such group it names the
    outcomes and the categorical columns it did not read, so that no finding on them does not
    read as no clustering. A group that was read and resembles nothing is a ``Clear`` with its
    counts and largest correlation, and one with fewer than two rows a unit, or fewer than
    ``cluster_min_units`` units, is a skip with that reason."""
    a = table.args
    frame = table.frame
    found: list[Found] = []
    measures: dict[str, list[np.ndarray]] = {
        column: [frame[column].to_numpy(dtype=float)] for column in table.numeric
    }
    measures.update(_level_indicators(table))
    for group in dict.fromkeys(a.groupings):
        if group in a.not_groups:
            continue
        cells = frame[group].astype(str).where(frame[group].notna())
        rows = int(cells.notna().sum())
        units = int(cells.nunique())
        if units < a.cluster_min_units:
            found.append(Skip([group], _TOO_FEW_UNITS))
            continue
        if rows < 2 * units:
            found.append(Skip([group], _TOO_FEW_ROWS_PER_UNIT))
            continue
        unread = [c for c in [*a.outcomes, *table.categorical] if c != group and c not in measures]
        if unread:
            found.append(Skip([group, *unread], NOT_READ))
        shares: list[tuple[float, str]] = []
        read: list[float] = []
        codes, _ = pd.factorize(cells)
        for column, indicators in measures.items():
            if column == group:
                continue
            within = [
                share for values in indicators if (share := _icc_of(values, codes)) is not None
            ]
            kept_shares = [share for share in within if share < _ATTRIBUTE_OF_UNIT]
            if kept_shares:
                read.append(max(kept_shares))
            if kept_shares and (largest := max(kept_shares)) >= a.cluster_icc_min:
                shares.append((largest, column))
        counts = {"n_units": units, "n_rows": rows}
        if shares:
            ranked = sorted(shares, reverse=True)
            statistic = {"name": "icc", "value": _rounded(ranked[0][0])}
            found.append(Hit([group, *(c for _, c in ranked)], counts, statistic))
        elif read:
            found.append(Clear([group], counts, {"name": "icc", "value": _rounded(max(read))}))
        else:
            found.append(Skip([group], NOT_READ))
    return found


def ks_two_sample(first: np.ndarray, second: np.ndarray) -> tuple[float, float]:
    """The two-sample Kolmogorov-Smirnov distance and its asymptotic p-value."""
    sorted_first, sorted_second = np.sort(first), np.sort(second)
    both = np.concatenate([sorted_first, sorted_second])
    below_first = np.searchsorted(sorted_first, both, side="right") / len(first)
    below_second = np.searchsorted(sorted_second, both, side="right") / len(second)
    distance = float(np.abs(below_first - below_second).max())
    size = len(first) * len(second) / (len(first) + len(second))
    return distance, float(kolmogorov(np.sqrt(size) * distance))


def _ends(values: pd.Series, a) -> tuple[float, float] | None:
    """The distance between the first and the last ``drift_fraction`` of ``values``, in order. None
    for too few rows, for a constant column, and for a column the rows are sorted on, whose ends
    differ by construction."""
    size = int(len(values) * a.drift_fraction)
    if size < a.min_cell or values.nunique() < 2:
        return None
    place = pd.Series(np.arange(len(values), dtype=float))
    if abs(place.corr(pd.Series(values.to_numpy()).rank())) >= _SORTED_BY:
        return None
    held = values.to_numpy(dtype=float)
    return ks_two_sample(held[:size], held[-size:])


def drift(table: Table) -> list[Found]:
    """Each numeric column whose first and last ``drift_fraction`` of rows differ, along the file
    and along each date of ``dates``: a Kolmogorov-Smirnov distance of at least ``drift_min_d`` and
    a p-value below ``drift_alpha`` after Bonferroni over the columns and orders read. The columns
    whose ends along the file hold fewer than ``min_cell`` rows are named as too few rows, and a
    date with too few cells that parse to order the rows is named as not read."""
    a = table.args
    frame = table.frame
    orders: list[tuple[str | None, pd.Index]] = [(None, frame.index)]
    unordered: list[str] = []
    for date in a.dates:
        parsed = pd.to_datetime(frame[date], errors="coerce", format="mixed").dropna()
        if int(len(parsed) * a.drift_fraction) < a.min_cell:
            unordered.append(date)
            continue
        orders.append((date, parsed.sort_values(kind="stable").index))
    tests = len(table.numeric) * len(orders)
    short = [
        c for c in table.numeric if int(frame[c].notna().sum() * a.drift_fraction) < a.min_cell
    ]
    found: list[Found] = [Skip(short, TOO_FEW_ROWS)] if short else []
    if unordered:
        found.append(Skip(unordered, NOT_READ))
    for by, order in orders:
        for column in table.numeric:
            values = frame[column].loc[order].dropna()
            result = _ends(values, a)
            if result is None:
                continue
            distance, p_value = result
            if distance >= a.drift_min_d and p_value * tests < a.drift_alpha:
                statistic = {
                    "name": "ks_d",
                    "value": _rounded(distance),
                    "p_value": _rounded(p_value),
                }
                named = [column] if by is None else [column, by]
                found.append(Hit(named, {"n_rows": len(values)}, statistic))
    return found


def linear_combination(table: Table) -> list[Found]:
    """The numeric columns the others reproduce: a variance inflation factor of at least
    ``linear_vif`` over the rows complete in the columns with at most ``linear_max_missing`` of
    their cells missing, the first ``max_columns`` of them. A column that varies and is left out by
    either limit is named as not read."""
    a = table.args
    frame = table.frame
    usable = [
        c
        for c in table.numeric
        if frame[c].nunique() >= 2 and frame[c].isna().mean() <= a.linear_max_missing
    ][: a.max_columns]
    left = [c for c in table.numeric if c not in usable and frame[c].nunique() >= 2]
    unread: list[Found] = [Skip(left, NOT_READ)] if left else []
    if len(usable) < 2:
        return unread
    complete = frame[usable].dropna()
    if len(complete) < max(a.min_cell, len(usable) + 2):
        return [Skip(usable, TOO_FEW_ROWS), *unread]
    values = factors(complete.to_numpy(dtype=float))
    above = [(v, c) for v, c in zip(values, usable, strict=True) if v >= a.linear_vif]
    if not above:
        return unread
    statistic = {"name": "vif", "value": _rounded(max(v for v, _ in above))}
    return [Hit([c for _, c in above], {"n_rows": len(complete)}, statistic), *unread]
