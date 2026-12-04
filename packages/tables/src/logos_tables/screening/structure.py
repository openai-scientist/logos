"""How the rows of a table depend on each other and on their place: columns that repeat within a
unit, columns that change along the file or along a date, columns that other columns reproduce,
and exposures that some rows could never have received.

A blind check is given no value of an outcome, so a positivity model cannot read one: an exposure
that is an outcome, or a covariate that is one, takes no part."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit, kolmogorov, logit

from logos_tables.collinearity import factors
from logos_tables.screening.logit import coded, fit
from logos_tables.screening.model import (
    DECIMALS,
    NOT_READ,
    TOO_FEW_ROWS,
    Clear,
    Found,
    Hit,
    Skip,
    Table,
    shown_share,
)
from logos_tables.unit_icc import intraclass

_ATTRIBUTE_OF_UNIT = 1 - 1e-9  # a share this high means the column is one value per unit
_SORTED_BY = 0.999  # a rank correlation with the row order this high means the file is sorted on it
_NOT_MEASURED = "not_measured"
_NO_COVARIATES = "no_covariates"
_TOO_FEW_UNITS = "too_few_units"  # a column of fewer units than the check reads
_TOO_FEW_ROWS_PER_UNIT = "too_few_rows_per_unit"  # fewer than two rows a unit: no ICC to read
_MANY_LEVELS = "many_levels"  # a covariate of more levels than the model reads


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


def _contrasts(cells: pd.Series, is_number: bool, a) -> list[pd.Series]:
    """One indicator per contrast of an exposure: a number with more than two values as above its
    median, two levels as one of them, more levels as each against the rest."""
    if is_number and cells.nunique() > 2:
        return [(cells > cells.median()).astype(float).where(cells.notna())]
    text = cells.astype(str).where(cells.notna())
    levels = sorted(str(lv) for lv, n in text.value_counts().items() if n >= a.min_cell)
    if not 2 <= len(levels) <= a.max_levels:
        return []
    return [
        (text == lv).astype(float).where(text.notna())
        for lv in (levels[1:] if len(levels) == 2 else levels)
    ]


def _many_levels(cells: pd.Series, a) -> bool:
    """Whether a category has more than ``max_levels`` levels of at least ``min_cell`` rows."""
    counts = cells.astype(str).where(cells.notna()).value_counts()
    return int((counts >= a.min_cell).sum()) > a.max_levels


def preference(chance: np.ndarray, share: float) -> np.ndarray:
    """The chance of a contrast set against its share of all the rows, as the preference score of
    Walker et al. (2013, Comparative Effectiveness Research 3:11-20, equation 1): the logit of the
    chance less the logit of the share, back to a chance. A row whose covariates change nothing
    scores 0.5 whatever the share is; a row to which the contrast is far less (more) likely than to
    the rows overall scores near 0 (1)."""
    return expit(logit(chance) - logit(share))


def positivity(table: Table) -> list[Found]:
    """For each exposure of ``positivity``, the rows whose preference for a contrast of it, from a
    logistic regression on its covariates and set against the share of the contrast over the rows
    used (``preference``), lies outside ``positivity_bound`` and one minus it. A finding when the
    worst contrast holds at least ``positivity_share_max`` of its rows outside. An absolute bound
    on the chance would flag every row of a contrast that few rows have, whatever the covariates.

    A model with fewer than ``positivity_min_rows_per_parameter`` rows per parameter, the intercept
    counted, fits its own rows: its chances reach the bound whatever the exposure is, so a contrast
    like that gives no conclusion."""
    a = table.args
    frame = table.frame
    numeric = set(table.numeric)
    measured = numeric | set(table.categorical)
    found: list[Found] = []
    for pair in a.positivity:
        if pair.exposure not in measured:
            found.append(Skip([pair.exposure], _NOT_MEASURED))
            continue
        parts = {
            c: part
            for c in pair.covariates
            if c in measured
            and c != pair.exposure
            and (part := coded(frame[c], c in numeric, a.min_cell, a.max_levels)) is not None
        }
        names = [pair.exposure, *parts]
        wide = [
            c
            for c in pair.covariates
            if c in measured
            and c not in numeric
            and c != pair.exposure
            and _many_levels(frame[c], a)
        ]
        if wide:
            # the model leaves out a covariate of too many levels: it has not looked at it
            found.append(Skip([pair.exposure, *wide], _MANY_LEVELS))
        if not parts:
            found.append(Skip(names, _NO_COVARIATES))
            continue
        design = pd.concat(parts.values(), axis=1)
        worst: tuple[float, int, int] | None = None
        for treated in _contrasts(frame[pair.exposure], pair.exposure in numeric, a):
            rows = design.join(treated.rename("__treated__")).dropna()
            y = rows.pop("__treated__").to_numpy(dtype=float)
            parameters = design.shape[1] + 1
            per_parameter = a.positivity_min_rows_per_parameter * parameters
            least = max(a.min_cell, parameters + 1, per_parameter)
            if len(y) < least or y.sum() in (0, len(y)):
                continue
            chance, _ = fit(rows.to_numpy(dtype=float), y)
            score = preference(chance, float(y.mean()))
            outside = int(((score < a.positivity_bound) | (score > 1 - a.positivity_bound)).sum())
            if worst is None or outside / len(y) > worst[0]:
                worst = (outside / len(y), outside, len(y))
        if worst is None:
            found.append(Skip(names, TOO_FEW_ROWS))
        elif worst[0] >= a.positivity_share_max:
            statistic = {
                "name": "outside_share",
                "value": shown_share(worst[1], worst[2], a.min_cell),
            }
            found.append(Hit(names, {"n_rows": worst[2], "n_outside": worst[1]}, statistic))
    return found
