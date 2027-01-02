"""The relation of each candidate column with one target column, with a noise bar from shuffles.

``scan`` is given the cells of the rows to read (the caller chooses them: the exploration part
only). For each candidate it answers the two-sided p value of the test of its relation with the
target (``related.related_p``) and the rows used, or the fixed reason it was not tested.

The noise bar is the single-step minP bar of Westfall and Young (Resampling-Based Multiple Testing,
1993): the values of the target are shuffled over the rows that hold one, ``permutations`` times
with a seeded generator; each shuffle keeps the smallest p value of all tested candidates, and the
bar is the ``level`` quantile of those smallest values. A candidate whose p value is below the bar
beats what chance gives the best of the whole family, so the bar already pays for the number of
candidates. The shuffles are tested in blocks of matrices, with the same tests as ``related_p``.

Rows of one unit resemble each other, so shuffling them one by one would make chance look too weak.
With ``units`` whole units are shuffled: each takes the values of another, in their order from a
random start, drawn again from the start when it holds more rows. What a unit's rows share stays
shared, whether a column is constant within a unit or varies there. A test that takes the rows as
independent is then too sure by a factor of its own for each candidate, so each is first deflated by
how strong chance alone makes it (the mean of -ln p over the shuffles, 1 for a fair test; as
genomic control does, Devlin and Roeder 1999): one bar then reads them all.
Only column names, p values and row counts leave."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from logos_data.related import CONSTANT, MANY_LEVELS, MOSTLY_MISSING, TOO_FEW_ROWS, related_p

Answer = dict[str, Any]

NO_TARGET_VARIATION = "no_target_variation"


def _reason(values: pd.Series, is_number: bool, filled_min: float, max_levels: int) -> str | None:
    if len(values) == 0 or values.notna().mean() < filled_min:
        return MOSTLY_MISSING
    if values.nunique() < 2:
        return CONSTANT
    if not is_number and values.nunique() > max_levels:
        return MANY_LEVELS
    return None


#: Shuffles tested in one block of matrices, so a large table stays within memory.
BLOCK = 25


def _p_or_one(p: np.ndarray) -> np.ndarray:
    """A test that is not defined for a shuffle (no spread, one group) counts as no relation."""
    return np.where(np.isfinite(p), p, 1.0)


def _pearson(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Pearson's test of each row of ``y`` with ``x``."""
    yc = y - y.mean(axis=1, keepdims=True)
    xc = x - x.mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        r = (yc @ xc) / np.sqrt((yc**2).sum(axis=1) * (xc**2).sum())
        r = np.clip(r, -1.0, 1.0)
        df = len(x) - 2
        t = r * np.sqrt(df / ((1 - r) * (1 + r)))
    return 2 * stats.t.sf(np.abs(t), df)


def _groups(count: np.ndarray, total: np.ndarray, squares: np.ndarray) -> np.ndarray:
    """Welch's t test (two groups) or the one-way F test (three or more) of each row, from the
    count, sum and sum of squares of each group; an empty group is no group."""
    with np.errstate(divide="ignore", invalid="ignore"):
        present = count > 0
        k = present.sum(axis=1)
        mean = np.where(present, total / np.where(present, count, 1), 0.0)
        within = squares - count * mean**2  # each group's sum of squares around its mean
        n = count.sum(axis=1)
        p = np.full(len(count), np.nan)
        many = k >= 3
        if many.any():
            grand = total.sum(axis=1) / n
            between = (count * (mean - grand[:, None]) ** 2).sum(axis=1)
            ssw = within.sum(axis=1)
            f = (between / (k - 1)) / (ssw / (n - k))
            p = np.where(many & (ssw > 0), stats.f.sf(f, k - 1, n - k), p)
        two = k == 2
        if two.any():
            order = np.argsort(~present, axis=1, kind="stable")[:, :2]
            c = np.take_along_axis(count, order, axis=1)
            m = np.take_along_axis(mean, order, axis=1)
            v = np.take_along_axis(within, order, axis=1) / (c - 1)
            se2 = v[:, 0] / c[:, 0] + v[:, 1] / c[:, 1]
            t = (m[:, 0] - m[:, 1]) / np.sqrt(se2)
            df = se2**2 / (
                (v[:, 0] / c[:, 0]) ** 2 / (c[:, 0] - 1) + (v[:, 1] / c[:, 1]) ** 2 / (c[:, 1] - 1)
            )
            ok = two & (c.min(axis=1) >= 2) & (se2 > 0)
            p = np.where(ok, 2 * stats.t.sf(np.abs(t), df), p)
    return p


def _number_by_fixed_groups(y: np.ndarray, codes: np.ndarray, k: int) -> np.ndarray:
    """Each row of numbers ``y`` across the fixed groups ``codes`` of a categorical candidate."""
    onehot = np.eye(k)[codes]
    count = np.broadcast_to(onehot.sum(axis=0), (len(y), k))
    return _groups(count, y @ onehot, (y**2) @ onehot)


def _bins(codes: np.ndarray, k: int, weights: np.ndarray | None = None) -> np.ndarray:
    """Per row of ``codes``, the count (or the sum of ``weights``) of each code."""
    flat = (np.arange(len(codes))[:, None] * k + codes).ravel()
    w = None if weights is None else np.broadcast_to(weights, codes.shape).ravel()
    return np.bincount(flat, weights=w, minlength=len(codes) * k).reshape(len(codes), k)


def _number_by_shuffled_groups(codes: np.ndarray, k: int, x: np.ndarray) -> np.ndarray:
    """A numeric candidate ``x`` across the groups that each row of target ``codes`` gives."""
    return _groups(_bins(codes, k).astype(float), _bins(codes, k, x), _bins(codes, k, x**2))


def _chi_square(codes: np.ndarray, k: int, other: np.ndarray, kc: int) -> np.ndarray:
    """Pearson's chi-square of each row of target ``codes`` with the candidate's codes."""
    table = _bins(codes * kc + other, k * kc).reshape(len(codes), k, kc)
    rows, cols = table.sum(axis=2), table.sum(axis=1)
    n = rows.sum(axis=1)
    expected = rows[:, :, None] * cols[:, None, :] / n[:, None, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        stat = np.where(expected > 0, (table - expected) ** 2 / expected, 0.0).sum(axis=(1, 2))
    df = ((rows > 0).sum(axis=1) - 1) * ((cols > 0).sum(axis=1) - 1)
    return np.where(df > 0, stats.chi2.sf(stat, np.maximum(df, 1)), np.nan)


def _coded(values: pd.Series) -> tuple[np.ndarray, int]:
    codes, levels = pd.factorize(values.astype(str), sort=True)
    return codes, len(levels)


def _shuffled_p(
    shuffled: np.ndarray, numeric: bool, k: int, x: np.ndarray, is_number: bool, kc: int
) -> np.ndarray:
    """The p value of each shuffled target (a row of ``shuffled``) with one candidate."""
    if numeric and is_number:
        return _pearson(shuffled, x)
    if numeric:
        return _number_by_fixed_groups(shuffled, x, kc)
    if is_number:
        return _number_by_shuffled_groups(shuffled, k, x)
    return _chi_square(shuffled, k, x, kc)


def _unit_order(rows: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    """One shuffle of whole units: for each row, the row whose value it takes. ``rows``: the rows
    of each unit."""
    order = np.empty(sum(map(len, rows)), dtype=np.int64)
    for unit, giver in enumerate(rng.permutation(len(rows))):
        given = rows[giver]
        order[rows[unit]] = np.resize(np.roll(given, rng.integers(len(given))), len(rows[unit]))
    return order


def _shuffled_minima(
    target: pd.Series,
    numeric: bool,
    kept: list[tuple[pd.Series, bool]],
    permutations: int,
    seed: int,
    units: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """The smallest p value of all candidates under each shuffle of the target's values over the
    rows that hold one, and how much too sure the test of each candidate is (1: not at all)."""
    held = target.notna().to_numpy()
    values = target[held]
    base, k = (values.to_numpy(dtype=float), 0) if numeric else _coded(values)
    rng = np.random.default_rng(seed)
    if units is None:
        orders = np.stack([rng.permutation(len(base)) for _ in range(permutations)])
    else:
        codes = units[held]
        rows = np.split(np.argsort(codes, kind="stable"), np.cumsum(np.unique(codes,
                        return_counts=True)[1])[:-1])  # fmt: skip
        orders = np.stack([_unit_order(rows, rng) for _ in range(permutations)])
    smallest, too_sure = np.ones(permutations), np.ones(len(kept))
    for i, (candidate, is_number) in enumerate(kept):
        cells = candidate[held]
        both = cells.notna().to_numpy()
        x, kc = (cells[both].to_numpy(dtype=float), 0) if is_number else _coded(cells[both])
        p = np.concatenate([
            _p_or_one(_shuffled_p(base[orders[start : start + BLOCK]][:, both], numeric, k, x,
                                  is_number, kc))
            for start in range(0, permutations, BLOCK)
        ])  # fmt: skip
        if units is not None:
            too_sure[i] = max(1.0, float(-np.log(np.maximum(p, 1e-300)).mean()))
        smallest = np.minimum(smallest, p ** (1 / too_sure[i]))
    return smallest, too_sure


def _related_p_value(
    target: pd.Series, numeric: bool, values: pd.Series, is_number: bool
) -> float | None:
    both = target.notna() & values.notna()
    return related_p(target[both], numeric, values[both], is_number)


def scan(
    target_name: str,
    target: pd.Series,
    numeric: bool,
    candidates: list[tuple[str, pd.Series, bool]],
    *,
    min_cell: int,
    max_levels: int,
    filled_min: float,
    permutations: int,
    seed: int,
    level: float,
    units: np.ndarray | None = None,
) -> Answer:
    """Per candidate (name, aligned cells, whether it is a number) its p value against ``target``
    (``tests``, with the rows used) or the reason it was left out (``skipped``), and the
    ``noise_bar``: the ``level`` quantile of the smallest p value of the family under
    ``permutations`` seeded shuffles of the target. ``units``: a code for each row when rows of one
    unit repeat (``units.whole_units``); whole units are then shuffled and each p value is the
    deflated one."""
    tests: list[Answer] = []
    skipped: list[Answer] = []
    kept: list[tuple[pd.Series, bool]] = []
    for name, values, is_number in candidates:
        if name == target_name:
            continue
        reason = _reason(values, is_number, filled_min, max_levels)
        if reason is None and target.nunique() < 2:
            reason = NO_TARGET_VARIATION
        n = int((target.notna() & values.notna()).sum())
        p = None
        if reason is None and n >= min_cell:
            p = _related_p_value(target, numeric, values, is_number)
        if reason is None:
            reason = TOO_FEW_ROWS if n < min_cell else (None if p is not None else CONSTANT)
        if reason is not None:
            skipped.append({"column": name, "reason": reason})
            continue
        tests.append({"column": name, "p_value": p, "n": n})
        kept.append((values, is_number))
    bar = None
    if kept:
        smallest, too_sure = _shuffled_minima(target, numeric, kept, permutations, seed, units)
        for test, factor in zip(tests, too_sure, strict=True):
            test["p_value"] = test["p_value"] ** (1 / factor)
        bar = float(np.quantile(smallest, level, method="lower"))
    return {
        "target": target_name,
        "tests": tests,
        "skipped": skipped,
        "noise_bar": {"p_value": bar, "permutations": permutations, "level": level},
    }
