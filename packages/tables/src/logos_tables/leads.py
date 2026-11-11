"""The relation of each candidate column with one target column, with a noise bar from shuffles.

The operation ``lead_scan`` reads the exploration part of the split only: its ``rows`` are
required and may name no other part, so a confirmation row never shapes a lead. For each candidate
it answers the two-sided p value of the test of its relation with the target (the test of
``covariate_screen.related_p``) and the rows used, or the fixed reason it was not tested.

The noise bar is the single-step minP bar of Westfall and Young (Resampling-Based Multiple Testing,
1993): the values of the target are shuffled over the rows that hold one, ``permutations`` times
with a seeded generator; each shuffle keeps the smallest p value of all tested candidates, and the
bar is the ``level`` quantile of those smallest values. A candidate whose p value is below the bar
beats what chance gives the best of the whole family, so the bar already pays for the number of
candidates. The shuffles are tested in blocks of matrices, with the same tests as ``related_p``.
Only column names, p values and row counts leave."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, field_validator
from scipy import stats

from logos_tables.covariate_screen import (
    CONSTANT,
    MANY_LEVELS,
    MOSTLY_MISSING,
    TOO_FEW_ROWS,
    _cells,
    related_p,
)
from logos_tables.relations import UNKNOWN_COLUMN, Column, Rows, _part_rows

Answer = dict[str, Any]

NO_TARGET_VARIATION = "no_target_variation"


class LeadScanArgs(BaseModel):
    target: Column
    candidates: list[Column] = Field(min_length=1, max_length=60)
    rows: Rows  # required: the exploration part only
    min_cell: int = Field(ge=1)  # complete rows a test needs
    max_levels: int = Field(ge=2)  # most levels of a categorical candidate
    filled_min: float = Field(0.5, gt=0, le=1)  # least share of the rows a candidate must fill
    permutations: int = Field(200, ge=20, le=2000)
    seed: int = Field(ge=0)
    level: float = Field(0.05, gt=0, lt=0.5)  # chance that noise alone beats the bar

    @field_validator("rows")
    @classmethod
    def _exploration_only(cls, rows: Rows) -> Rows:
        if rows.parts != ["exploration"]:
            raise ValueError("a lead scan reads the exploration part only")
        return rows


def _reason(values: pd.Series, column: Column, a: LeadScanArgs) -> str | None:
    if len(values) == 0 or values.notna().mean() < a.filled_min:
        return MOSTLY_MISSING
    if values.nunique() < 2:
        return CONSTANT
    if column.kind != "numeric" and values.nunique() > a.max_levels:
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


def _shuffled_minima(
    target: pd.Series, numeric: bool, kept: list[tuple[pd.Series, bool]], a: LeadScanArgs
) -> np.ndarray:
    """The smallest p value of all candidates under each shuffle of the target's values over the
    rows that hold one."""
    held = target.notna().to_numpy()
    values = target[held]
    base, k = (values.to_numpy(dtype=float), 0) if numeric else _coded(values)
    rng = np.random.default_rng(a.seed)
    orders = np.stack([rng.permutation(len(base)) for _ in range(a.permutations)])
    smallest = np.ones(a.permutations)
    for candidate, is_number in kept:
        cells = candidate[held]
        both = cells.notna().to_numpy()
        x, kc = (cells[both].to_numpy(dtype=float), 0) if is_number else _coded(cells[both])
        for start in range(0, a.permutations, BLOCK):
            shuffled = base[orders[start : start + BLOCK]][:, both]
            p = _shuffled_p(shuffled, numeric, k, x, is_number, kc)
            block = slice(start, start + len(p))
            smallest[block] = np.minimum(smallest[block], _p_or_one(p))
    return smallest


def _p(target: pd.Series, numeric: bool, values: pd.Series, is_number: bool) -> float | None:
    both = target.notna() & values.notna()
    return related_p(target[both], numeric, values[both], is_number)


def lead_scan(frame: pd.DataFrame, args: dict[str, Any]) -> Answer:
    """The operation ``lead_scan``: per candidate its p value against the target (``tests``, with
    the rows used) or the reason it was left out (``skipped``), and the ``noise_bar``."""
    a = LeadScanArgs.model_validate(args)
    names = [a.target.name, *(c.name for c in a.candidates)]
    if not set(names) <= {str(c) for c in frame.columns}:
        return {"error": UNKNOWN_COLUMN}
    try:
        rows = _part_rows(frame, a.rows)
    except ValueError:  # the split is by a unit column the table lacks
        return {"error": UNKNOWN_COLUMN}
    target = _cells(rows, a.target)
    numeric = a.target.kind == "numeric"
    tests: list[Answer] = []
    skipped: list[Answer] = []
    kept: list[tuple[pd.Series, bool]] = []
    for column in a.candidates:
        if column.name == a.target.name:
            continue
        values = _cells(rows, column)
        reason = _reason(values, column, a)
        if reason is None and target.nunique() < 2:
            reason = NO_TARGET_VARIATION
        n = int((target.notna() & values.notna()).sum())
        p = None
        if reason is None and n >= a.min_cell:
            p = _p(target, numeric, values, column.kind == "numeric")
        if reason is None:
            reason = TOO_FEW_ROWS if n < a.min_cell else (None if p is not None else CONSTANT)
        if reason is not None:
            skipped.append({"column": column.name, "reason": reason})
            continue
        tests.append({"column": column.name, "p_value": p, "n": n})
        kept.append((values, column.kind == "numeric"))
    bar = None
    if kept:
        smallest = _shuffled_minima(target, numeric, kept, a)
        bar = float(np.quantile(smallest, a.level, method="lower"))
    return {
        "lead_scan": {
            "target": a.target.name,
            "tests": tests,
            "skipped": skipped,
            "noise_bar": {"p_value": bar, "permutations": a.permutations, "level": a.level},
        }
    }
