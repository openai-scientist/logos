"""The faster readings of a table give the answers of the plain ones, cell for cell."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2_contingency

from logos_data.harmonise import numbers_of
from logos_data.screening import completeness

_EDGE = [
    "1", "1.0", " 5", "5 ", "1e3", "-0", "inf", "-inf", "nan", "", "1,000", "0x10", "1_000",
    "+7", ".5", "5.", "9223372036854775807", "9223372036854775808", "abc", None, "True", "1 2",
]  # fmt: skip


@pytest.mark.parametrize("dtype", ["string", "object", "str"])
def test_numbers_are_read_as_pandas_reads_them(dtype):
    for cells in (_EDGE * 3, ["1", "2", "3", "2"], [None, None], []):
        series = pd.Series(cells, dtype=dtype)
        for part in (series, series.dropna()):
            pd.testing.assert_series_equal(pd.to_numeric(part, errors="coerce"), numbers_of(part))


def _crosstab_effect(answered, cells, min_cell, max_levels):
    keep = cells.notna().to_numpy()
    mask = answered[keep]
    table = pd.crosstab(cells[keep].astype(str).to_numpy(), mask)
    if len(table) > max_levels:
        return None
    table = table[table.sum(axis=1) >= min_cell]
    if table.shape[0] < 2 or table.shape[1] < 2:
        return None
    statistic, p_value, _, _ = chi2_contingency(table, correction=False)
    return float(np.sqrt(statistic / table.to_numpy().sum())), float(p_value)


def test_the_effect_of_a_category_on_answering_is_that_of_the_crosstab():
    rng = np.random.default_rng(5)
    n = 600
    answered = rng.random(n) < 0.6
    cells = pd.Series(rng.choice(["a", "b", "c", "d", "rare"], n, p=[0.3, 0.3, 0.2, 0.19, 0.01]))
    cells[rng.random(n) < 0.1] = None
    cells = cells.where(~(cells == "rare") | (np.arange(n) < 3))
    for min_cell, max_levels in ((5, 30), (1, 30), (5, 3)):
        got = completeness._effect(answered, cells, False, min_cell, max_levels)
        assert got == _crosstab_effect(answered, cells, min_cell, max_levels)
    assert got is None  # three levels allowed, four present
    kept = completeness._effect(answered, cells, False, 5, 30)
    assert kept != completeness._effect(answered, cells.where(cells != "a"), False, 5, 30)


def _factors_one_by_one(design):
    """The factors as first written: each column regressed on the others, one by one."""
    from logos_data.collinearity import VIF_CAP

    n, p = design.shape
    spread = design.std(axis=0)
    z = (design - design.mean(axis=0)) / np.where(spread > 0, spread, 1.0)
    out = []
    for j in range(p):
        if p == 1:
            out.append(1.0)
            continue
        others = np.delete(z, j, axis=1)
        beta, *_ = np.linalg.lstsq(others, z[:, j], rcond=None)
        residual = float(((z[:, j] - others @ beta) ** 2).sum())
        total = float((z[:, j] ** 2).sum())
        unexplained = residual / total if total > 0 else 1.0
        out.append(VIF_CAP if unexplained <= 1.0 / VIF_CAP else min(1.0 / unexplained, VIF_CAP))
    return out


def test_the_inflation_factors_read_at_once_are_those_read_one_column_at_a_time():
    import time

    from logos_data.collinearity import factors

    rng = np.random.default_rng(9)
    base = rng.normal(size=(3000, 6))
    near = base @ rng.normal(size=(6, 3)) + rng.normal(0, 0.05, (3000, 3))
    tables = {
        "independent": base,
        "close to a sum": np.hstack([base, near]),
        "an exact sum": np.hstack([base, base[:, :2].sum(axis=1, keepdims=True)]),
        "a constant": np.hstack([base, np.ones((3000, 1))]),
        "one column": base[:, :1],
        "whole numbers": rng.integers(0, 1000, (3000, 40)).astype(float),
    }
    for name, design in tables.items():
        assert factors(design) == pytest.approx(_factors_one_by_one(design), rel=1e-9), name
    wide = rng.integers(0, 1000, (5_000, 60)).astype(float)
    start = time.perf_counter()
    factors(wide)
    at_once = time.perf_counter() - start
    start = time.perf_counter()
    _factors_one_by_one(wide)
    assert at_once * 10 < time.perf_counter() - start


def _constant_within_all_rows(codes, rows, answers):
    """Which columns hold one value within every unit, read on every row at once."""
    from logos_data.units import _NO_CODE

    order = rows[np.argsort(codes[rows], kind="stable")]
    units = codes[order]
    starts = np.flatnonzero(np.r_[True, units[1:] != units[:-1]])
    seen = answers[order]
    high = np.maximum.reduceat(seen, starts, axis=0)
    low = np.minimum.reduceat(np.where(seen < 0, _NO_CODE, seen), starts, axis=0)
    return ((high < 0) | (high == low)).all(axis=0) & (low.min(axis=0) < high.max(axis=0))


def test_the_columns_constant_within_units_are_found_as_on_every_row():
    import time

    from logos_data.units import _constant_within

    rng = np.random.default_rng(4)
    n, units = 30_000, 600
    person = rng.integers(0, units, n)
    late = np.where(np.arange(n) > n - 50, (person + 1) % 7, person % 7)  # breaks in the last rows
    columns = [person % 5, person // 3, late, rng.integers(0, 9, n), np.full(n, 2), person % 2]
    columns += [rng.integers(0, 1000, n) for _ in range(150)]
    answers = np.column_stack(columns).astype(np.int32)
    answers[rng.random(n) < 0.01, 0] = -1  # a missing cell takes no part
    rows = np.flatnonzero(person >= 0)
    got = _constant_within(person, rows, answers)
    assert got.tolist() == _constant_within_all_rows(person, rows, answers).tolist()
    assert got[:6].tolist() == [True, True, False, False, False, True]
    start = time.perf_counter()
    for _ in range(5):
        _constant_within(person, rows, answers)
    once = time.perf_counter() - start
    start = time.perf_counter()
    for _ in range(5):
        _constant_within_all_rows(person, rows, answers)
    assert once * 4 < time.perf_counter() - start
