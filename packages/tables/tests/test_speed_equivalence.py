"""The faster readings of a table give the answers of the plain ones, cell for cell."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2_contingency

from logos_tables.harmonise import numbers_of
from logos_tables.screening import completeness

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
