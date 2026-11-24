import numpy as np
import pandas as pd

from logos_tables.numeric_anomalies import extreme_values

N = 400


def _found(frame, declared=None, distance=10.0, skew_max=0.5, min_cell=5):
    return extreme_values(
        frame, list(frame.columns), declared or {}, distance, skew_max, min_cell, 50
    )


def _normal(seed=0):
    return np.random.default_rng(seed).normal(50, 10, N)


def test_one_wild_value_is_counted_but_its_count_is_hidden_below_min_cell():
    x = _normal()
    x[7] = 5000.0
    (item,) = _found(pd.DataFrame({"age": x}))
    assert item["n_beyond"] is None  # one row is below min_cell
    assert item["skew"] < 0.5


def test_a_coded_scale_is_never_lopsided_and_a_continuous_skewed_column_is():
    rng = np.random.default_rng(1)
    coded = rng.choice([1, 2, 3, 4, 5], N, p=[0.55, 0.1, 0.15, 0.1, 0.1])
    skewed = rng.lognormal(0, 2, N)
    found = {i["column"]: i for i in _found(pd.DataFrame({"coded": coded, "skewed": skewed}))}
    assert "coded" not in found
    assert found["skewed"]["lopsided"]


def test_no_row_value_leaves_in_the_answer():
    x = _normal()
    x[:8] = np.linspace(4000, 6000, 8)
    (item,) = _found(pd.DataFrame({"age": x}))
    assert set(item) == {"column", "n_beyond", "skew", "negative", "lopsided"}
