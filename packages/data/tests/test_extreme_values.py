import numpy as np
import pandas as pd

from logos_data.numeric_anomalies import extreme_values, scaled_rows
from logos_data.params import Params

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


def test_a_few_values_across_a_gap_are_told_and_a_long_tail_is_not():
    rng = np.random.default_rng(4)
    x = rng.uniform(20, 60, N)
    x[:6] = 104  # nearer than ten robust spreads
    tail = np.sort(rng.lognormal(3, 0.6, N))
    found = {i["column"]: i for i in _found(pd.DataFrame({"age": x, "income": tail}))}
    assert (found["age"]["n_apart"], found["age"]["n_beyond"]) == (6, 0)
    assert not found.get("income", {}).get("n_apart")


def test_no_row_value_leaves_in_the_answer():
    x = _normal()
    x[:8] = np.linspace(4000, 6000, 8)
    (item,) = _found(pd.DataFrame({"age": x}))
    assert set(item) == {"column", "n_beyond", "n_apart", "skew", "negative", "lopsided"}
    assert item["n_beyond"] == 8
    assert not {v for v in item.values() if isinstance(v, float)} & set(x.tolist())


def test_a_tail_of_real_values_that_goes_on_to_the_rest_is_no_other_unit():
    p = Params()
    rng = np.random.default_rng(8)
    values = pd.Series(rng.normal(10_000, 900, 600).round(2))
    # a low tail a tenth of the rest, its median brought back among the rest, but it goes on to
    # the rest with no gap: the widest step of the column lies inside the tail, not before it
    tail = [300, 680, 740, 800, 850, 900, 950, 1000, 1050, 1100, 1150, 1200, 1500, 2200, 3300]
    values.iloc[: len(tail) + 2] = [*tail, 5000, 7000]
    frame = pd.DataFrame({"x": values})
    assert scaled_rows(frame, ["x"], {}, p.outlier_distance, p.min_cell, 10, p=p) == []
    # the same rows ten times apart from a rest with no tail: another unit
    moved = pd.Series(rng.normal(10_000, 900, 600).round(2))
    moved.iloc[:15] = moved.iloc[:15] / 10
    (found,) = scaled_rows(pd.DataFrame({"x": moved}), ["x"], {}, p.outlier_distance, 5, 10, p=p)
    assert (found["n_rows"], found["power"], found["side"]) == (15, 10, "below")
