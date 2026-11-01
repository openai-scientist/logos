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


def test_a_symmetric_column_is_left_alone():
    assert _found(pd.DataFrame({"score": _normal()})) == []


def test_a_long_right_tail_is_reported_as_skew_without_a_sign():
    x = np.random.default_rng(1).lognormal(0, 2, N)
    (item,) = _found(pd.DataFrame({"income": x}))
    assert item["column"] == "income"
    assert item["skew"] >= 0.5
    assert item["negative"] is False


def test_a_long_left_tail_is_reported_with_the_negative_mark():
    x = -np.random.default_rng(1).lognormal(0, 2, N)
    (item,) = _found(pd.DataFrame({"debt": x}))
    assert item["negative"] is True
    assert item["skew"] >= 0.5


def test_one_wild_value_is_counted_but_its_count_is_hidden_below_min_cell():
    x = _normal()
    x[7] = 5000.0
    (item,) = _found(pd.DataFrame({"age": x}))
    assert item["n_beyond"] is None  # one row is below min_cell
    assert item["skew"] < 0.5


def test_enough_wild_values_are_counted():
    x = _normal()
    x[:8] = 5000.0
    # a value shared by 8 rows is a suspect code; set aside, nothing is left to report
    assert _found(pd.DataFrame({"age": x})) == []
    x[:8] = np.linspace(4000, 6000, 8)
    (item,) = _found(pd.DataFrame({"age": x}))
    assert item["n_beyond"] == 8


def test_the_distance_is_in_spreads_so_a_rescaled_column_gives_the_same_answer():
    x = _normal()
    x[:8] = np.linspace(400, 600, 8)
    first = _found(pd.DataFrame({"a": x}))
    second = _found(pd.DataFrame({"a": x * 1000}))
    assert first == second and first


def test_a_declared_missing_code_is_not_an_extreme_value():
    x = _normal()
    x[:3] = -99.0
    assert _found(pd.DataFrame({"age": x}), declared={"age": ["-99"]}) == []


def test_a_table_with_few_rows_is_not_read():
    x = np.append(_normal()[:20], 9000.0)
    assert _found(pd.DataFrame({"age": x})) == []


def test_a_column_of_text_numbers_is_read_as_numbers_and_a_bool_is_skipped():
    x = _normal()
    x[:8] = np.linspace(4000, 6000, 8)
    frame = pd.DataFrame({"age": [str(v) for v in x], "flag": [True, False] * (N // 2)})
    assert [i["column"] for i in _found(frame)] == ["age"]


def test_only_the_first_max_columns_are_read():
    x = _normal()
    x[:8] = np.linspace(4000, 6000, 8)
    frame = pd.DataFrame({"a": _normal(2), "b": x})
    assert extreme_values(frame, ["a", "b"], {}, 10.0, 0.5, 5, 1) == []


def test_no_row_value_leaves_in_the_answer():
    x = _normal()
    x[:8] = np.linspace(4000, 6000, 8)
    (item,) = _found(pd.DataFrame({"age": x}))
    assert set(item) == {"column", "n_beyond", "skew", "negative", "lopsided"}
