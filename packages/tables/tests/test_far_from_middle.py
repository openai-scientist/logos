"""The rows the sensitivity fork leaves out are the rows the extreme-value check counted."""

import numpy as np
import pandas as pd

from logos_tables.numeric_anomalies import extreme_values, far_from_middle

DISTANCE = 10.0


def _column() -> pd.Series:
    rng = np.random.default_rng(3)
    values = rng.normal(50, 5, 2000)
    values[:25] = rng.uniform(300, 500, 25)  # far from the rest, each value its own
    return pd.Series(values.round(3))


def _coded_column() -> pd.Series:
    """70% of the rows read N(50, 5); 30% hold the declared code -1; 20 rows sit 60 above the middle
    of the answers, which is far for the spread of the answers but not for the spread of the whole
    column with its code in."""
    rng = np.random.default_rng(5)
    values = rng.normal(50, 5, 2000)
    values[:20] = 110.0 + rng.normal(0, 0.5, 20)
    values[1400:] = -1.0
    return pd.Series(values.round(3))


def test_the_far_rows_are_the_ones_the_check_counts():
    column = _column()
    answer = extreme_values(pd.DataFrame({"x": column}), ["x"], {}, DISTANCE, 0.9, 5, 10)
    rows = far_from_middle(column, DISTANCE)
    assert answer[0]["n_beyond"] == 25
    assert int(rows.sum()) == 25 and rows.iloc[:25].all()


def test_a_declared_code_is_set_aside_and_the_far_rows_are_the_ones_the_check_counts():
    column = _coded_column()
    declared = {"x": ["-1"]}
    answer = extreme_values(pd.DataFrame({"x": column}), ["x"], declared, DISTANCE, 0.9, 5, 10)
    rows = far_from_middle(column, DISTANCE, declared["x"])
    assert answer[0]["n_beyond"] == 20  # the check finds the 20 rows 60 above the answers
    assert int(rows.sum()) == 20 and rows.iloc[:20].all()
    assert not rows.iloc[1400:].any()  # the declared code is never a far row
    # positive control: without the declaration the same column's spread hides the 20 rows
    assert int(far_from_middle(column, DISTANCE).sum()) != 20


def test_a_few_declared_code_rows_below_the_suspect_floor_are_not_far_rows():
    column = _column().iloc[25:].reset_index(drop=True)
    column.iloc[:3] = 9999.0  # too few rows for a suspect code; only the declaration drops them
    declared = {"x": ["9999"]}
    answer = extreme_values(pd.DataFrame({"x": column}), ["x"], declared, DISTANCE, 0.9, 5, 10)
    assert answer == []  # the check counts nothing beyond
    assert not far_from_middle(column, DISTANCE, ["9999"]).any()
    assert far_from_middle(column, DISTANCE).iloc[:3].all()  # positive control


def test_a_shared_code_is_set_aside_and_a_missing_cell_is_not_far():
    column = _column().iloc[25:].reset_index(drop=True)
    column.iloc[:30] = 9999.0
    column.iloc[30:40] = np.nan
    rows = far_from_middle(column, DISTANCE)
    assert not rows.iloc[:40].any()
    assert len(rows) == len(column)


def test_too_few_filled_rows_have_no_far_value():
    assert not far_from_middle(pd.Series([1.0, 2.0, 1000.0]), DISTANCE).any()
