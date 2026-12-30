"""The groups a picture of a relation is drawn from: enough rows in each, no value of one row."""

import numpy as np
import pandas as pd

from management.workspace.data.shapes import FEWEST, level_shown, shape


def _sleep(n: int = 480):
    rng = np.random.default_rng(3)
    x = pd.Series(np.clip(rng.normal(6.9, 1.1, n), 3.7, 9.5).round(1))
    return x, 420 - 25 * x + pd.Series(rng.normal(0, 12, n))


def test_a_number_column_is_cut_in_bands_with_open_ends():
    x, y = _sleep()
    found = shape(x, y, numeric=True)
    groups = found["groups"]
    assert found["kind"] == "number" and 5 <= len(groups) <= 11
    assert sum(g["n"] for g in groups) == len(x) and min(g["n"] for g in groups) >= FEWEST
    assert groups[0]["from"] is None and groups[-1]["to"] is None
    assert [g["to"] for g in groups[:-1]] == [g["from"] for g in groups[1:]]
    assert groups[0]["middle"] > groups[-1]["middle"]
    assert all(g["low"] <= g["middle"] <= g["high"] for g in groups)


def test_a_value_far_from_the_rest_is_not_named():
    x, y = _sleep()
    x.iloc[0] = 9999.0
    assert "9999" not in str(shape(x, y, numeric=True))


def test_few_whole_values_are_their_own_groups():
    x = pd.Series([0, 1, 2, 3] * 30 + [4] * 3)
    groups = shape(x, x * 2.0, numeric=True)["groups"]
    assert [(g["from"], g["to"], g["n"]) for g in groups] == [
        (0, 0, 30), (1, 1, 30), (2, 2, 30), (3, 4, 33),
    ]  # fmt: skip


def test_a_small_level_is_left_out_and_a_class_outcome_gives_a_share():
    x = pd.Series(["North"] * 20 + ["South"] * 20 + ["Moon"] * 2)
    y = pd.Series((["yes"] + ["no"] * 3) * 5 + ["no"] * 22)
    found = shape(x, y, numeric=False, level="yes")
    assert {g["label"]: g["middle"] for g in found["groups"]} == {"North": 0.25, "South": 0.0}
    assert found["left_out"] == 2 and "Moon" not in str(found)
    assert level_shown(y, None) == "yes" and level_shown(y, "no") == "no"
    assert level_shown(pd.Series(["a", "b", "c"]), None) is None


def test_nothing_is_drawn_from_too_little():
    assert shape(pd.Series([1.0, 2.0] * 5), pd.Series(range(10)), numeric=True) is None
    assert shape(pd.Series([3.0] * 50), pd.Series(range(50)), numeric=True) is None
    assert shape(pd.Series([None] * 50, dtype=float), pd.Series(range(50)), numeric=True) is None
