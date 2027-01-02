"""Rows written in another unit, over the shapes that broke one reading of them or the other."""

import numpy as np
import pandas as pd
import pytest

from logos_data.numeric_anomalies import scaled_rows, suspect_codes
from logos_data.params import Params

N = 4000


def _found(frame, column, p=None):
    p = p or Params()
    return scaled_rows(frame, [column], {}, p.outlier_distance, p.min_cell, 9,
                       others=list(frame), p=p)  # fmt: skip


def _tables():
    g = np.random.default_rng(3)
    some, size = g.random(N) < 0.03, g.uniform(0.2, 3, N)
    weight = 70 * np.exp(g.normal(0, 0.15, N))
    cost = 4000 * size**1.7 * np.exp(g.normal(0, 0.25, N))
    near = weight * np.exp(g.normal(0, 0.01, N))
    stray = np.where(some, weight * 1000, weight)
    stray[:4] = 0.01
    far = {
        "small things in cents": ("cost", cost, 100, {"size": size}),
        "beside a near copy": ("weight", weight, 1000, {"near": near}),
        "the same rows in both columns": ("weight", weight, 1000,
                                          {"after": np.where(some, near * 1000, near)}),
        "with zeros and stray values": ("weight", np.where(np.arange(N) < 300, 0, weight), 0.001,
                                        {"x": g.normal(size=N)}),
        "strays at the other end": ("weight", np.where(some, weight, stray), 1000, {}),
    }  # fmt: skip
    return some, far


@pytest.mark.parametrize("shape", _tables()[1])
def test_the_rows_in_another_unit_are_the_ones_found(shape):
    some, far = _tables()
    column, values, factor, others = far[shape]
    slipped = np.where(some, values * factor, values)
    real = some & (values > 0)
    (found,) = _found(pd.DataFrame({column: slipped, **others}), column)
    assert found["side"] == ("above" if factor > 1 else "below")
    assert found["power"] == max(factor, 1 / factor) and abs(found["n_rows"] - real.sum()) <= 2
    past = slipped > found["bound"] if factor > 1 else (slipped > 0) & (slipped < found["bound"])
    assert (real & ~past).sum() == pytest.approx(found["n_missed"], abs=2)
    assert (past & ~real).sum() == pytest.approx(found["n_taken"], abs=2)


def test_real_values_far_apart_are_no_other_unit():
    g = np.random.default_rng(4)
    size = np.exp(g.normal(3, 1.2, N))
    tables = {
        "a long tail": {"pay": g.pareto(1, N) + 1, "x": g.normal(size=N)},
        "large things": {"pay": 50 * size * np.exp(g.normal(0, 0.3, N)), "size": size},
        "growth": {"pay": np.exp(np.arange(N) / 400), "day": np.arange(N)},
        "five odd rows": {"pay": np.r_[g.normal(50, 5, N - 5), g.normal(5000, 100, 5)]},
    }
    assert {k: _found(pd.DataFrame(v), "pay") for k, v in tables.items()} == dict.fromkeys(
        tables, []
    )
    # the far rows of a heavy tail lie apart, but not by a part of the factor they are at
    heavy = [np.exp(0.3 * np.random.default_rng(s).standard_t(2, 1500)) for s in range(40)]
    assert sum(bool(_found(pd.DataFrame({"pay": y}), "pay")) for y in heavy) <= 1
    # a unit changed on a day, in a column that drifts: the good rows of its last days are not it
    day = np.arange(N)
    drift = np.exp(day / 1500) * np.exp(g.normal(0, 0.05, N))
    found = _found(pd.DataFrame({"y": np.where(day > 3820, drift * 1000, drift), "day": day}), "y")
    assert all(x["side"] == "above" for x in found)


def test_a_code_is_found_by_how_it_stands_whatever_its_digits():
    days = pd.Series(np.random.default_rng(0).integers(150, 480, 1000)).astype(float)
    for code in (999, 777, 650, 60):  # nines, other digits, near the top, near the bottom
        coded = days.copy()
        coded.iloc[:25] = code
        (found,) = suspect_codes(pd.DataFrame({"days": coded}), ["days"], {}, 5)
        assert (found["value"], found["n_rows"]) == (code, 25)
    # ten steps of a tenth, which floating point makes 9.999999
    tenths = pd.DataFrame({"days": [*(np.arange(141, 241) / 10), *[25.0] * 5]})
    assert [f["value"] for f in suspect_codes(tenths, ["days"], {}, 5)] == [25]
    # a limit many rows reach goes on from its neighbours; a stray far value does not repeat
    stray = days.copy()
    stray.iloc[0] = 650
    for clean in (days.clip(200, 420), stray):
        assert not suspect_codes(pd.DataFrame({"days": clean}), ["days"], {}, 5)
