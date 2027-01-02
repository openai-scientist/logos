"""The gap between two groups read more than one way: numbers side by side, and no verdict."""

from types import SimpleNamespace as N

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from logos_execution import page
from logos_execution.doubts import limits, of_table, readings, uneven


def _groups(n=600):
    rng = np.random.default_rng(3)
    return rng.normal(10, 1, n), rng.normal(10, 1, n)


def _plan(**decisions):
    at = [[{"column": "g", "op": "==", "value": v}] for v in ("new", "old")]
    body = {
        "decisions": {"groups": {"a": at[0], "b": at[1]}} | decisions,
        "data": {"outcome": "y", "outcome_kind": "continuous"},
    }
    return N(model_dump=lambda mode: body)


def _table(a, b):
    return pd.DataFrame({"g": ["new"] * len(a) + ["old"] * len(b), "y": np.r_[a, b]})


def test_the_readings_are_the_known_ones():
    a, b = (x[:40] for x in _groups())
    means, trimmed, middle = readings(np.r_[a, np.nan], b, 0.05)
    assert means["estimate"] == pytest.approx(a.mean() - b.mean())
    low, high = stats.ttest_ind(a, b, equal_var=False).confidence_interval(0.95)
    assert (means["low"], means["high"]) == pytest.approx((low, high))
    assert trimmed["estimate"] == pytest.approx(stats.trim_mean(a, 0.1) - stats.trim_mean(b, 0.1))
    assert middle["estimate"] == pytest.approx(np.median(a[:, None] - b[None, :]))
    assert middle["low"] < middle["estimate"] < middle["high"]
    assert readings(a[:10], b, 0.05) == []
    (shares,) = readings((a > 10).astype(float), (b > 10).astype(float), 0.05, share=True)
    assert shares["estimate"] == pytest.approx((a > 10).mean() - (b > 10).mean())


def _many_zeros(rng, a, b):
    return tuple(np.where(rng.random(600) < p, x * 5, 0) for x, p in ((a, 0.4), (b, 0.2)))


def _some_respond(rng, a, b):
    return a + 8 * (rng.random(600) < 0.1), b


def _slip(rng, a, b):
    return np.r_[a[:20] * 10, a[20:]], b


@pytest.mark.parametrize("made", [_many_zeros, _some_respond, _slip])
def test_a_gap_that_part_of_the_rows_carries_is_shown_and_never_judged(made):
    """Two of three tables hold no error, and nothing in the numbers tells which: the report said
    of all three that the answer rests on values that may be wrong."""
    table = _table(*made(np.random.default_rng(1), *_groups()))
    found = of_table(_plan(), table, 0.05, {}, 5)
    means, _, middle = found["readings"]
    assert abs(middle["estimate"]) < abs(means["estimate"]) / 2
    assert limits(found) == []
    (said,), _ = page._readings(found, N(say=lambda x: f"{x:.2f}", times=1.0))
    assert f"{means['estimate']:.2f}" in said and f"{middle['estimate']:.2f}" in said
    assert "cannot say which" in said and "rests on" not in said


def test_the_answer_without_the_rows_of_each_doubt_is_given_or_why_not():
    a, b = _groups()
    a[:30] *= 10
    table = _table(a, b)
    rows = pd.Series(range(len(table)))
    marks = {"age": rows < 30, "height": rows < 3, "town": rows >= 610, "none": rows < 0}
    found = of_table(_plan(), table, 0.05, marks, 5)
    age, height, town = found["without"]
    assert (age["a"], age["b"]) == (30, 0)
    assert age["estimate"] == pytest.approx(a[30:].mean() - b.mean())
    assert "fewer than 5 rows" in height["why"] and "rows" not in height
    assert "fewer than 20 rows" in town["why"]
    _, detail = page._readings(found, N(say=lambda x: f"{x:.2f}", times=1.0))
    assert len(detail) == 4 and f"{age['estimate']:.2f}" in detail[1]


def test_groups_are_counted_only_against_a_draw_somebody_told():
    (told,) = limits(uneven(560, 400, 0.5))
    assert "560 of 960" in told["text"]
    assert not uneven(500, 460, 0.5) and not uneven(700, 300, 0.7)
    assert not uneven(900, 100, None)  # nobody said chance chose: no sizes are odd
