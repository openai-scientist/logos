"""The estimate of a registered method and its interval, from the harness the sandbox runs:
rows that repeat their units are not counted as independent, and a binary outcome adjusted for
columns is the standardized logistic regression the plan names."""

from __future__ import annotations

import contextlib
import json
import runpy

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
sm = pytest.importorskip("statsmodels.api")
stats = pytest.importorskip("scipy.stats")

from logos_design.check import sandbox_files  # noqa: E402

GROUPS = {
    "a": [{"column": "g", "op": "==", "value": "a"}],
    "b": [{"column": "g", "op": "==", "value": "b"}],
}


def _run(tmp, table, *, kind="continuous", question="compare_groups", units=(), adjust=(), **more):
    plan = {
        "mode": "full", "question_type": question, "returns": "platform_method", "kind": kind,
        "outcome": "y", "positive_class": "yes", "features": [], "time_by": [],
        "group_by": list(units), "scheme": "none", "configs": [], "metrics": [],
        "groups": GROUPS, "adjust_for": list(adjust), **more,
    }  # fmt: skip
    (tmp / "plan.json").write_text(json.dumps(plan))
    (tmp / "harness.py").write_bytes(sandbox_files()["harness.py"])
    table.to_parquet(tmp / "table.parquet")
    with contextlib.chdir(tmp):
        runpy.run_path("harness.py", run_name="__main__")
    facts = json.loads((tmp / "facts.json").read_text())["estimate"]
    return facts, np.load(tmp / "estimate.npy")


def _nested(seed=3, per=10):
    rng = np.random.default_rng(seed)
    unit = np.repeat(np.arange(24), per)
    x = rng.normal(size=len(unit))
    latent = rng.normal(size=24)[unit] + rng.normal(size=len(unit)) + 0.5 * x
    return pd.DataFrame({"u": unit, "g": np.where(unit < 8, "a", "b"), "x": x, "latent": latent})


def _brute(table, units, fit):
    whole = fit(table)
    moves = {u: fit(table[table[units] != u]) - whole for u in table[units].unique()}
    return whole, moves


def test_rows_of_one_unit_are_not_independent(tmp_path):
    t = _nested().assign(y=lambda d: d.latent)
    by_row, (_, low, high) = _run(_made(tmp_path, "row"), t)
    by_unit, (estimate, ulow, uhigh) = _run(_made(tmp_path, "unit"), t, units=["u"])
    assert "units" not in by_row and by_unit["units"] == 24
    assert (by_unit["units_a"], by_unit["units_b"]) == (8, 16)
    assert uhigh - ulow > 2 * (high - low)

    def gap(d):
        return d.y[d.g == "a"].mean() - d.y[d.g == "b"].mean()

    whole, moves = _brute(t, "u", gap)
    va = 7 / 8 * sum(m**2 for u, m in moves.items() if u < 8)
    vb = 15 / 16 * sum(m**2 for u, m in moves.items() if u >= 8)
    df = (va + vb) ** 2 / (va**2 / 7 + vb**2 / 15)
    assert estimate == pytest.approx(whole)
    assert by_unit["df"] == pytest.approx(df)
    assert uhigh - estimate == pytest.approx(stats.t.ppf(0.975, df) * np.sqrt(va + vb))


def _made(tmp_path, name):
    folder = tmp_path / name
    folder.mkdir()
    return folder


def _curve(x):
    """Restricted cubic spline on four knots, written apart from the harness: the truncated
    cubes, made straight past the last knot."""
    k = np.quantile(x, [0.05, 0.35, 0.65, 0.95])

    def d(j):
        return (np.maximum(x - k[j], 0) ** 3 - np.maximum(x - k[3], 0) ** 3) / (k[3] - k[j])

    return np.column_stack([x, d(0) - d(2), d(1) - d(2)])


def _standardized(d):
    design = np.column_stack([(d.g == "a").astype(float), np.ones(len(d)), _curve(d.x)])
    b = sm.GLM((d.y == "yes").astype(float), design, family=sm.families.Binomial()).fit().params
    b = np.asarray(b)
    on, off = design.copy(), design.copy()
    on[:, 0], off[:, 0] = 1, 0
    return float((1 / (1 + np.exp(-on @ b)) - 1 / (1 + np.exp(-off @ b))).mean())


def test_an_adjusted_binary_outcome_is_standardized_as_the_plan_names(tmp_path):
    t = _nested().assign(y=lambda d: np.where(d.latent > 0.3, "yes", "no"))
    facts, (estimate, low, high) = _run(_made(tmp_path, "r"), t, kind="binary", adjust=["x"])
    assert estimate == pytest.approx(_standardized(t), abs=1e-6)
    assert "g-computation" in facts["method"] and low < estimate < high
    facts, (estimate, low, high) = _run(
        _made(tmp_path, "u"), t, kind="binary", adjust=["x"], units=["u"]
    )
    whole, moves = _brute(t, "u", _standardized)
    va = 7 / 8 * sum(m**2 for u, m in moves.items() if u < 8)
    vb = 15 / 16 * sum(m**2 for u, m in moves.items() if u >= 8)
    assert estimate == pytest.approx(whole, abs=1e-6)
    # one Newton step from the whole fit stands in for a refit without the unit
    half = stats.t.ppf(0.975, facts["df"]) * np.sqrt(va + vb)
    assert high - estimate == pytest.approx(half, rel=0.02)


def test_a_unit_in_both_groups_is_its_own_comparison(tmp_path):
    t = _nested()
    t["g"] = np.where(np.arange(len(t)) % 2, "a", "b")
    facts, _ = _run(_made(tmp_path, "x"), t.assign(y=t.latent), units=["u"])
    assert facts["units_on_both_groups"] == 24 and facts["df"] == 23


def test_a_description_counts_its_units(tmp_path):
    t = _nested().assign(y=lambda d: d.latent)
    facts, (estimate, low, _) = _run(_made(tmp_path, "d"), t, question="describe", units=["u"])
    mean = t.groupby("u").y.mean()
    # every unit has as many rows: the jackknife is the standard error of the unit means
    assert facts["df"] == 23
    assert estimate - low == pytest.approx(stats.t.ppf(0.975, 23) * mean.sem())


def test_one_unit_on_a_side_gives_no_interval(tmp_path):
    t = _nested().assign(y=lambda d: d.latent, g=lambda d: np.where(d.u < 1, "a", "b"))
    facts, _ = _run(_made(tmp_path, "o"), t, units=["u"])
    assert facts["finite"] is False


def test_a_skewed_outcome_in_a_small_group_keeps_the_interval_s_coverage(tmp_path):
    """20 rows against 180 of a lognormal outcome (log spread 1.5), no true difference: Welch's
    interval alone says 'worse' falsely in about 14% of studies (the bench's calibration: 278 of
    2000), as the small group's spread is read too low with its mean. The wider of Welch's and
    Student's intervals holds the 95% it promises, decided by the plan before any row is read."""
    rng = np.random.default_rng(11)
    studies, held, worse = 200, 0, 0
    for i in range(studies):
        side = np.r_[np.ones(20, bool), np.zeros(180, bool)]
        t = pd.DataFrame({"g": np.where(side, "a", "b"), "y": np.exp(rng.normal(0, 1.5, 200))})
        facts, (_, low, high) = _run(_made(tmp_path, str(i)), t)
        held += low <= 0 <= high
        worse += high < 0
    assert held / studies >= 0.93 and worse / studies <= 0.025
    assert "the wider of" in facts["method"]


def test_a_normal_outcome_keeps_welch_s_interval_when_it_is_the_wider(tmp_path):
    rng = np.random.default_rng(5)
    t = pd.DataFrame({"g": ["a"] * 20 + ["b"] * 180,
                      "y": np.r_[rng.normal(0, 3, 20), rng.normal(0, 1, 180)]})  # fmt: skip
    facts, (estimate, low, high) = _run(tmp_path, t)
    a, b = t.y[t.g == "a"], t.y[t.g == "b"]
    welch = stats.ttest_ind(a, b, equal_var=False).confidence_interval()
    assert facts["method"].endswith("by Welch's method (unequal spreads), the wider of Welch's "
                                    "and Student's intervals")  # fmt: skip
    assert (low, high) == pytest.approx((welch.low, welch.high))


def test_an_adjusted_comparison_treats_missing_values_as_the_locked_plan_says(tmp_path):
    """Bench run 1222-181941-93d6: complete cases over 30 columns kept 16% of the patients."""
    t = _nested().assign(y=lambda d: d.latent)
    t.loc[t.index[::7], "x"] = np.nan
    facts, (estimate, *_) = _run(_made(tmp_path, "holes"), t, adjust=["x"])
    whole = t.dropna()
    again, (complete, *_) = _run(_made(tmp_path, "whole"), whole.reset_index(drop=True),
                                 adjust=["x"])  # fmt: skip
    assert facts["n_a"] + facts["n_b"] == len(whole) == again["n_a"] + again["n_b"]
    assert estimate == pytest.approx(complete)
    facts, _ = _run(_made(tmp_path, "filled"), t, adjust=["x"], fill_covariates=True)
    assert facts["n_a"] + facts["n_b"] == len(t)


def test_a_curved_relation_is_held_equal(tmp_path):
    """Price rises with weight along a curve: a straight line leaves a difference that is none."""
    rng = np.random.default_rng(5)
    x = rng.gamma(2, 1, 4000)
    g = np.where(rng.random(4000) < 1 / (1 + np.exp(-1.5 * (x - 2))), "a", "b")
    t = pd.DataFrame({"g": g, "x": x, "y": x**2 + rng.normal(size=4000)})
    _, (estimate, low, high) = _run(_made(tmp_path, "c"), t, adjust=["x"])
    line = np.column_stack([(g == "a").astype(float), np.ones(4000), x])
    straight = np.linalg.lstsq(line, t.y, rcond=None)[0][0]
    assert abs(estimate) < 0.25 * abs(straight)


@pytest.mark.parametrize("written", [
    "%d/%m/%Y %H:%M", "%m/%d/%Y %H:%M", "%d/%m/%y", "%d/%m/%Y %I:%M %p", "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M:%S+02:00", None,
])  # fmt: skip
def test_a_time_is_held_equal_as_a_time_not_as_a_level_for_each_row(tmp_path, written):
    """Live, 10,483 times written as text became as many columns and the run was killed."""
    rng = np.random.default_rng(11)
    at = pd.Series(pd.date_range("2017-01-01", periods=600, freq="1D" if written == "%d/%m/%y"
                                 else "4h"))  # fmt: skip
    day = (at - at.min()) / pd.Timedelta(days=1)
    g = np.where(rng.random(600) < 1 / (1 + np.exp(-(day - 50) / 15)), "a", "b")
    t = pd.DataFrame({"g": g, "y": 0.1 * day + rng.normal(size=600), "day": day,
                      "at": at.dt.strftime(written) if written else at})  # fmt: skip
    _, as_number = _run(_made(tmp_path, "number"), t, adjust=["day"])
    said, as_time = _run(_made(tmp_path, "time"), t, adjust=["at"], fill_covariates=True)
    assert as_time == pytest.approx(as_number) and "at as days" in said["method"]


def test_dates_that_read_two_ways_are_not_guessed(tmp_path):
    """No day above 12: day first and month first both fit, and one of them is a wrong time."""
    rng = np.random.default_rng(12)
    months = pd.Series(pd.date_range("2016-01-01", periods=12, freq="MS"))
    at = months.sample(400, replace=True, random_state=1).reset_index(drop=True)
    t = pd.DataFrame({"g": np.where(rng.random(400) < 0.5, "a", "b"), "y": rng.normal(size=400),
                      "at": at.dt.strftime("%d/%m/%Y")})  # fmt: skip
    said, _ = _run(tmp_path, t, adjust=["at"])
    assert said["finite"] and "as days" not in said["method"]


BY_DAY = """
import numpy as np
import statsmodels.api as sm


def estimate(rows, y, group, adjust_for):
    X = np.column_stack([group, np.ones(len(y))])
    days = rows["day"].to_numpy()
    fit = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": days})
    return fit.params[0], fit.bse[0], len(np.unique(days)) - 1
"""


def _written(code, columns=("day",)):
    return {"own_estimator": {"id": "by_day", "code": code, "columns": list(columns)}}


def _days(rng, by_day):
    """100 days of 30 rows whose neighbours are alike; the group drawn for each day or row."""
    day = np.repeat(np.arange(100), 30)
    path = np.zeros(len(day))
    for i in range(1, len(day)):
        path[i] = 0.95 * path[i - 1] + rng.normal()
    drawn = rng.integers(0, 2, 100)[day] if by_day else rng.integers(0, 2, len(day))
    return pd.DataFrame({"day": day, "g": np.where(drawn, "a", "b"), "y": path})


CRUDE = """
def estimate(rows, y, group, adjust_for):
    a, b = y[group == 1], y[group == 0]
    return a.mean() - b.mean(), (a.var() / len(a) + b.var() / len(b)) ** 0.5, len(y) - 2
"""
HELD = """
import numpy as np
import statsmodels.api as sm


def estimate(rows, y, group, adjust_for):
    X = np.column_stack([group, np.ones(len(y)), rows[list(adjust_for)]])
    fit = sm.OLS(y, X).fit(cov_type="HC3")
    return fit.params[0], fit.bse[0], len(y) - 3
"""


def test_the_rehearsal_tells_a_method_that_forgets_what_is_to_be_held_equal(tmp_path):
    from logos_design.check import calibration_notes

    rng = np.random.default_rng(1)
    x = rng.normal(size=1500)
    g = np.where(rng.random(1500) < 1 / (1 + np.exp(-1.5 * x)), "a", "b")
    table = pd.DataFrame({"g": g, "x": x, "y": rng.normal(size=1500)})
    beside = [{"id": "crude", "code": CRUDE, "columns": []}]
    own = {"own_estimator": {"id": "held", "code": HELD, "columns": []}}
    facts, _ = _run(tmp_path, table, mode="dry", adjust=["x"], beside=beside, **own)
    held = facts["calibration"]
    assert held["own"]["groups_differ"]["missed"] < 0.1
    assert held["own:crude"]["no_difference"]["missed"] < 0.1 < 0.9 < (
        held["own:crude"]["groups_differ"]["missed"]
    )  # fmt: skip
    (note,) = calibration_notes(held)
    assert "crude" in note.message and "held equal" in note.message


BY_CELL = """
import numpy as np
import pandas as pd


def estimate(rows, y, group, adjust_for):
    d = pd.DataFrame({"cell": rows["cell"].to_numpy(), "g": group, "y": y})
    d = d[d.groupby("cell")["g"].transform("nunique") == 2]
    side = d.groupby(["cell", "g"])["y"]
    n = side.transform("size")
    w = d.groupby("cell")["y"].transform("size") / len(d) / n * np.where(d.g == 1, 1, -1)
    return (w * d.y).sum(), np.sqrt(((w * (d.y - side.transform("mean"))) ** 2).sum()), None
"""


def test_a_written_method_is_rehearsed_on_as_many_rows_as_its_answer_is_read_on(tmp_path):
    """Live, cells with one row of a side counted as no noise: rare on the development rows,
    common on the fewer rows kept aside, where a "95%" interval held the truth 78% of the time."""
    from logos_design.check import calibration_notes

    rng = np.random.default_rng(2)
    n = 4000
    table = pd.DataFrame({"cell": rng.integers(0, 250, n), "g": rng.choice(["a", "b"], n),
                          "y": rng.normal(size=n)})  # fmt: skip
    own = {"own_estimator": {"id": "cells", "code": BY_CELL, "columns": ["cell"]}}
    all_rows, _ = _run(_made(tmp_path, "all"), table, mode="dry", **own)
    fewer, _ = _run(_made(tmp_path, "few"), table, mode="dry", sealed_rows=1000, **own)
    assert calibration_notes(all_rows["calibration"]) == []
    assert fewer["calibration"]["own"]["rows"] == 1000
    (note,) = calibration_notes(fewer["calibration"])
    assert note.code == "INTERVAL_TOO_SURE" and "on 1000 rows" in note.message


def test_a_way_beside_a_description_is_tried_before_the_lock(tmp_path):
    broken = "def estimate(rows, y, group, adjust_for):\n    raise ValueError(y[0])\n"
    table = pd.DataFrame({"y": np.random.default_rng(1).normal(size=200)})
    facts, _ = _run(tmp_path, table, question="describe", mode="dry",
                    beside=[{"id": "broken", "code": broken, "columns": []}])  # fmt: skip
    assert facts["finite"]
    assert facts["calibration"]["own:broken"] == {"error": "ValueError at line 2"}


def test_an_estimator_of_the_study_gives_the_number_and_the_rehearsal_tells_which_holds(tmp_path):
    """Two live designs stopped because rows in time were alike and the menu had no answer: a
    draw for each row needs none, a draw for whole days does, and the study can write it."""
    rng = np.random.default_rng(5)
    dry = {"mode": "dry", "ordered": True}
    by_row, _ = _run(_made(tmp_path, "row"), _days(rng, False), **dry)
    assert by_row["calibration"]["platform"]["rows_alike"]["missed"] < 0.1

    table = _days(rng, True)
    broken = "def estimate(rows, y, group, adjust_for):\n    raise ValueError(y[0])\n"
    beside = [{"id": "again", "code": BY_DAY, "columns": ["day"]},
              {"id": "broken", "code": broken, "columns": []}]  # fmt: skip
    facts, got = _run(_made(tmp_path, "day"), table, **dry, **_written(BY_DAY), beside=beside)
    held = facts["calibration"]
    # a way beside it is rehearsed alike, and one that stops says where without stopping the plan
    assert held["own:again"]["no_difference"] == held["own"]["no_difference"]
    assert held["own"]["no_difference"]["half_width"] > 0
    assert held["own:broken"] == {"error": "ValueError at line 2"}
    assert held["platform"]["rows_alike"]["missed"] > 0.3
    assert held["own"]["rows_alike"]["missed"] < 0.12
    assert held["own"]["planted_recovered"] == pytest.approx(1)
    fit = sm.OLS(table.y, sm.add_constant((table.g == "a").astype(float)))
    fit = fit.fit(cov_type="cluster", cov_kwds={"groups": table.day})
    half = stats.t.ppf(0.975, 99) * fit.bse["g"]
    assert got == pytest.approx([fit.params["g"], fit.params["g"] - half, fit.params["g"] + half])


def test_an_estimator_that_breaks_says_where_and_shows_no_cell(tmp_path):
    code = "def estimate(rows, y, group, adjust_for):\n    raise ValueError(f'row {y[0]}')\n"
    table = _nested().assign(y=lambda d: d.latent)
    facts, _ = _run(tmp_path, table, mode="dry", **_written(code, ["u"]))
    assert not facts["finite"] and facts["error"] == "ValueError at line 2"


def test_degrees_of_freedom_without_end_are_a_normal_interval_that_can_be_kept(tmp_path):
    """``np.inf`` passed the rehearsal, and the run's result was no JSON the database takes."""
    code = CRUDE.replace("len(y) - 2", "float('inf')")
    table = _nested().assign(y=lambda d: d.latent)
    kept, numbers = _run(_made(tmp_path, "inf"), table, **_written(code, []))
    code = code.replace("float('inf')", "None")
    _, plain = _run(_made(tmp_path, "none"), table, **_written(code, []))
    assert list(numbers) == list(plain)
    json.dumps(kept, allow_nan=False)
