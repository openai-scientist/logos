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

from logos_design import check  # noqa: E402
from logos_design.check import sandbox_files  # noqa: E402

GROUPS = {
    "a": [{"column": "g", "op": "==", "value": "a"}],
    "b": [{"column": "g", "op": "==", "value": "b"}],
}


def _harness(
    tmp, table, *, kind="continuous", question="compare_groups", units=(), adjust=(), **more
):
    plan = {
        "mode": "full", "question_type": question, "returns": "platform_method", "kind": kind,
        "outcome": "y", "positive_class": "yes", "features": [], "time_by": [],
        "group_by": list(units), "scheme": "none", "configs": [], "metrics": [],
        "groups": GROUPS, "adjust_for": list(adjust), **more,
    }  # fmt: skip
    (tmp / "plan.json").write_text(json.dumps(plan))
    (tmp / "harness.py").write_bytes(sandbox_files()["harness.py"])
    table.to_parquet(tmp / "table.parquet")
    space = {"__name__": "__main__"}
    with contextlib.chdir(tmp):
        exec(compile((tmp / "harness.py").read_text("utf-8"), "harness.py", "exec"), space)
    return space


def _read(tmp):
    facts = json.loads((tmp / "facts.json").read_text())["estimate"]
    return facts, np.load(tmp / "estimate.npy")


def _run(tmp, table, **plan):
    _harness(tmp, table, **plan)
    return _read(tmp)


def _again(space, tmp, table):
    """The harness already loaded for a plan, on another table of the same columns."""
    space["TABLE"] = table
    with contextlib.chdir(tmp), contextlib.redirect_stdout(None):
        space["main"]()
    return _read(tmp)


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


def _warned(calibration):
    """What a rehearsal says against a way; what each way showed is told of every one."""
    notes = check.calibration_notes(calibration)
    return [n for n in notes if n.code != "WAYS_TRIED"]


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
    facts, (same, *ends) = _run(
        _made(tmp_path, "robust"), t, kind="binary", adjust=["x"], robust=True
    )
    assert same == pytest.approx(estimate) and "HC1" in facts["method"] and ends != [low, high]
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
    studies, held, worse, harness = 200, 0, 0, None
    for _ in range(studies):
        side = np.r_[np.ones(20, bool), np.zeros(180, bool)]
        t = pd.DataFrame({"g": np.where(side, "a", "b"), "y": np.exp(rng.normal(0, 1.5, 200))})
        harness = harness or _harness(tmp_path, t)
        facts, (_, low, high) = _again(harness, tmp_path, t)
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
    (note,) = _warned(held)
    assert "crude" in note.message and "held equal" in note.message


def test_the_rehearsal_meets_a_column_that_goes_up_and_down(tmp_path):
    """The groups and the outcome both follow a wave of x: the answer was wrong in 300 of 300
    studies, and the rehearsal read 5%."""
    from logos_design.check import worst

    rng = np.random.default_rng(1)
    x = rng.uniform(0, 10, 600)
    wave = np.sin(6 * x)
    g = np.where(rng.random(600) < 1 / (1 + np.exp(-2 * wave)), "a", "b")
    t = pd.DataFrame({"g": g, "x": x, "y": 2 * wave + rng.normal(size=600)})
    facts, _ = _run(_made(tmp_path, "wave"), t, mode="dry", adjust=["x"])
    assert worst(facts["calibration"]["platform"])["case"] == "finer_pattern"
    assert "more finely than a curve" in _warned(facts["calibration"])[-1].message
    t["g"] = np.where(rng.random(600) < 1 / (1 + np.exp(5 - x)), "a", "b")  # a curve holds this
    facts, _ = _run(_made(tmp_path, "slope"), t, mode="dry", adjust=["x"])
    assert "finer_pattern" not in facts["calibration"]["platform"]


def test_the_rehearsal_meets_a_spread_that_grows_with_the_amount(tmp_path):
    rng = np.random.default_rng([0, 0])
    hours = rng.lognormal(0, 1, 100)
    t = pd.DataFrame({"hours": hours, "y": hours * rng.normal(size=100)})
    facts, _ = _run(tmp_path, t, mode="dry", **HOUR)
    found = facts["calibration"]["platform"]
    assert found["own_spread"]["missed"] > found["no_difference"]["missed"]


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
    rng = np.random.default_rng(2)
    n = 4000
    table = pd.DataFrame({"cell": rng.integers(0, 250, n), "g": rng.choice(["a", "b"], n),
                          "y": rng.normal(size=n)})  # fmt: skip
    own = {"own_estimator": {"id": "cells", "code": BY_CELL, "columns": ["cell"]}}
    all_rows, _ = _run(_made(tmp_path, "all"), table, mode="dry", **own)
    fewer, _ = _run(_made(tmp_path, "few"), table, mode="dry", sealed_rows=1000, **own)
    assert _warned(all_rows["calibration"]) == []
    assert fewer["calibration"]["own"]["rows"] == 1000
    (note,) = _warned(fewer["calibration"])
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


def _classed(rows=600, seed=5):
    """A disease group, and a class that follows from it: once the group is known, the class
    says nothing more."""
    rng = np.random.default_rng(seed)
    t = pd.DataFrame({
        "x": rng.normal(size=rows), "g": np.where(rng.random(rows) < 0.4, "a", "b"),
        "disease": rng.choice(["p", "q", "r", "s"], rows),
    })  # fmt: skip
    t["class"] = t.disease.map({"p": "one", "q": "one", "r": "two", "s": "two"})
    t["latent"] = rng.normal(size=rows) + 0.5 * t.x + (t["class"] == "two")
    return t


@pytest.mark.parametrize("kind", ["binary", "continuous"])
@pytest.mark.parametrize("units", [(), ("u",)])
def test_a_column_that_follows_from_another_changes_nothing(tmp_path, kind, units):
    t = _classed().assign(u=lambda d: np.arange(len(d)) // 3)
    t["y"] = np.where(t.latent > 0.8, "yes", "no") if kind == "binary" else t.latent
    more = {"kind": kind, "units": units}
    _, once = _run(_made(tmp_path, "once"), t, adjust=["x", "disease"], **more)
    said, twice = _run(_made(tmp_path, "twice"), t, adjust=["x", "class", "disease"], **more)
    assert twice == pytest.approx(once, abs=1e-6)
    assert said["finite"] and "1 of these left out" in said["method"]


def test_a_model_the_rows_do_not_settle_gives_no_number(tmp_path):
    t = _classed()
    t["y"] = np.where(t.x > 0, "yes", "no")  # the adjusted column tells every outcome
    said, found = _run(_made(tmp_path, "sure"), t, kind="binary", adjust=["x"], few_rows=True)
    assert not said["finite"] and said["method"].startswith("Not computed")
    assert np.isnan(found).all()
    t["same"] = np.where(t.g == "a", "in", "out")  # the adjusted column is the group
    said, found = _run(_made(tmp_path, "group"), t.assign(y=t.latent), adjust=["same"])
    assert not said["finite"] and "tell the group of every row" in said["method"]


def test_a_level_only_one_row_has_leaves_an_answer(tmp_path):
    t = _classed().assign(y=lambda d: d.latent, site="many")
    t.loc[3, "site"] = "one"
    said, found = _run(_made(tmp_path, "one"), t, adjust=["x", "site"])
    _, without = _run(_made(tmp_path, "none"), t.drop(index=3), adjust=["x"])
    assert said["finite"] and found == pytest.approx(without, abs=1e-4)


def test_a_code_written_in_digits_stays_a_category(tmp_path):
    rng = np.random.default_rng(1)
    site = rng.integers(101, 161, 3000)
    pull = rng.normal(size=60)[site - 101]
    t = pd.DataFrame({"g": np.where(rng.random(3000) < 1 / (1 + np.exp(-2 * pull)), "a", "b"),
                      "y": 2 * pull + rng.normal(size=3000), "site": site.astype(str)})  # fmt: skip
    _, (_, low, high) = _run(_made(tmp_path, "s"), t, adjust=["site"])
    assert low < 0 < high


def test_few_rows_for_the_columns_answer_by_the_linear_model_the_plan_names(tmp_path):
    """Simulated, the logistic interval missed 16% to 23% of such studies with no difference."""
    rng = np.random.default_rng(4)
    t = pd.DataFrame({f"x{i}": rng.normal(size=300) for i in range(20)})
    t["g"] = np.where(rng.random(300) < 1 / (1 + np.exp(-t.x0)), "a", "b")
    t["y"] = np.where(rng.random(300) < 1 / (1 + np.exp(1 - t.x0)), "yes", "no")
    held = [f"x{i}" for i in range(20)]
    rule = {"few_rows": True, "mode": "dry"}
    few, _ = _run(_made(tmp_path, "few"), t, kind="binary", adjust=held, **rule)
    assert few["method"].startswith("Linear regression")
    assert "the rule the plan fixed" in few["method"]
    own = few["calibration"]["platform"]
    assert own["groups_differ"]["half_width"] > 0
    assert _warned(few["calibration"]) == []
    enough, _ = _run(_made(tmp_path, "one"), t, kind="binary", adjust=["x0"], few_rows=True)
    before, _ = _run(_made(tmp_path, "old"), t, kind="binary", adjust=held)
    # a plan locked before the rule runs as it was written
    assert all(x["method"].startswith("Logistic regression") for x in (enough, before))


def test_a_relation_with_an_amount_is_answered_and_rehearsed_by_its_own_estimator(tmp_path):
    slope = """
import statsmodels.api as sm


def estimate(rows, y, group, adjust_for):
    fit = sm.OLS(y, sm.add_constant(rows["hours"])).fit(cov_type="HC3")
    return fit.params["hours"], fit.bse["hours"], fit.df_resid
"""
    rng = np.random.default_rng(6)
    hours = rng.uniform(0, 30, 240)
    unit = np.arange(240) // 12  # an amount that belongs to the unit, whose rows are alike
    t = pd.DataFrame({"hours": hours, "y": 0.1 * hours + rng.normal(size=240), "u": unit})
    own = {"own_estimator": {"id": "slope", "code": slope, "columns": ["hours"]}, "groups": None}
    facts, (estimate, low, high) = _run(_made(tmp_path, "s"), t, mode="dry", **own)
    assert low < 0.1 < high and estimate == pytest.approx(0.1, abs=0.03)
    assert facts["calibration"]["own"]["no_difference"]["missed"] < 0.1
    t["hours"] = rng.uniform(0, 30, 20)[unit]
    facts, _ = _run(_made(tmp_path, "u"), t, mode="dry", units=["u"], icc=0.4, **own)
    assert facts["calibration"]["own"]["no_difference"]["missed"] > 0.2


HOUR = {"groups": None, "exposure": {"column": "hours", "step": 1}, "few_rows": True}


@pytest.mark.parametrize("kind", ["continuous", "binary"])
def test_the_platform_itself_answers_whether_an_amount_goes_with_the_outcome(tmp_path, kind):
    rng = np.random.default_rng(2)
    x = rng.normal(size=600)
    hours = np.clip(4 + 1.5 * x + rng.normal(size=600), 0, None)
    y = 0.3 * hours + x + rng.normal(size=600)
    if kind == "binary":
        y = np.where(rng.random(600) < 1 / (1 + np.exp(1.5 - y)), "yes", "no")
    t = pd.DataFrame({"hours": hours, "x": x, "y": y})
    t.loc[:9, "hours"] = np.nan  # a row with no amount tells nothing of it
    facts, (estimate, low, high) = _run(_made(tmp_path, "f"), t, kind=kind, adjust=["x"], **HOUR)
    known = t.dropna()
    design = np.column_stack([known.hours, np.ones(len(known)), _curve(known.x)])
    if kind == "binary":
        fit = sm.GLM((known.y == "yes").astype(float), design, family=sm.families.Binomial()).fit()
        ends = [design + np.eye(5)[0] * half for half in (0.5, -0.5)]
        expected = float(np.subtract(*(fit.predict(d) for d in ends)).mean())
    else:
        expected = sm.OLS(known.y.to_numpy(float), design).fit().params[0]
    assert facts["n"] == 590 and estimate == pytest.approx(expected, abs=1e-6)
    assert low < estimate < high and not facts["bend"]["clear"]
    # ten hours more is ten times one hour more in a straight line
    if kind == "continuous":
        ten = {**HOUR, "exposure": {"column": "hours", "step": 10}}
        _, (tenfold, *_) = _run(_made(tmp_path, "ten"), t, adjust=["x"], **ten)
        assert tenfold == pytest.approx(10 * estimate)
    facts, _ = _run(_made(tmp_path, "dry"), t, kind=kind, adjust=["x"], mode="dry", **HOUR)
    found = facts["calibration"]["platform"]
    assert found["no_difference"]["missed"] <= 0.1 and found["groups_differ"]["missed"] <= 0.1


def test_a_relation_that_bends_is_said_with_the_change_on_each_side(tmp_path):
    rng = np.random.default_rng(3)
    hours = rng.uniform(0, 10, 500)
    t = pd.DataFrame({"hours": hours, "y": np.minimum(hours, 5) + rng.normal(size=500)})
    facts, _ = _run(tmp_path, t, **HOUR)
    bend = facts["bend"]
    assert bend["clear"] and 4.5 < bend["at"] < 5.5
    assert bend["below"][1] < 1 < bend["below"][2] and bend["above"][1] < 0 < bend["above"][2]


def test_a_description_by_the_study_s_own_estimator_is_rehearsed(tmp_path):
    middle = """
import numpy as np


def estimate(rows, y, group, adjust_for):
    return np.median(y), {se} * y.std() / len(y) ** 0.5, None
"""
    t = pd.DataFrame({"y": np.random.default_rng(1).normal(size=300)})
    missed = []
    for se in (1.25, 0.6):  # the known spread of a median of normal rows, and half of it
        own = {"id": "m", "columns": [], "code": middle.replace("{se}", str(se))}
        facts, _ = _run(_made(tmp_path, str(se)), t, question="describe", mode="dry",
                        own_estimator=own)  # fmt: skip
        found = facts["calibration"]["own"]["drawn_again"]
        assert found["half_width"] > 0
        missed.append(found["missed"])
    assert missed[0] <= 0.1 < missed[1]


def test_blank_cells_are_drawn_from_many_rows_where_little_predicts_them(tmp_path):
    """Matched on two fits, a column that only the group predicts read all its blank cells from
    the five rows at the edge, and the rehearsal called a sound interval too sure."""
    rng = np.random.default_rng(3)
    side = rng.integers(0, 2, 2000).astype(float)
    x = pd.DataFrame({"x": side + rng.normal(size=2000)})
    x.loc[rng.random(2000) < 0.2, "x"] = np.nan
    table = pd.DataFrame({"g": np.where(side == 1, "a", "b"), "y": rng.normal(size=2000)})
    _run(tmp_path, table)
    table.to_parquet(tmp_path / "table.parquet")  # a run removes the table it read
    with contextlib.chdir(tmp_path):
        drawn_from = runpy.run_path("harness.py")["drawn_from"]
    means = []
    for _ in range(20):
        at = drawn_from(x, table["y"].to_numpy(), (side,), rng)["x"]
        read = x["x"].to_numpy()[at][x["x"].isna().to_numpy() & (side == 1)]
        means.append(read.mean())
    assert np.std(means) < 0.15  # one over the root of the 200 blank cells of a side is 0.07


def _described(units):
    return {"question": "describe", "units": units, "groups": None}


def test_a_described_share_follows_the_weights_and_the_strata(tmp_path):
    """Half of the sample is a tenth of the people, and holds most of the cases: 9% have it."""
    rng = np.random.default_rng(2)
    rare = np.arange(2000) >= 1000
    t = pd.DataFrame({
        "w": np.where(rare, 0.2, 1.8), "s": np.where(rare, "B", "A"),
        "y": np.where(rng.random(2000) < np.where(rare, 0.45, 0.05), "yes", "no"),
    })  # fmt: skip
    drawn = {"weight": "w", "strata": ["s"], "clusters": []}
    facts, (at, low, high) = _run(
        _made(tmp_path, "w"), t, kind="binary", survey=drawn, **_described([])
    )
    shares = [(t.y[rare == k] == "yes").mean() for k in (False, True)]
    assert at == pytest.approx(0.9 * shares[0] + 0.1 * shares[1]) and low < 0.09 < high
    se = np.sqrt(sum((h * h) * p * (1 - p) / 999 for h, p in zip((0.9, 0.1), shares, strict=True)))
    assert high - at == pytest.approx(stats.t.ppf(0.975, facts["df"]) * se, rel=2e-3)
    assert "weighted by w" in facts["method"] and "design-based" in facts["method"]


def _wards(seed=0):
    rng = np.random.default_rng(seed)
    ward = np.repeat(np.arange(10), 15)
    y = 0.7 * rng.normal(size=10)[ward] + rng.normal(size=150)
    return pd.DataFrame(
        {"g": np.where(ward % 2, "a", "b"), "ward": ward, "patient": np.arange(150), "y": y}
    )


def test_of_units_inside_each_other_the_one_that_holds_the_others_counts(tmp_path):
    alone, by_ward = _run(_made(tmp_path, "ward"), _wards(), units=["ward"])
    both, by_both = _run(_made(tmp_path, "both"), _wards(), units=["patient", "ward"])
    assert both["units"] == alone["units"] == 10 and by_both == pytest.approx(by_ward)


def test_units_that_cross_each_keep_their_part_of_the_range(tmp_path):
    rng = np.random.default_rng(4)
    pupil, task = (x.ravel() for x in np.meshgrid(np.arange(20), np.arange(12)))
    y = rng.normal(size=20)[pupil] + rng.normal(size=12)[task] + rng.normal(size=240)
    t = pd.DataFrame({"pupil": pupil, "task": task, "y": y})
    widths = {}
    for by in (["pupil"], ["task"], ["pupil", "task"]):
        facts, (_, low, high) = _run(_made(tmp_path, "-".join(by)), t, **_described(by))
        widths[len(by), by[0]] = high - low
    assert widths[2, "pupil"] > max(widths[1, "pupil"], widths[1, "task"])
    assert "neither lies inside the other" in facts["units_note"]


def test_a_row_with_a_blank_unit_is_its_own_unit_and_is_counted(tmp_path):
    t = _nested().assign(y=lambda d: d.latent, u=lambda d: "p" + d.u.astype(str))
    t.loc[[0, 100], "u"] = None
    facts, ends = _run(_made(tmp_path, "blank"), t, units=["u"])
    assert facts["units"] == 26 and np.isfinite(ends).all()
    assert facts["units_note"].startswith("2 rows have a blank in u")


def test_a_group_with_no_event_is_not_taken_as_known(tmp_path):
    """30 rows without an event against 970 with 3% of them, one column held equal: the two may
    well be alike, and the old interval said "lower" for certain."""
    rng = np.random.default_rng(1)
    g = np.where(np.arange(1000) < 30, "a", "b")
    y = np.where((g == "b") & (np.arange(1000) % 33 == 0), "yes", "no")
    t = pd.DataFrame({"g": g, "x": rng.normal(size=1000), "y": y})
    _, (at, low, high) = _run(_made(tmp_path, "held"), t, kind="binary", adjust=["x"])
    _, plain = _run(_made(tmp_path, "plain"), t, kind="binary")
    assert at < -0.02 and low < 0 < high
    assert high - low == pytest.approx(plain[2] - plain[1], rel=0.05)
    # where both outcomes are common the range keeps its width
    t["y"] = np.where(rng.random(1000) < 0.4, "yes", "no")
    t["g"] = np.where(rng.random(1000) < 0.5, "a", "b")
    _, (at, low, high) = _run(_made(tmp_path, "common"), t, kind="binary", adjust=["x"])
    side = (t.g == "a").astype(float)
    x = (t.x - t.x.mean()) / t.x.std()
    design = np.column_stack([side, np.ones(1000), x])
    fit = sm.OLS((t.y == "yes").to_numpy(dtype=float), design).fit(cov_type="HC3")
    assert high - low == pytest.approx(2 * 1.962 * fit.bse[0], rel=0.01)


def test_a_small_skewed_group_is_no_surer_with_a_column_held_equal(tmp_path):
    """The small group happens to miss the long tail: its own spread says it is sure."""
    rng = np.random.default_rng(0)
    y = np.exp(rng.normal(0, 1.5, 200))
    g = np.where(np.arange(200) < 20, "a", "b")
    y[:20] = np.sort(y[:20])[rng.integers(0, 8, 20)] + rng.normal(size=20) / 100
    t = pd.DataFrame({"g": g, "x": rng.normal(size=200), "y": y})
    facts, (_, low, high) = _run(_made(tmp_path, "held"), t, adjust=["x"])
    _, plain = _run(_made(tmp_path, "plain"), t)
    assert "the wider" in facts["method"]
    assert high - low == pytest.approx(plain[2] - plain[1], rel=0.05)


def test_a_description_is_rehearsed(tmp_path):
    y = np.exp(np.random.default_rng(3).normal(0, 2, 200))
    facts, _ = _run(
        _made(tmp_path, "d"), pd.DataFrame({"y": y}), mode="dry", sealed_rows=60, **_described([])
    )
    seen = facts["calibration"]["platform"]["drawn_again"]
    assert seen["draws"] == 200 and seen["missed"] > 0.05


def test_a_wave_is_no_straight_line(tmp_path):
    rng = np.random.default_rng(5)
    x = rng.uniform(-1, 1, 600)
    found = {}
    for name, line in {"wave": 3 * np.cos(2 * np.pi * x), "line": 2 * x}.items():
        t = pd.DataFrame({"x": x, "y": line + rng.normal(size=600)})
        facts, _ = _run(_made(tmp_path, name), t, groups=None, exposure={"column": "x", "step": 1})
        found[name] = facts["bend"]
    assert found["wave"]["curve_p"] < 0.001 and not found["wave"]["clear"]
    assert found["line"]["curve_p"] > 0.05


def test_groups_that_share_rows_say_who_counts_them(tmp_path):
    t = pd.DataFrame({"age": np.arange(20, 80), "y": np.random.default_rng(1).normal(size=60)})
    groups = {"a": [{"column": "age", "op": ">", "value": 30}],
              "b": [{"column": "age", "op": "<", "value": 60}]}  # fmt: skip
    facts, _ = _run(_made(tmp_path, "o"), t, groups=groups)
    assert (facts["n_a"], facts["n_b"], facts["in_both_groups"]) == (49, 11, 29)
