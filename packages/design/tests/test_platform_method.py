"""The estimate of a registered method and its interval, run in a process as the sandbox runs it:
rows that repeat their units are not counted as independent, and a binary outcome adjusted for
columns is the standardized logistic regression the plan names."""

from __future__ import annotations

import json
import subprocess
import sys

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


def _run(tmp, table, *, kind="continuous", question="compare_groups", units=(), adjust=()):
    plan = {
        "mode": "full", "question_type": question, "returns": "platform_method", "kind": kind,
        "outcome": "y", "positive_class": "yes", "features": [], "time_by": [],
        "group_by": list(units), "scheme": "none", "configs": [], "metrics": [],
        "groups": GROUPS, "adjust_for": list(adjust),
    }  # fmt: skip
    (tmp / "plan.json").write_text(json.dumps(plan))
    (tmp / "harness.py").write_bytes(sandbox_files()["harness.py"])
    table.to_parquet(tmp / "table.parquet")
    done = subprocess.run(
        [sys.executable, "harness.py"], cwd=tmp, capture_output=True, text=True, timeout=300
    )
    assert done.returncode == 0, done.stderr[-2000:]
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


def _standardized(d):
    design = np.column_stack([(d.g == "a").astype(float), np.ones(len(d)), d.x])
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
