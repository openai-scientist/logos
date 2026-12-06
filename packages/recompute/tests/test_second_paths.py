"""The second paths of anova, kruskal, chi_square and fisher_exact agree with an outside reference
(scipy routes unlike their own, a published R value) and with the pipeline's family on the same
rows, and a changed published number is a mismatch."""

import math

import numpy as np
import pandas as pd
import pytest
from logos_analysis.registry import Analysis, estimate
from logos_contract.artifacts import IndexedExperiment
from scipy import stats
from scipy.stats.contingency import odds_ratio

from logos_recompute.core import FAMILIES, MATCH, MISMATCH, compare

ALPHA = 0.05
REL = 1e-6


def groups(n: int, k: int, seed: int, digits: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    g = rng.integers(0, k, n)
    y = np.round(rng.normal(0, 2, n) + 0.7 * g, digits)
    return pd.DataFrame({"g": [f"L{i}" for i in g], "y": y})


def crosstab(n: int, rows: int, cols: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.integers(0, rows, n)
    y = np.where(rng.random(n) < 0.35, x % cols, rng.integers(0, cols, n))
    return pd.DataFrame({"g": [f"R{i}" for i in x], "y": [f"C{j}" for j in y]})


def pair(n: int, seed: int, p_other: float) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    other = rng.random(n) < 0.5
    hit = rng.random(n) < np.where(other, p_other, 0.3)
    return pd.DataFrame({"g": np.where(other, "b", "a"), "y": np.where(hit, "yes", "no")})


CASES = {
    "anova": [groups(60, 3, 1, 1), groups(300, 4, 2, 0), groups(150, 5, 3, 2)],
    "kruskal": [groups(60, 3, 4, 1), groups(300, 4, 5, 0), groups(150, 5, 6, 2)],
    "chi_square": [crosstab(60, 3, 3, 7), crosstab(400, 2, 4, 8), crosstab(150, 4, 3, 9)],
    "fisher_exact": [pair(60, 10, 0.55), pair(400, 11, 0.4), pair(150, 12, 0.2)],
}
PARAMS = [(family, i) for family, frames in CASES.items() for i in range(len(frames))]
IDS = [f"{family}-{i}" for family, i in PARAMS]


def program(family: str) -> dict:
    found = {"exposure": ["g"], "outcome": ["y"], "covariates": [], "alpha": ALPHA}
    if family == "fisher_exact":
        found |= {"reference_level": "a", "event_level": "yes"}
    return found


def first_path(family: str, frame: pd.DataFrame) -> dict:
    row = IndexedExperiment(
        experiment_id="E1",
        type="analysis",
        hypothesis_ids=["H1"],
        datasets=["D1"],
        baselines=[],
        metrics=[],
        controls=[],
        plan_section="## E1",
        role="primary",
        family=family,
        exposure=["g"],
        outcome=["y"],
        reference_level="a" if family == "fisher_exact" else None,
        event_level="yes" if family == "fisher_exact" else None,
    )
    return estimate(Analysis(row=row, frame=frame, levels={}, seed=1)).model_dump()


def reference(family: str, frame: pd.DataFrame) -> dict:
    """The values by routes the second path does not use."""
    if family in ("anova", "kruskal"):
        samples = [s.to_numpy() for _, s in frame.groupby("g")["y"]]
        n, k = len(frame), len(samples)
        if family == "anova":
            f, p = stats.f_oneway(*samples)
            return {
                "value": f * (k - 1) / (f * (k - 1) + n - k),
                "p_value": p,
                "residual_df": n - k,
            }
        h, p = stats.kruskal(*samples)
        return {"value": h / (n - 1), "p_value": p, "residual_df": n - k}
    if family == "chi_square":
        table = pd.crosstab(frame["g"], frame["y"])
        statistic, p, _, _ = stats.chi2_contingency(table, correction=False)
        n, k = table.to_numpy().sum(), min(table.shape) - 1
        return {
            "value": math.sqrt(statistic / (n * k)),
            "p_value": p,
            "min_cell": table.min().min(),
        }
    table = pd.crosstab(frame["g"], frame["y"]).to_numpy()  # rows a, b; columns no, yes
    fit = odds_ratio(table, kind="conditional")
    interval = fit.confidence_interval(0.95)
    return {
        "value": math.log(fit.statistic),
        "ci_low": math.log(interval.low),
        "ci_high": math.log(interval.high),
        "p_value": stats.fisher_exact(table).pvalue,
        "min_cell": table.min(),
    }


@pytest.mark.parametrize(("family", "i"), PARAMS, ids=IDS)
def test_the_second_path_agrees_with_an_outside_reference(family, i):
    frame = CASES[family][i]
    found = FAMILIES[family](frame, program(family))
    for field, want in reference(family, frame).items():
        assert found[field] == pytest.approx(want, rel=REL, abs=1e-10), field


@pytest.mark.parametrize(("family", "i"), PARAMS, ids=IDS)
def test_the_second_path_agrees_with_the_first(family, i):
    frame = CASES[family][i]
    rows = compare(family, first_path(family, frame), FAMILIES[family](frame, program(family)))
    assert [r["field"] for r in rows if r["status"] != MATCH] == []
    assert {r["field"] for r in rows} >= {"value", "p_value", "n_used", "min_cell"}


@pytest.mark.parametrize("family", list(CASES))
@pytest.mark.parametrize("field", ["value", "p_value", "n_used", "min_cell"])
def test_a_changed_published_field_is_a_mismatch(family, field):
    frame = CASES[family][0]
    published = first_path(family, frame)
    published[field] = published[field] * 1.01 + 1e-3
    rows = compare(family, published, FAMILIES[family](frame, program(family)))
    assert [r["field"] for r in rows if r["status"] == MISMATCH] == [field]


def test_the_interval_of_a_noncentral_family_sits_at_its_tails():
    # the limits put the observed statistic at the 2.5 and 97.5 percent points of its own law
    frame = CASES["chi_square"][0]
    found = FAMILIES["chi_square"](frame, program("chi_square"))
    table = pd.crosstab(frame["g"], frame["y"])
    statistic = stats.chi2_contingency(table, correction=False)[0]
    n, k, df = len(frame), min(table.shape) - 1, (table.shape[0] - 1) * (table.shape[1] - 1)
    for limit, tail in ((found["ci_low"], 0.975), (found["ci_high"], 0.025)):
        assert stats.ncx2.cdf(statistic, df, n * k * limit**2) == pytest.approx(tail, abs=1e-7)
    frame = CASES["anova"][0]
    found = FAMILIES["anova"](frame, program("anova"))
    n, k = len(frame), frame["g"].nunique()
    f = stats.f_oneway(*[s.to_numpy() for _, s in frame.groupby("g")["y"]])[0]
    for limit, tail in ((found["ci_low"], 0.975), (found["ci_high"], 0.025)):
        assert stats.ncf.cdf(f, k - 1, n - k, n * limit / (1 - limit)) == pytest.approx(
            tail, abs=1e-7
        )


def test_the_exact_odds_ratio_matches_the_published_r_values_of_the_tea_tasting_table():
    # fisher.test(matrix(c(3, 1, 1, 3), 2)) in R: estimate 6.408309, interval 0.2117329 to
    # 621.9337 (not compared, see below), p 0.4857
    frame = pd.DataFrame(
        {
            "g": ["a"] * 4 + ["b"] * 4,
            "y": ["no", "no", "no", "yes", "no", "yes", "yes", "yes"],
        }
    )
    found = FAMILIES["fisher_exact"](frame, program("fisher_exact") | {"alpha": 0.05})
    # R solves for the estimate and the limits with uniroot, which stops near 1e-5
    assert math.exp(found["value"]) == pytest.approx(6.408309, rel=1e-5)
    assert math.exp(found["ci_low"]) == pytest.approx(0.2117329, rel=1e-4)
    # R's upper limit (621.9337) stops 0.7 percent short of the root, which is 626.24; the limit
    # is held to scipy's in the table above
    assert found["p_value"] == pytest.approx(0.4857, abs=5e-5)
