"""The average marginal effect of a logistic regression and the Freedman-Lane test of a linear one.
The marginal effect is held to ``marginal_freedman_reference.R`` (base R: glm, lm and a written-out
delta method; the R packages marginaleffects and permuco are not installed) and, for a numeric
exposure, to ``statsmodels`` ``get_margeff``. The Freedman-Lane statistic is the HC3 t of the
exposure: it is held to ``statsmodels`` OLS with HC3 on the permutation orders that the R script
fixed, and to a hand computation."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from logos_contract.artifacts import IndexedExperiment
from statsmodels.discrete.discrete_model import Logit

from logos_analysis.freedman_lane import freedman_lane, p_value, t_statistics
from logos_analysis.marginal import average_marginal_effect
from logos_analysis.registry import Analysis

FIXTURES = Path(__file__).parent / "fixtures"
REFERENCE = json.loads((FIXTURES / "marginal_freedman_reference.json").read_text())
DATA = pd.read_csv(FIXTURES / "marginal_freedman_reference.csv", dtype=str, keep_default_na=False)
MARGINAL = [name for name in REFERENCE["expected"] if name.startswith("ame_")]


def _analysis(name: str, **changes) -> Analysis:
    spec = REFERENCE["specs"][name]
    block = DATA[DATA.scenario == name].reset_index(drop=True)
    variables = [spec["outcome"], spec["exposure"], *spec["covariates"]]
    frame = pd.DataFrame(
        {c: block[c].astype(float) if c in spec["numeric"] else block[c] for c in variables}
    )
    row = IndexedExperiment(
        experiment_id="A1",
        type="analysis",
        hypothesis_ids=["H1"],
        datasets=["D1"],
        baselines=[],
        metrics=[],
        controls=[],
        plan_section="## A1",
        family=spec["family"],
        exposure=[spec["exposure"]],
        outcome=[spec["outcome"]],
        covariates=spec["covariates"],
        event_level=spec.get("event_level"),
        reference_level=spec.get("reference_level"),
    )
    return Analysis(row=row.model_copy(update=changes), frame=frame, levels={}, seed=1)


@pytest.mark.parametrize("name", MARGINAL)
def test_the_marginal_effect_matches_r(name):
    expected = REFERENCE["expected"][name]
    found = average_marginal_effect(_analysis(name))
    assert found.kind == REFERENCE["specs"][name]["kind"]
    assert found.value == pytest.approx(expected["estimate"], abs=1e-6)
    assert found.se == pytest.approx(expected["se"], abs=1e-6)
    assert found.ci_low == pytest.approx(expected["ci_low"], abs=1e-6)
    assert found.ci_high == pytest.approx(expected["ci_high"], abs=1e-6)
    assert found.p_value == pytest.approx(expected["p"], abs=1e-6)
    assert found.n_used == expected["n"]


def test_the_marginal_effect_of_a_numeric_exposure_matches_statsmodels():
    analysis = _analysis("ame_numeric")
    frame = analysis.frame
    exog = pd.get_dummies(frame[["x", "c1", "c2"]], columns=["c2"], drop_first=True, dtype=float)
    fit = Logit((frame["y"] == "yes").astype(float), exog.assign(const=1.0)).fit(disp=0)
    margin = fit.get_margeff(at="overall", method="dydx")
    found = average_marginal_effect(analysis)
    assert found.value == pytest.approx(margin.margeff[0], abs=1e-6)
    assert found.se == pytest.approx(margin.margeff_se[0], abs=1e-6)


def test_the_statistics_of_a_small_case_are_the_hand_computed_ones():
    # x = 1..4, y = 1, 3, 2, 5: slope 1.1, residuals -0.1, 0.8, -1.3, 0.6, leverages 0.7, 0.3, 0.3,
    # 0.7, so the HC3 variance is (25 * 0.01 + 25 * 0.36 + 0.25 / 0.49 * (0.64 + 1.69)) / 25.
    # Reversing the residuals of the reduced model flips the sign of the slope and keeps the
    # variance.
    x = np.array([1.0, 2.0, 3.0, 4.0])
    y = np.array([1.0, 3.0, 2.0, 5.0])
    found = t_statistics(y, x, np.ones((4, 1)), np.array([[3, 2, 1, 0]]))
    assert found[0] == pytest.approx(1.1 / np.sqrt((9.25 + 0.25 / 0.49 * 2.33) / 25), abs=1e-12)
    assert found[1] == pytest.approx(-found[0], abs=1e-12)
    assert p_value(found) == 1.0


def _statsmodels_hc3_t(outcome, exog, orders):
    """The HC3 t of the exposure (column 1 of ``exog``, the constant first) of statsmodels, for the
    observed outcome and for each Freedman-Lane outcome of ``orders``."""
    reduced = sm.OLS(outcome, np.delete(exog, 1, axis=1)).fit()
    outcomes = [outcome] + [reduced.fittedvalues + reduced.resid[order] for order in orders]
    return np.array([sm.OLS(y, exog).fit(cov_type="HC3").tvalues[1] for y in outcomes], dtype=float)


def test_the_freedman_lane_statistics_and_p_match_statsmodels_hc3():
    expected = REFERENCE["expected"]["freedman_lane"]
    analysis = _analysis("freedman_lane")
    frame = analysis.frame
    exog = pd.get_dummies(frame[["x", "c1", "c2"]], columns=["c2"], drop_first=True, dtype=float)
    exog = np.column_stack([np.ones(len(frame)), exog.to_numpy()])
    z = np.delete(exog, 1, axis=1)
    orders = np.array(expected["orders"])
    reference = _statsmodels_hc3_t(frame["y"].to_numpy(), exog, orders)
    found = t_statistics(frame["y"].to_numpy(), frame["x"].to_numpy(), z, orders)
    assert found == pytest.approx(reference, abs=1e-8)
    assert p_value(found) == pytest.approx(p_value(reference), abs=1e-12)
    drawn = freedman_lane(analysis, k=199, seed=3)
    assert drawn.t == pytest.approx(reference[0], abs=1e-8) and drawn.permutations == 199
    assert drawn.p_value == pytest.approx(p_value(reference), abs=0.05)


def test_the_permuted_t_reads_the_hc3_error_not_the_classical_one():
    # Errors whose variance grows with the exposure: the HC3 and the classical t differ a lot.
    rng = np.random.default_rng(11)
    x = rng.normal(size=60)
    y = 0.2 * x + rng.normal(size=60) * np.exp(1.2 * x)
    z = np.ones((60, 1))
    orders = np.array([rng.permutation(60) for _ in range(5)])
    found = t_statistics(y, x, z, orders)
    assert found == pytest.approx(_statsmodels_hc3_t(y, np.column_stack([z, x]), orders), abs=1e-8)
    classical = sm.OLS(y, np.column_stack([z, x])).fit().tvalues[1]
    assert abs(found[0] - classical) > 0.2


def _null_analysis(seed: int, n: int = 40) -> Analysis:
    rng = np.random.default_rng(seed)
    c1 = rng.normal(size=n)
    frame = pd.DataFrame(
        {"y": 1 + c1 + rng.exponential(size=n), "x": 0.6 * c1 + rng.normal(size=n), "c1": c1}
    )
    row = IndexedExperiment(
        experiment_id="A1",
        type="analysis",
        hypothesis_ids=["H1"],
        datasets=["D1"],
        baselines=[],
        metrics=[],
        controls=[],
        plan_section="## A1",
        family="linear_regression",
        exposure=["x"],
        outcome=["y"],
        covariates=["c1"],
    )
    return Analysis(row=row, frame=frame, levels={}, seed=seed)


def test_the_p_value_is_uniform_on_null_tables():
    # The exposure is correlated with the covariate and the errors are skewed, and the outcome
    # does not depend on the exposure.
    found = np.array([freedman_lane(_null_analysis(s), k=99, seed=s).p_value for s in range(400)])
    assert 0.02 <= np.mean(found <= 0.05) <= 0.085
    assert 0.42 <= np.mean(found <= 0.5) <= 0.58


@pytest.mark.parametrize("name", ["ame_factor", "ame_zero_one"])
def test_a_plan_asking_the_standardized_risk_difference_gets_the_marginal_effect(name):
    """A design plan that adjusts a comparison of two groups estimates the standardized risk
    difference: its program asks the logistic regression for the average marginal effect (the
    R reference above), and a program that does not ask still gets the log odds ratio."""
    from logos_analysis.registry import estimate

    expected = REFERENCE["expected"][name]
    found = estimate(_analysis(name, metric="standardized_risk_difference"))
    assert found.metric == "standardized_risk_difference"
    assert found.value == pytest.approx(expected["estimate"], abs=1e-6)
    assert found.ci_low == pytest.approx(expected["ci_low"], abs=1e-6)
    assert found.ci_high == pytest.approx(expected["ci_high"], abs=1e-6)
    assert found.n_used == expected["n"]
    assert estimate(_analysis(name)).metric == "log_odds_ratio"
