"""The average marginal effect of a logistic regression and the Freedman-Lane test of a linear one,
against ``marginal_freedman_reference.R`` (base R: glm, lm, a written-out delta method and fixed
permutation orders; the R packages marginaleffects and permuco are not installed) and, for the
marginal effect of a numeric exposure, against ``statsmodels`` ``get_margeff``."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from logos_contract.artifacts import IndexedExperiment
from statsmodels.discrete.discrete_model import Logit

from logos_analysis.freedman_lane import freedman_lane, p_value, t_statistics
from logos_analysis.marginal import average_marginal_effect
from logos_analysis.registry import Analysis, NotComputedError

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


def test_the_reference_generator_is_the_one_that_wrote_the_fixture():
    digest = hashlib.sha256((FIXTURES / "marginal_freedman_reference.R").read_bytes()).hexdigest()
    assert REFERENCE["provenance"]["generator_sha256"] == digest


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


def test_a_marginal_effect_needs_a_logistic_regression_without_a_survey_design():
    with pytest.raises(NotComputedError) as refused:
        average_marginal_effect(_analysis("ame_numeric", family="linear_regression"))
    assert refused.value.reason == "unsupported"


def test_the_statistics_of_a_small_case_are_the_hand_computed_ones():
    # x = 1..4, y = 1, 3, 2, 5: slope 1.1, residual sum of squares 2.7 on 2 df, so t = 1.1 /
    # sqrt(1.35 / 5). Reversing the residuals of the reduced model flips the sign of the slope.
    x = np.array([1.0, 2.0, 3.0, 4.0])
    y = np.array([1.0, 3.0, 2.0, 5.0])
    found = t_statistics(y, x, np.ones((4, 1)), np.array([[3, 2, 1, 0]]))
    assert found[0] == pytest.approx(1.1 / np.sqrt(0.27), abs=1e-12)
    assert found[1] == pytest.approx(-found[0], abs=1e-12)
    assert p_value(found) == 1.0


def test_the_freedman_lane_statistics_and_p_match_r():
    expected = REFERENCE["expected"]["freedman_lane"]
    analysis = _analysis("freedman_lane")
    frame = analysis.frame
    exog = pd.get_dummies(frame[["x", "c1", "c2"]], columns=["c2"], drop_first=True, dtype=float)
    z = np.column_stack([np.ones(len(frame)), exog.drop(columns="x").to_numpy()])
    found = t_statistics(
        frame["y"].to_numpy(), frame["x"].to_numpy(), z, np.array(expected["orders"])
    )
    assert found[0] == pytest.approx(expected["t"], abs=1e-8)
    assert found[1:] == pytest.approx(expected["t_permuted"], abs=1e-8)
    assert p_value(found) == pytest.approx(expected["p"], abs=1e-12)
    drawn = freedman_lane(analysis, k=199, seed=3)
    assert drawn.t == pytest.approx(expected["t"], abs=1e-8) and drawn.permutations == 199
    assert drawn.p_value == pytest.approx(expected["p"], abs=0.03)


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


def test_the_test_refuses_what_it_cannot_run():
    plain = _null_analysis(1)
    assert freedman_lane(plain, k=9, seed=1).permutations == 9
    for changed in (
        {"covariates": []},
        {"family": "logistic_regression"},
    ):
        broken = Analysis(
            row=plain.row.model_copy(update=changed), frame=plain.frame, levels={}, seed=1
        )
        with pytest.raises(NotComputedError) as refused:
            freedman_lane(broken, k=9, seed=1)
        assert refused.value.reason == "unsupported"
    units = Analysis(
        row=plain.row,
        frame=plain.frame,
        levels={},
        seed=1,
        units=np.arange(len(plain.frame)) // 2,
        unit_column="u",
    )
    with pytest.raises(NotComputedError):
        freedman_lane(units, k=9, seed=1)
