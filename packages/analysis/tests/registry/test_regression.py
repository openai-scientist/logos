"""The regression families against R (``regression_reference.R``).

Every value is compared with the tolerance of its family. linear_regression (``lm`` with
``sandwich`` HC3 and ``lmtest``) and logistic_regression (``glm``) use the same method as the
registry and match to 1e-6. ordinal_regression (``MASS::polr``) and multinomial_regression
(``nnet::multinom``) fit by different optimisers than statsmodels, so they match to 1e-4. The
variance inflation factor is written out by hand in the R script; every other number comes from
an R function."""

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from logos_contract.artifacts import IndexedExperiment
from scipy.stats import t as t_dist

from logos_analysis.registry import Analysis, NotComputedError, diagnose, estimate
from logos_analysis.registry.regression import (
    _Design,
    _design,
    _fit_cumulative_logit,
    _vif,
    exposure_t,
)

FIXTURES = Path(__file__).parent.parent / "fixtures"
REFERENCE = json.loads((FIXTURES / "regression_reference.json").read_text())
DATA = pd.read_csv(FIXTURES / "regression_reference.csv", dtype=str, keep_default_na=False)
TOLERANCE = {
    "linear_regression": 1e-6,
    "logistic_regression": 1e-6,
    "ordinal_regression": 1e-4,
    "multinomial_regression": 1e-4,
}
SCENARIOS = [name for name, expected in REFERENCE["expected"].items() if "estimate" in expected]


def _analysis(name: str, **row) -> Analysis:
    spec = REFERENCE["specs"][name]
    block = DATA[DATA.scenario == name]
    variables = [spec["outcome"], spec["exposure"], *spec["covariates"]]
    frame = pd.DataFrame(
        {
            column: block[column].astype(float) if column in spec["numeric"] else block[column]
            for column in variables
        }
    ).reset_index(drop=True)
    fields = {
        "experiment_id": "A1", "type": "analysis", "hypothesis_ids": ["H1"], "datasets": ["D1"],
        "baselines": [], "metrics": [], "controls": [], "plan_section": "## A1",
        "family": spec["family"], "exposure": [spec["exposure"]], "outcome": [spec["outcome"]],
        "covariates": spec["covariates"],
        "reference_level": spec.get("reference_level"), "event_level": spec.get("event_level"),
        **row,
    }  # fmt: skip
    levels = {column: list(order) for column, order in spec.get("levels", {}).items()}
    return Analysis(row=IndexedExperiment(**fields), frame=frame, levels=levels, seed=1)


def _with_frame(analysis: Analysis, frame: pd.DataFrame, **row) -> Analysis:
    fields = {**analysis.row.model_dump(by_alias=False), **row}
    return Analysis(
        row=IndexedExperiment(**fields), frame=frame, levels=analysis.levels, seed=analysis.seed
    )


@pytest.mark.parametrize("name", SCENARIOS)
def test_estimate_matches_r(name):
    expected = REFERENCE["expected"][name]
    tolerance = TOLERANCE[REFERENCE["specs"][name]["family"]]
    result = estimate(_analysis(name))
    assert result.value == pytest.approx(expected["estimate"], abs=tolerance)
    for field in ("ci_low", "ci_high", "ci90_low", "ci90_high", "p_value"):
        assert getattr(result, field) == pytest.approx(expected[field], abs=tolerance), field
    assert result.n_used == expected["n_used"]
    assert result.residual_df == expected.get("residual_df")


@pytest.mark.parametrize(
    "name", [n for n in SCENARIOS if REFERENCE["specs"][n]["family"] == "linear_regression"]
)
def test_the_exposure_t_alone_is_the_hc3_t_of_r(name):
    expected = REFERENCE["expected"][name]
    r_t = np.sign(expected["estimate"]) * t_dist.isf(
        expected["p_value"] / 2, expected["residual_df"]
    )
    assert exposure_t(_analysis(name)) == pytest.approx(r_t, rel=1e-6)
    # control: the t with the model's own standard error is another number, so the statistic is
    # the robust one
    design = _design(_analysis(name))
    exog = np.column_stack([np.ones(len(design.x)), design.x.to_numpy()])
    y = _analysis(name).frame[REFERENCE["specs"][name]["outcome"]].to_numpy()
    model = sm.OLS(y, exog).fit()
    assert model.tvalues[1] != pytest.approx(r_t, rel=1e-3)


def _with_diagnostic(key: str) -> list[str]:
    return [n for n in SCENARIOS if key in REFERENCE["expected"][n]["diagnostics"]]


@pytest.mark.parametrize("name", _with_diagnostic("vif"))
def test_variance_inflation_matches_r(name):
    expected = REFERENCE["expected"][name]["diagnostics"]["vif"]
    (check,) = [c for c in diagnose(_analysis(name)) if c.check == "vif_above_10"]
    assert check.value == pytest.approx(expected, rel=1e-6)
    assert check.bad == (expected > 10)


@pytest.mark.parametrize("name", _with_diagnostic("heteroscedasticity"))
def test_heteroscedasticity_matches_r(name):
    expected = REFERENCE["expected"][name]["diagnostics"]["heteroscedasticity"]
    (check,) = [c for c in diagnose(_analysis(name)) if c.check == "heteroscedasticity"]
    assert check.value == pytest.approx(expected, abs=1e-6)
    assert check.bad == (expected < 0.05)


@pytest.mark.parametrize("name", _with_diagnostic("max_se"))
def test_logistic_standard_error_diagnostic_matches_r(name):
    expected = REFERENCE["expected"][name]["diagnostics"]["max_se"]
    (check,) = [c for c in diagnose(_analysis(name)) if c.check == "separation"]
    assert check.value == pytest.approx(expected, abs=1e-6)
    assert not check.bad


def test_a_perfectly_separated_outcome_is_not_computed_and_flagged():
    separated = _analysis("logistic_separation")
    with pytest.raises(NotComputedError) as failure:
        estimate(separated)
    assert failure.value.reason == "separation"
    (check,) = [c for c in diagnose(separated) if c.check == "separation"]
    assert check.bad


def test_an_uncentred_covariate_is_no_separation_and_keeps_the_r_estimate():
    # a covariate counted in years puts the intercept far from zero; only the slopes say whether
    # the outcome separates
    analysis = _analysis("logistic_numeric")
    frame = analysis.frame.assign(c1=analysis.frame["c1"] + 2000.0)
    expected = REFERENCE["expected"]["logistic_numeric"]["estimate"]
    assert estimate(_with_frame(analysis, frame)).value == pytest.approx(expected, abs=1e-6)


def test_a_positive_effect_gives_a_positive_estimate_in_every_family():
    for name in ("linear_binary", "logistic_binary", "ordinal_binary"):
        assert estimate(_analysis(name)).value > 0, name
    for name in ("linear_numeric", "logistic_numeric", "ordinal_numeric"):
        assert estimate(_analysis(name)).value > 0, name


def test_a_categorical_exposure_is_the_other_level_minus_the_reference():
    analysis = _analysis("logistic_binary")
    flipped = _with_frame(analysis, analysis.frame, reference_level="trt")
    assert estimate(flipped).value == pytest.approx(-estimate(analysis).value, abs=1e-8)


def test_ordinal_fit_agrees_with_statsmodels_on_many_dummy_columns():
    from statsmodels.miscmodels.ordinal_model import OrderedModel

    generator = np.random.default_rng(3)
    groups = generator.integers(0, 41, size=3000)
    x = pd.get_dummies(pd.Series(groups), prefix="g", drop_first=True, dtype=float)
    x.insert(0, "exposure", generator.normal(size=3000))
    effects = generator.normal(scale=0.3, size=41)[groups]
    codes = np.digitize(0.5 * x["exposure"] + effects + generator.logistic(size=3000), [-1, 0, 1.5])
    ours = _fit_cumulative_logit(x, codes.astype(np.intp))
    reference = OrderedModel(pd.Series(pd.Categorical(codes, ordered=True)), x, distr="logit").fit(
        method="bfgs", maxiter=1000, gtol=1e-6, disp=0
    )
    assert ours.mle_retvals["converged"]
    # Both stop at a mean gradient below 1e-6; the standard errors differ because
    # statsmodels takes a numerical Hessian of the log likelihood (about 3e-4 off here).
    assert np.allclose(ours.params.to_numpy(), reference.params.to_numpy(), atol=1e-5)
    assert np.allclose(ours.bse.to_numpy(), reference.bse.to_numpy(), rtol=1e-3)


def test_variance_inflation_agrees_with_one_regression_per_predictor():
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    generator = np.random.default_rng(5)
    x = pd.get_dummies(
        pd.Series(generator.integers(0, 12, size=2000)), drop_first=True, dtype=float
    )
    x["n"] = generator.normal(size=2000) + 0.8 * x[1]
    exog = np.column_stack([np.ones(len(x)), x.to_numpy()])
    expected = max(variance_inflation_factor(exog, j) for j in range(1, exog.shape[1]))
    (check,) = _vif(_Design(x, ["n"]))
    assert check.value == pytest.approx(expected, rel=1e-8)


@pytest.mark.parametrize(("factors", "replicates"), [(2, 3), (3, 5), (4, 3)])
def test_a_balanced_factorial_design_has_no_variance_inflation(factors, replicates):
    """Closed form: the factors of a balanced factorial are uncorrelated, so each factor is one.
    Rounding can put the inverse a hair below one; that is one, not a failure to compute."""
    grid = np.array(list(itertools.product([0, 1], repeat=factors)), dtype=float)
    x = pd.DataFrame(np.repeat(grid, replicates, axis=0), columns=[f"f{i}" for i in range(factors)])
    (check,) = _vif(_Design(x, ["f0"]))
    assert check.value == pytest.approx(1.0, abs=1e-9)
    assert check.bad is False


def test_the_fitted_design_says_how_each_variable_entered_and_matches_its_columns():
    from logos_contract.artifacts import AnalysisFamily

    from logos_analysis.registry.regression import fitted_design

    analysis = _analysis("linear_numeric")
    entries = fitted_design(analysis, AnalysisFamily.linear_regression)
    (numeric,) = [e for e in entries if e["variable"] == "c1"]
    (indicators,) = [e for e in entries if e["variable"] == "c2"]
    assert [e["role"] for e in entries][0] == "exposure"
    assert numeric == {
        "role": "covariate", "variable": "c1", "entry": "numeric", "levels": [], "reference": None,
    }  # fmt: skip
    assert indicators["entry"] == "indicators"
    assert (indicators["reference"], indicators["levels"]) == ("u", ["v", "w"])
    # the entries are the columns the model was fitted on
    columns = list(_design(analysis).x.columns)
    assert [f"cov:c2={level}" for level in indicators["levels"]] == [
        c for c in columns if c.startswith("cov:c2=")
    ]
    assert "cov:c1" in columns
    # a two-level exposure enters against the reference level of the row
    binary = fitted_design(_analysis("linear_binary"), AnalysisFamily.linear_regression)
    assert (binary[0]["entry"], binary[0]["reference"]) == ("indicators", "ctl")
    # positive control: the card's order of levels moves the reference
    moved = _with_frame(analysis, analysis.frame)
    moved = Analysis(
        row=moved.row, frame=moved.frame, levels={"c2": ["w", "v", "u"]}, seed=moved.seed
    )
    shifted = [
        e for e in fitted_design(moved, AnalysisFamily.linear_regression) if e["variable"] == "c2"
    ]
    assert shifted[0]["reference"] == "w"
    # a family that fits no design has none
    assert fitted_design(analysis, AnalysisFamily.mean_difference) is None


def test_the_indicator_columns_are_those_get_dummies_gives():
    from types import SimpleNamespace

    from logos_analysis.registry.regression import _dummies, _ordered_levels

    series = pd.Series(["b", "a", "z", "c", "a"], index=[7, 3, 9, 1, 4])
    card = SimpleNamespace(levels={"v": ["c", "a", "b"]})  # "z" is not on the card: it comes last
    built = _dummies(card, "v", series, "cov:v")
    levels = _ordered_levels(card, "v", series)
    coded = pd.Categorical(series, categories=levels)
    expected = pd.get_dummies(coded, prefix="cov:v", prefix_sep="=", dtype=float)
    expected.index = series.index
    pd.testing.assert_frame_equal(built, expected.iloc[:, 1:])
    assert list(built.columns) == ["cov:v=a", "cov:v=b", "cov:v=z"]
    # positive control: another card order gives other columns, so the comparison can fail
    other = _dummies(SimpleNamespace(levels={"v": ["a", "b", "c"]}), "v", series, "cov:v")
    assert list(other.columns) != list(built.columns)
