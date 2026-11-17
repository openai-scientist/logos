"""The regression families against R (``regression_reference.R``).

Every value is compared with the tolerance of its family. linear_regression (``lm`` with
``sandwich`` HC3 and ``lmtest``) and logistic_regression (``glm``) use the same method as the
registry and match to 1e-6. ordinal_regression (``MASS::polr``) and multinomial_regression
(``nnet::multinom``) fit by different optimisers than statsmodels, so they match to 1e-4. The
variance inflation factor is written out by hand in the R script; every other number comes from
an R function."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from logos_contract.artifacts import IndexedExperiment
from scipy.stats import t as t_dist

from logos_analysis.registry import Analysis, NotComputedError, diagnose, estimate
from logos_analysis.registry.regression import (
    ConstantCovariateError,
    _Design,
    _design,
    _fit_cumulative_logit,
    _vif,
    constant_covariates,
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


def test_the_reference_generator_is_the_one_that_wrote_the_fixture():
    digest = hashlib.sha256((FIXTURES / "regression_reference.R").read_bytes()).hexdigest()
    assert REFERENCE["provenance"]["generator_sha256"] == digest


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


@pytest.mark.parametrize("name", sorted(set(SCENARIOS) - set(_with_diagnostic("vif"))))
def test_a_single_predictor_has_no_variance_inflation_check(name):
    assert all(c.check != "vif_above_10" for c in diagnose(_analysis(name)))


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


@pytest.mark.parametrize("name", SCENARIOS)
def test_a_converged_fit_reports_no_convergence_problem(name):
    checks = {c.check: c for c in diagnose(_analysis(name))}
    if "not_converged" in checks:
        assert not checks["not_converged"].bad


def test_a_perfectly_separated_outcome_is_not_computed_and_flagged():
    separated = _analysis("logistic_separation")
    with pytest.raises(NotComputedError) as failure:
        estimate(separated)
    assert failure.value.reason == "separation"
    (check,) = [c for c in diagnose(separated) if c.check == "separation"]
    assert check.bad


def test_a_positive_effect_gives_a_positive_estimate_in_every_family():
    for name in ("linear_binary", "logistic_binary", "ordinal_binary"):
        assert estimate(_analysis(name)).value > 0, name
    for name in ("linear_numeric", "logistic_numeric", "ordinal_numeric"):
        assert estimate(_analysis(name)).value > 0, name


def test_a_categorical_exposure_is_the_other_level_minus_the_reference():
    analysis = _analysis("logistic_binary")
    flipped = _with_frame(analysis, analysis.frame, reference_level="trt")
    assert estimate(flipped).value == pytest.approx(-estimate(analysis).value, abs=1e-8)


def test_a_categorical_exposure_without_a_reference_level_is_not_computed():
    analysis = _analysis("linear_binary", reference_level=None)
    with pytest.raises(NotComputedError) as failure:
        estimate(analysis)
    assert failure.value.reason == "levels"


def test_a_two_level_outcome_without_an_event_level_is_not_computed():
    with pytest.raises(NotComputedError) as failure:
        estimate(_analysis("logistic_binary", event_level=None))
    assert failure.value.reason == "levels"


def test_an_ordinal_outcome_missing_from_the_card_order_is_not_computed():
    analysis = _analysis("ordinal_binary")
    without_order = Analysis(row=analysis.row, frame=analysis.frame, levels={}, seed=1)
    with pytest.raises(NotComputedError) as failure:
        estimate(without_order)
    assert failure.value.reason == "levels"


def test_an_ordinal_fit_with_many_levels_on_many_rows_converges():
    rng = np.random.default_rng(1)
    n = 5000
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    latent = 0.5 * x + 0.3 * z + 1.5 * rng.logistic(size=n)
    cuts = np.quantile(latent, np.linspace(0.05, 0.95, 10))
    order = [f"L{i:02d}" for i in range(11)]
    frame = pd.DataFrame({"y": [order[i] for i in np.searchsorted(cuts, latent)], "x": x, "z": z})
    fields = {
        "experiment_id": "A1", "type": "analysis", "hypothesis_ids": ["H1"], "datasets": ["D1"],
        "baselines": [], "metrics": [], "controls": [], "plan_section": "## A1",
        "family": "ordinal_regression", "exposure": ["x"], "outcome": ["y"], "covariates": ["z"],
    }  # fmt: skip
    analysis = Analysis(row=IndexedExperiment(**fields), frame=frame, levels={"y": order}, seed=1)
    assert estimate(analysis).value == pytest.approx(0.5 / 1.5, abs=0.1)


def test_a_text_outcome_is_not_computed_for_linear_regression():
    analysis = _analysis("logistic_binary")
    with pytest.raises(NotComputedError) as failure:
        estimate(_with_frame(analysis, analysis.frame, family="linear_regression"))
    assert failure.value.reason == "levels"


def test_a_two_level_outcome_is_not_computed_for_multinomial_regression():
    analysis = _analysis("logistic_binary")
    with pytest.raises(NotComputedError) as failure:
        estimate(_with_frame(analysis, analysis.frame, family="multinomial_regression"))
    assert failure.value.reason == "levels"


def test_a_missing_column_is_not_computed():
    analysis = _analysis("linear_numeric")
    with pytest.raises(NotComputedError) as failure:
        estimate(_with_frame(analysis, analysis.frame.drop(columns=["c1"])))
    assert failure.value.reason == "missing_variable"


def test_an_empty_frame_is_not_computed():
    analysis = _analysis("linear_numeric")
    with pytest.raises(NotComputedError) as failure:
        estimate(_with_frame(analysis, analysis.frame.iloc[0:0]))
    assert failure.value.reason == "too_few_rows"


def test_more_predictors_than_rows_is_not_computed():
    analysis = _analysis("linear_numeric")
    with pytest.raises(NotComputedError) as failure:
        estimate(_with_frame(analysis, analysis.frame.iloc[:3]))
    assert failure.value.reason == "too_few_rows"


def _many_dummy_design(rows: int, columns: int, seed: int = 1):
    generator = np.random.default_rng(seed)
    x = pd.DataFrame(
        generator.normal(size=(rows, columns)), columns=[f"c{i}" for i in range(columns)]
    )
    latent = 0.4 * x["c0"] - 0.2 * x["c1"] + generator.logistic(size=rows)
    codes = np.digitize(latent, [-2, -1, -0.5, 0, 0.5, 1, 2]).astype(np.intp)
    return x, codes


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


def test_ordinal_fit_of_seven_thousand_rows_and_fifty_columns_is_fast():
    x, codes = _many_dummy_design(7000, 50)
    started = time.perf_counter()
    fit = _fit_cumulative_logit(x, codes)
    elapsed = time.perf_counter() - started
    assert fit.mle_retvals["converged"]
    # About 0.3 s here; a numerical gradient needs about 100 s, so 5 s does not flake.
    assert elapsed < 5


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


def test_perfectly_collinear_predictors_have_a_bad_variance_inflation():
    x = pd.DataFrame({"a": [0.0, 1, 2, 3, 4, 5], "b": [1.0, 0, 3, 2, 5, 4]})
    x["c"] = x["a"] + x["b"]
    (check,) = _vif(_Design(x, ["a"]))
    assert check.bad


@pytest.mark.parametrize(
    ("name", "value"), [("linear_numeric", 3.0), ("logistic_numeric", "one level")]
)
def test_a_constant_covariate_is_refused_and_named(name, value):
    base = _analysis(name)
    covariate = base.row.covariates[0]
    constant = base.frame.assign(**{covariate: value})
    analysis = _with_frame(base, constant)
    assert constant_covariates(analysis) == [covariate]
    with pytest.raises(ConstantCovariateError) as caught:
        estimate(analysis)
    assert caught.value.reason == "design_invalid"
    assert caught.value.columns == [covariate]
    # the error is a not-computed error, so every caller that handles one handles this
    assert isinstance(caught.value, NotComputedError)


def test_a_varying_covariate_is_not_reported_as_constant():
    analysis = _analysis("linear_numeric")
    assert constant_covariates(analysis) == []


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
