"""The regression families against R (``regression_reference.R``).

Every value is compared with the tolerance of its family. linear_regression (``lm`` with
``sandwich`` HC3 and ``lmtest``) and logistic_regression (``glm``) use the same method as the
registry and match to 1e-6. ordinal_regression (``MASS::polr``) and multinomial_regression
(``nnet::multinom``) fit by different optimisers than statsmodels, so they match to 1e-4. The
variance inflation factor is written out by hand in the R script; every other number comes from
an R function."""

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest
from logos_contract.artifacts import IndexedExperiment

from logos_runner.registry import Analysis, NotComputedError, diagnose, estimate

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
