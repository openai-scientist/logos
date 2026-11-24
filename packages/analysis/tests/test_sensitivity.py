"""The sensitivity to unmeasured confounding against R (``unmeasured_confounding_reference.R``).

Every expected value comes from an R function: ``sensemakr`` (the robustness values and the
benchmark bounds), ``tipr::observed_covariate_e_value`` (the observed-covariate E-value) and ``lm``
with ``sandwich`` HC3 (the two intervals the E-value compares). All of them match to 1e-6."""

import json
from pathlib import Path

import pandas as pd
import pytest
import statsmodels.api as sm
from logos_contract.artifacts import AnalysisFamily, IndexedExperiment

from logos_analysis.confounding import observed_covariate_evalue
from logos_analysis.registry import Analysis, estimate
from logos_analysis.registry.regression import _design, _outcome
from logos_analysis.sensitivity import (
    _linear as _linear_of,
)
from logos_analysis.sensitivity import (
    benchmark_bound,
    confounding_block,
    robustness_value,
    unmeasured_confounding,
)

FIXTURES = Path(__file__).parent / "fixtures"
REFERENCE = json.loads((FIXTURES / "unmeasured_confounding_reference.json").read_text())
DATA = pd.read_csv(
    FIXTURES / "unmeasured_confounding_reference.csv", dtype=str, keep_default_na=False
)
SCENARIOS = list(REFERENCE["expected"])
TOLERANCE = 1e-6
MEASURES = {
    "rr": ("rr", None),
    "or_rare": ("or", True),
    "or_common": ("or", False),
    "hr_rare": ("hr", True),
    "hr_common": ("hr", False),
    "smd": ("smd", None),
}


def _analysis(name: str, family: str = "linear_regression", **row) -> Analysis:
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
        "family": family, "exposure": [spec["exposure"]], "outcome": [spec["outcome"]],
        "covariates": spec["covariates"], "reference_level": spec.get("reference_level"),
        **row,
    }  # fmt: skip
    levels = {column: list(order) for column, order in spec.get("levels", {}).items()}
    return Analysis(row=IndexedExperiment(**fields), frame=frame, levels=levels, seed=1)


def _linear(name: str) -> dict:
    """The classical-standard-error form, which is the one ``sensemakr`` computes."""
    return _linear_of(_analysis(name), robust=False)


def _robust(name: str) -> dict:
    return unmeasured_confounding(_analysis(name), AnalysisFamily.linear_regression)["linear"]


@pytest.mark.parametrize("name", SCENARIOS)
def test_the_robustness_value_reads_the_hc3_statistic_of_the_estimate(name):
    analysis = _analysis(name)
    got = _robust(name)
    estimate_ = estimate(analysis, AnalysisFamily.linear_regression)
    # the same t as the estimate of the program and as statsmodels HC3 on the same design
    design = _design(analysis)
    outcome = _outcome(analysis).astype(float).to_numpy()
    exog = sm.add_constant(design.x.to_numpy(dtype=float), prepend=True)
    fitted = sm.OLS(outcome, exog).fit(cov_type="HC3", use_t=True)
    assert got["estimate"] == pytest.approx(estimate_.value, abs=TOLERANCE)
    assert got["se"] == pytest.approx(estimate_.se, abs=TOLERANCE)
    assert got["se"] == pytest.approx(fitted.bse[1], abs=TOLERANCE)
    assert got["t"] == pytest.approx(fitted.tvalues[1], abs=TOLERANCE)
    assert got["dof"] == int(fitted.df_resid)


@pytest.mark.parametrize("name", SCENARIOS)
def test_the_robustness_values_match_sensemakr(name):
    expected, got = REFERENCE["expected"][name], _linear(name)
    for key in ("estimate", "se", "dof", "t", "partial_r2", "rv_q", "rv_qa"):
        assert got[key] == pytest.approx(expected[key], abs=TOLERANCE), key


@pytest.mark.parametrize("name", SCENARIOS)
def test_the_benchmark_bounds_match_sensemakr(name):
    expected, got = REFERENCE["expected"][name]["bounds"], _linear(name)["bounds"]
    assert [b["covariate"] for b in got] == [b["covariate"] for b in expected]
    for want, have in zip(expected, got, strict=True):
        if want["r2yz_dx"] >= 1:  # sensemakr warns and clamps it to 1; the bound is refused instead
            assert "gap" in have and "adjusted_estimate" not in have, have
            continue
        for key in want:
            if key != "covariate":
                assert have[key] == pytest.approx(want[key], abs=TOLERANCE), (want, key)


def test_a_planted_strong_confounder_gives_a_bound_that_crosses_zero_and_a_weak_one_does_not():
    bounds = {b["covariate"]: b for b in _linear("planted")["bounds"]}
    assert bounds["c1"]["adjusted_estimate"] < 0 < _linear("planted")["estimate"]
    assert bounds["c1"]["reaches_zero"]
    assert not bounds["c2"]["reaches_zero"]
    assert not bounds["c2"]["ci_includes_zero"]
    assert bounds["c2"]["adjusted_estimate"] == pytest.approx(
        _linear("planted")["estimate"], rel=0.02
    )


@pytest.mark.parametrize("name", SCENARIOS)
def test_the_intervals_without_each_covariate_match_r(name):
    sealed = unmeasured_confounding(_analysis(name), AnalysisFamily.linear_regression)
    fits = {f["covariate"]: f for f in sealed["without"]["fits"]}
    for want in REFERENCE["observed"][name]:
        assert fits[want["covariate"]]["ci_low"] == pytest.approx(want["without_low"], abs=1e-6)
        assert fits[want["covariate"]]["ci_high"] == pytest.approx(want["without_high"], abs=1e-6)
    full = estimate(_analysis(name), AnalysisFamily.linear_regression)
    first = REFERENCE["observed"][name][0]
    assert full.ci_low == pytest.approx(first["full_low"], abs=1e-6)
    assert full.ci_high == pytest.approx(first["full_high"], abs=1e-6)


def _block(name: str, **given) -> dict:
    analysis = _analysis(name)
    found = estimate(analysis, AnalysisFamily.linear_regression)
    first = REFERENCE["observed"][name][0]
    arguments = {
        "claim_type": "causal",
        "outcome_sd": first["outcome_sd"],
        "scale": first["contrast"],
        "rare": None,
        **given,
    }
    return confounding_block(
        unmeasured_confounding(analysis, AnalysisFamily.linear_regression),
        found.model_dump(mode="json"),
        **arguments,
    )


@pytest.mark.parametrize("name", [n for n in SCENARIOS if n != "weak_exposure"])
def test_the_observed_covariate_evalues_match_tipr(name):
    got = _block(name)["benchmark_evalue"]
    assert got["status"] == "computed"
    want = {o["covariate"]: o["evalue"] for o in REFERENCE["observed"][name]}
    assert {v["covariate"] for v in got["by_covariate"]} == set(want)
    for value in got["by_covariate"]:
        assert value["evalue"] == pytest.approx(want[value["covariate"]], abs=TOLERANCE)
    assert got["largest"]["evalue"] == pytest.approx(max(want.values()), abs=TOLERANCE)


@pytest.mark.parametrize("case", REFERENCE["calc"], ids=lambda case: case["name"])
def test_the_observed_covariate_calculator_matches_tipr(case):
    measure, rare = MEASURES[case["measure"]]
    arguments = (
        measure, case["lower"], case["upper"], case["lower_without"], case["upper_without"], rare
    )  # fmt: skip
    if case["evalue"] is None:
        with pytest.raises(ValueError, match="exclude the null"):
            observed_covariate_evalue(*arguments)
    else:
        assert observed_covariate_evalue(*arguments) == pytest.approx(case["evalue"], abs=TOLERANCE)


def test_a_family_with_no_closed_form_says_not_computed_with_the_reason():
    analysis = _analysis("binary_exposure", "mean_difference")
    sealed = unmeasured_confounding(analysis, AnalysisFamily.mean_difference)
    assert "mean_difference" in sealed["linear"]["gap"]
    assert "mean_difference" in sealed["without"]["gap"]
    block = confounding_block(
        sealed,
        {"metric": "mean_difference", "value": 1.0, "ci_low": 0.5, "ci_high": 1.5},
        claim_type="causal",
        outcome_sd=1.0,
        scale=1.0,
        rare=None,
    )
    assert block["status"] == "not_computed"
    assert block["robustness"]["status"] == block["benchmark_evalue"]["status"] == "not_computed"


def test_a_benchmark_that_implies_more_than_all_the_outcome_variance_is_refused_not_clamped():
    # closed form: r2dz_x = 0.1/0.9, r2zxj_xd = 0.01/0.81, r2yz_dx = 1.25 * 0.05/0.95
    bound = benchmark_bound(1.0, 0.1, 100, 0.1, 0.05)
    assert bound.r2dz_x == pytest.approx(1 / 9, abs=1e-12)
    assert bound.r2yz_dx == pytest.approx(1.25 * 0.05 / 0.95, abs=1e-12)
    assert bound.adjusted_se > 0
    with pytest.raises(ValueError, match="explain all the residual variance"):
        benchmark_bound(-2.9, 0.156, 2808, 0.4995, 0.3)


def test_the_robustness_value_of_a_zero_t_statistic_is_zero():
    assert robustness_value(0.0, 50) == 0.0
    assert robustness_value(0.0, 50, alpha=1.0) == 0.0
