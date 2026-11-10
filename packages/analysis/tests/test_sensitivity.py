"""The sensitivity to unmeasured confounding against R (``unmeasured_confounding_reference.R``).

Every expected value comes from an R function: ``sensemakr`` (the robustness values and the
benchmark bounds), ``tipr::observed_covariate_e_value`` (the observed-covariate E-value) and ``lm``
with ``sandwich`` HC3 (the two intervals the E-value compares). All of them match to 1e-6."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from logos_contract.artifacts import AnalysisFamily, IndexedExperiment

from logos_analysis.confounding import observed_covariate_evalue
from logos_analysis.registry import Analysis, estimate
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
    return unmeasured_confounding(_analysis(name), AnalysisFamily.linear_regression)["linear"]


def test_the_reference_generator_is_the_one_that_wrote_the_fixture():
    digest = hashlib.sha256((FIXTURES / "unmeasured_confounding_reference.R").read_bytes())
    assert REFERENCE["provenance"]["generator_sha256"] == digest.hexdigest()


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
        for key in want:
            if key != "covariate":
                assert have[key] == pytest.approx(want[key], abs=TOLERANCE), (want, key)


def test_the_reference_covers_the_branches_of_the_robustness_value():
    insignificant = REFERENCE["expected"]["weak_exposure"]
    assert insignificant["rv_qa"] == 0 < insignificant["rv_q"]
    small = REFERENCE["expected"]["small_sample"]
    f_crit = abs(_t_quantile(small["dof"] - 1)) / math.sqrt(small["dof"] - 1)
    assert abs(small["t"]) / math.sqrt(small["dof"]) * f_crit > 1  # the constraint does not bind
    assert any(b["r2yz_dx"] == 1 for b in small["bounds"])  # sensemakr caps r2yz.dx at 1


def _t_quantile(dof: int) -> float:
    from scipy import stats

    return float(stats.t.ppf(0.025, dof))


def test_the_largest_benchmark_is_named():
    found = _linear("numeric_exposure")
    assert found["largest"] == "c1"
    assert _linear("planted")["largest"] == "c1"


def test_a_planted_strong_confounder_gives_a_bound_that_crosses_zero_and_a_weak_one_does_not():
    bounds = {b["covariate"]: b for b in _linear("planted")["bounds"]}
    assert bounds["c1"]["adjusted_estimate"] < 0 < _linear("planted")["estimate"]
    assert bounds["c1"]["reaches_zero"]
    assert not bounds["c2"]["reaches_zero"]
    assert not bounds["c2"]["ci_includes_zero"]
    assert bounds["c2"]["adjusted_estimate"] == pytest.approx(
        _linear("planted")["estimate"], rel=0.02
    )


def test_a_negative_estimate_is_reduced_towards_zero():
    reduced = benchmark_bound(-0.5, 0.1, 100, 0.05, 0.05)
    assert -0.5 < reduced.adjusted_estimate < 0


def test_a_benchmark_that_cannot_exist_is_refused():
    with pytest.raises(ValueError, match="too much"):
        benchmark_bound(0.5, 0.1, 100, 0.6, 0.1)


def test_a_covariate_that_cannot_be_matched_is_a_gap_beside_the_others():
    rng = np.random.default_rng(3)
    x = rng.normal(size=80)
    frame = pd.DataFrame(
        {
            "y": x + rng.normal(size=80),
            "x": x,
            "c": x + 0.1 * rng.normal(size=80),  # explains nearly all of the exposure
            "w": rng.normal(size=80),
        }
    )
    row = _analysis("planted").row.model_copy(update={"covariates": ["c", "w"]})
    found = unmeasured_confounding(
        Analysis(row=row, frame=frame, levels={}, seed=1), AnalysisFamily.linear_regression
    )["linear"]
    bounds = {b["covariate"]: b for b in found["bounds"]}
    assert "too much" in bounds["c"]["gap"]
    assert "gap" not in bounds["w"]
    assert found["largest"] == "w"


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


def test_an_estimate_with_an_interval_that_holds_the_null_has_no_observed_covariate_evalue():
    block = _block("weak_exposure")
    assert block["benchmark_evalue"]["status"] == "not_computed"
    assert "exclude the null" in block["benchmark_evalue"]["reason"]
    assert block["robustness"]["status"] == "computed"
    assert block["status"] == "computed"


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


def test_the_calculator_reference_holds_every_measure_and_both_directions():
    measures = {case["measure"] for case in REFERENCE["calc"]}
    assert measures == set(MEASURES)
    below = [c for c in REFERENCE["calc"] if c["measure"] == "rr" and c["upper"] < 1]
    assert below
    moved_out = [
        c for c in REFERENCE["calc"] if c["measure"] == "rr" and c["lower_without"] > c["lower"] > 1
    ]
    assert moved_out


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (("rr", 2.0, 1.5, 1.0, 2.0), "exceed"),
        (("rr", 1.2, 1.8, 0.0, 2.0), "positive"),
        (("or", 1.2, 1.8, 1.0, 2.0), "rare"),
    ],
)
def test_the_observed_covariate_calculator_refuses_a_broken_input(args, message):
    with pytest.raises(ValueError, match=message):
        observed_covariate_evalue(*args)


def test_a_logistic_program_gets_the_intervals_without_each_covariate_and_no_robustness_value():
    rng = np.random.default_rng(8)
    n = 600
    c1, c2 = rng.normal(size=n), rng.normal(size=n)
    x = 0.8 * c1 + rng.normal(size=n)
    y = np.where(rng.random(n) < 1 / (1 + np.exp(-(0.6 * x + 0.7 * c1 + 0.1 * c2 - 1))), "y", "n")
    base = _analysis("numeric_exposure", "logistic_regression", event_level="y")
    frame = pd.DataFrame({"y": y, "x": x, "c1": c1, "c2": c2})
    row = base.row.model_copy(update={"covariates": ["c1", "c2"], "event_level": "y"})
    analysis = Analysis(row=row, frame=frame, levels={}, seed=1)
    sealed = unmeasured_confounding(analysis, AnalysisFamily.logistic_regression)
    assert "logistic_regression" in sealed["linear"]["gap"]
    fits = {f["covariate"]: f for f in sealed["without"]["fits"]}
    for name, kept in (("c1", ["c2"]), ("c2", ["c1"])):
        direct = estimate(
            Analysis(
                row=row.model_copy(update={"covariates": kept}),
                frame=frame,
                levels={},
                seed=1,
            ),
            AnalysisFamily.logistic_regression,
        )
        assert fits[name]["value"] == pytest.approx(direct.value, abs=1e-12)
    full = estimate(analysis, AnalysisFamily.logistic_regression).model_dump(mode="json")
    block = confounding_block(
        sealed, full, claim_type="causal", outcome_sd=None, scale=1.0, rare=False
    )
    assert block["benchmark_evalue"]["status"] == "computed"
    assert block["benchmark_evalue"]["measure"] == "or"
    assert block["robustness"]["status"] == "not_computed"
    assert block["benchmark_evalue"]["largest"]["covariate"] == "c1"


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


def test_a_program_without_covariates_has_a_robustness_value_and_no_benchmark():
    spec = _analysis("binary_exposure")
    analysis = Analysis(
        row=spec.row.model_copy(update={"covariates": []}),
        frame=spec.frame[["y", "x"]],
        levels={},
        seed=1,
    )
    sealed = unmeasured_confounding(analysis, AnalysisFamily.linear_regression)
    assert sealed["linear"]["bounds"] == []
    assert "largest" not in sealed["linear"]
    assert "no measured covariate" in sealed["without"]["gap"]


def test_an_association_claim_gets_the_same_numbers_as_a_causal_claim():
    sealed = unmeasured_confounding(_analysis("planted"), AnalysisFamily.linear_regression)
    arguments = {"outcome_sd": 1.0, "scale": 1.0, "rare": None}
    estimate_ = {"metric": "linear_coefficient", "value": 0.8, "ci_low": 0.6, "ci_high": 1.0}
    causal = confounding_block(sealed, estimate_, claim_type="causal", **arguments)
    association = confounding_block(sealed, estimate_, claim_type="association", **arguments)
    assert association["status"] == "computed"
    assert association["robustness"]["status"] == "computed"
    assert association["benchmark_evalue"]["status"] == "computed"
    assert association == causal


def test_a_claim_that_is_not_read_or_has_no_estimate_carries_a_block_that_says_why():
    sealed = unmeasured_confounding(_analysis("planted"), AnalysisFamily.linear_regression)
    arguments = {"outcome_sd": 1.0, "scale": 1.0, "rare": None}
    for claim, estimate_, sealed_, reason in (
        ("prediction", {"metric": "linear_coefficient"}, sealed, "prediction claim"),
        ("association", None, sealed, "no estimate"),
        ("causal", None, sealed, "no estimate"),
        ("causal", {"metric": "linear_coefficient"}, None, "no sensitivity numbers"),
    ):
        block = confounding_block(sealed_, estimate_, claim_type=claim, **arguments)
        assert block["status"] == "not_computed"
        assert reason in block["robustness"]["reason"]


def test_the_robustness_value_of_a_zero_t_statistic_is_zero():
    assert robustness_value(0.0, 50) == 0.0
    assert robustness_value(0.0, 50, alpha=1.0) == 0.0
