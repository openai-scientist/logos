import math

import pytest
from logos_contract.artifacts import AnalysisFamily

from logos_execution.report.evalue import EVALUE_FAMILIES, Contrast, confounding_evalue
from logos_execution.report.grade import (
    grade,
    identification,
    imprecision_reason,
    limiting_codes,
)
from tests.report import support as s


@pytest.mark.parametrize(
    ("verdict", "computation", "exploratory", "letter"),
    [
        ("not_computed", "not computed", False, "D"),
        ("supported", "differs", False, "D"),
        # S5: one computation is never stated above C, whatever else holds
        ("supported", "computed once", False, "C"),
        ("supported", "agreed", True, "B"),
        ("supported", "agreed", False, "A"),
    ],
)
def test_the_wire_letter_is_read_from_the_computation_and_the_limits_on_the_claim(
    verdict, computation, exploratory, letter
):
    got = grade(verdict, computation, [], observational=True, exploratory=exploratory)
    assert got["grade"] == letter
    assert bool(got["reasons"]) == (letter != "A")


@pytest.mark.parametrize(
    ("direction", "low", "high", "imprecise"),
    [
        (">0", -2.3187, -0.186, False),  # wholly on the opposite side of the predicted margin
        (">0", -0.5, 1.5, True),  # control: an interval that crosses +margin
        ("<0", -2.3187, -0.186, True),  # the margin of the predicted side is -1
        ("!=0", -2.3187, -0.186, True),  # either sign: both margins count
    ],
)
def test_the_interval_is_imprecise_only_where_it_crosses_the_predicted_margin(
    direction, low, high, imprecise
):
    got = imprecision_reason({"ci_low": low, "ci_high": high}, 1.0, direction)
    assert (got is not None) == imprecise


SD_X = Contrast("one standard deviation of x", 2.0)


def test_confounding_evalue_matches_a_hand_computed_value():
    # Coefficient 0.5 per unit of an exposure with SD 2: the contrast is 1.0 of the outcome, whose
    # SD is 4, so d = 0.25; RR = exp(0.91 * 0.25) = 1.25546;
    # E = RR + sqrt(RR * (RR - 1)) = 1.25546 + sqrt(1.25546 * 0.25546) = 1.25546 + 0.56630.
    # Interval [0.3, 0.7]: nearest limit 0.3 * 2 = 0.6; d = 0.15; RR = exp(0.1365) = 1.14625;
    # E = 1.14625 + sqrt(1.14625 * 0.14625) = 1.14625 + 0.40945.
    got = confounding_evalue(s.estimate(0.5, 0.3, 0.7, 0.01), 4.0, contrast=SD_X)
    assert got["d"] == pytest.approx(0.25)
    assert got["point"] == pytest.approx(1.82177, abs=1e-4)
    assert got["interval"] == pytest.approx(1.5557, abs=1e-4)
    assert got["contrast"] == "one standard deviation of x"


def test_the_evalue_of_a_numeric_exposure_does_not_depend_on_its_unit():
    # The same effect per year (SD 10 years) and per decade (SD 1 decade).
    year = confounding_evalue(
        s.estimate(0.5, 0.3, 0.7, 0.01), 10.0, contrast=Contrast("sd of years", 10.0)
    )
    decade = confounding_evalue(
        s.estimate(5.0, 3.0, 7.0, 0.01), 10.0, contrast=Contrast("sd of decades", 1.0)
    )
    assert year["point"] == pytest.approx(decade["point"])
    assert year["interval"] == pytest.approx(decade["interval"])
    assert year["d"] == pytest.approx(decade["d"]) == pytest.approx(0.5)


def test_the_evalue_matches_the_worked_example_of_the_paper():
    # Phenobarbital and intelligence: -4.77 points, interval (-7.96, -1.58), outcome SD 11.38.
    # d = -0.42, RR = exp(0.91 * 0.4192) = 1.46 (the paper prints 1.46), E = 1.46 + sqrt(1.46 *
    # 0.46) = 2.28. The limit nearest zero: d = 0.1388, RR = 1.1346, E = 1.5256.
    got = confounding_evalue(
        s.estimate(-4.77, -7.96, -1.58, 0.01), 11.38, contrast=Contrast("a binary exposure", 1.0)
    )
    assert got["d"] == pytest.approx(-0.42, abs=0.005)
    assert got["point"] == pytest.approx(2.28, abs=0.02)
    assert got["interval"] == pytest.approx(1.5256, abs=1e-3)


def test_an_interval_that_crosses_zero_gives_one_and_the_sign_does_not_matter():
    crossing = confounding_evalue(s.estimate(0.5, -0.1, 0.7, 0.2), 4.0, contrast=SD_X)
    assert crossing["interval"] == 1.0
    negative = confounding_evalue(s.estimate(-0.5, -0.7, -0.3, 0.01), 4.0, contrast=SD_X)
    assert negative["point"] == pytest.approx(1.82177, abs=1e-4)
    assert negative["d"] == pytest.approx(-0.25)


def test_a_log_odds_ratio_of_a_rare_outcome_is_read_as_a_risk_ratio():
    # OR = 2 and the event in 5% of rows: RR = OR = 2, E = 2 + sqrt(2 * 1) = 3.41421.
    # The limit nearest zero, OR = 1.5: E = 1.5 + sqrt(1.5 * 0.5) = 2.36603.
    got = confounding_evalue(
        s.estimate(math.log(2), math.log(1.5), math.log(3), 0.01, metric="log_odds_ratio"),
        None,
        contrast=Contrast("b compared with a", 1.0, event_rate=0.05),
    )
    assert got["point"] == pytest.approx(3.41421, abs=1e-4)
    assert got["interval"] == pytest.approx(2.36603, abs=1e-4)
    assert "rare outcome is assumed" in got["conversion"] and "d" not in got


def test_a_log_odds_ratio_of_a_common_outcome_uses_the_square_root():
    # Paper example: OR = 1.47, RR = sqrt(1.47) = 1.21 (rounded), E = 1.21 + sqrt(1.21 * 0.21) =
    # 1.71. Unrounded: RR = 1.21244, E = 1.71994. A protective OR = 1 / 2 gives the same as OR = 2:
    # RR = 1.41421, E = 1.41421 + sqrt(1.41421 * 0.41421) = 2.17958.
    common = Contrast("b compared with a", 1.0, event_rate=0.4)
    paper = confounding_evalue(
        s.estimate(math.log(1.47), math.log(1.05), math.log(2.0), 0.01, metric="log_odds_ratio"),
        None,
        contrast=common,
    )
    assert paper["point"] == pytest.approx(1.71, abs=0.01)
    assert "square root" in paper["conversion"]
    protective = confounding_evalue(
        s.estimate(-math.log(2), -math.log(3), -math.log(1.5), 0.01, metric="log_odds_ratio"),
        None,
        contrast=common,
    )
    assert protective["point"] == pytest.approx(2.17958, abs=1e-4)


@pytest.mark.parametrize("family", list(AnalysisFamily))
def test_every_family_has_an_evalue_or_a_gap_that_names_it(family):
    metric = "log_odds_ratio" if family == AnalysisFamily.logistic_regression else None
    est = s.estimate(0.5, 0.3, 0.7, 0.01, **({"metric": metric} if metric else {}))
    contrast = Contrast("one standard deviation of x", 2.0, event_rate=0.4)
    got = confounding_evalue(est, 2.0, claim_type="association", contrast=contrast, family=family)
    if family in EVALUE_FAMILIES:
        assert got["point"] > 1
    else:
        assert set(got) == {"gap"} and family.value in got["gap"]


@pytest.mark.parametrize(
    ("r2dz_x", "r2yz_dx", "lower", "upper", "status"),
    [
        # a cause of the outcome that barely touches the exposure leaves the interval off zero,
        # whatever its partial R2 with the outcome is against the robustness value 0.24
        (0.0005, 0.60, 5.07, 6.28, "robust"),
        # control: a bound whose adjusted interval includes zero is fragile
        (0.3, 0.6, -0.5, 4.0, "fragile"),
    ],
)
def test_identification_reads_the_benchmark_bound_the_calculator_computed(
    r2dz_x, r2yz_dx, lower, upper, status
):
    bound = {
        "covariate": "injury_severity",
        "r2dz_x": r2dz_x,
        "r2yz_dx": r2yz_dx,
        "adjusted_estimate": (lower + upper) / 2,
        "adjusted_lower": lower,
        "adjusted_upper": upper,
        "reaches_zero": False,
        "ci_includes_zero": lower <= 0 <= upper,
    }
    block = {
        "status": "computed",
        "robustness": {"status": "computed", "rv_qa": 0.24, "bounds": [bound]},
    }
    assert identification(block)["status"] == status


@pytest.mark.parametrize(
    ("value", "codes", "claim_type", "kept"),
    [
        ("inconclusive", ["no_margin", "rivals_open"], "causal", ["no_margin", "rivals_open"]),
        # an association claim is not lowered to an association by an open causal rival
        ("supported", ["rivals_open", "no_diagram"], "associational", []),
        # a result that did not support the claim has no confirmed effect for a code to lower
        ("unsupported", ["no_margin", "not_fresh"], "causal", []),
        # control: a code that holds a descriptive claim below confirmed still counts
        ("exploratory", ["weak_confirmation"], "descriptive", ["weak_confirmation"]),
    ],
)
def test_a_code_limits_the_grade_only_when_it_holds_the_stated_claim_lower(
    value, codes, claim_type, kept
):
    assert limiting_codes({"value": value, "codes": codes}, claim_type) == kept
