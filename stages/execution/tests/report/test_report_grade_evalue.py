import math

import pytest
from logos_contract.artifacts import AnalysisFamily

from logos_execution.report.evalue import EVALUE_FAMILIES, Contrast, confounding_evalue
from logos_execution.report.grade import OBSERVATIONAL_NOTE, grade
from tests.report import support as s


def test_a_clean_experimental_confirmatory_result_is_a():
    assert grade("supported", [], observational=False, exploratory=False) == {
        "grade": "A",
        "points": 4,
        "reasons": [],
    }


def test_each_lost_point_has_a_reason():
    got = grade(
        "supported",
        ["not_robust", "bad_diagnostic", "negative_control_associated", "permutation_disagrees"],
        observational=True,
        exploratory=True,
    )
    assert got["grade"] == "D" and got["points"] == 0
    assert len(got["reasons"]) == 5
    for word in ("exploratory", "not robust", "diagnostic", "negative control"):
        assert any(word in reason for reason in got["reasons"]), word
    assert any("permutation" in reason for reason in got["reasons"])
    # observational data is said once, as a note, and is never a lost point
    assert not any("observational" in reason for reason in got["reasons"])
    assert got["notes"] == [OBSERVATIONAL_NOTE]


@pytest.mark.parametrize(
    ("flags", "letter"),
    [
        ([], "A"),
        (["not_robust"], "B"),
        (["not_robust", "bad_diagnostic"], "C"),
        (["not_robust", "bad_diagnostic", "negative_control_associated"], "D"),
    ],
)
def test_points_map_to_letters(flags, letter):
    assert grade("supported", flags, True, False)["grade"] == letter


def test_observational_data_costs_no_point_and_is_a_note_only_when_it_holds():
    observed = grade("supported", ["not_robust"], observational=True, exploratory=False)
    assigned = grade("supported", ["not_robust"], observational=False, exploratory=False)
    assert observed["points"] == assigned["points"] == 3
    assert observed["notes"] == [OBSERVATIONAL_NOTE] and "notes" not in assigned


def test_a_program_outside_the_main_ones_still_loses_the_exploratory_point():
    fork = grade("supported", [], observational=False, exploratory=True)
    assert fork["points"] == 3 and fork["reasons"] == ["exploratory: not a confirmatory test"]


def test_fallback_used_costs_nothing():
    got = grade("supported", ["fallback_used"], observational=False, exploratory=False)
    assert got["grade"] == "A" and got["reasons"] == []


def test_not_computed_is_d():
    got = grade("not_computed", [], observational=False, exploratory=False)
    assert got["grade"] == "D" and got["reasons"]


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


def test_a_mean_difference_has_an_evalue_by_the_route_of_a_coefficient():
    got = confounding_evalue(
        s.estimate(1.0, 0.6, 1.4, 0.01, metric="mean_difference"),
        4.0,
        contrast=Contrast("b compared with a", 1.0),
    )
    assert got["d"] == pytest.approx(0.25)
    assert got["point"] == pytest.approx(1.82177, abs=1e-4)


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


def test_a_log_odds_ratio_of_a_numeric_exposure_is_taken_for_one_standard_deviation():
    # b = 0.2 per unit, SD 3: the contrast is 0.6 on the log odds scale; rare: RR = exp(0.6).
    got = confounding_evalue(
        s.estimate(0.2, 0.1, 0.3, 0.01, metric="log_odds_ratio"),
        None,
        contrast=Contrast("one standard deviation of x", 3.0, event_rate=0.05),
    )
    risk_ratio = math.exp(0.6)
    assert got["point"] == pytest.approx(risk_ratio + math.sqrt(risk_ratio * (risk_ratio - 1)))


def test_an_association_claim_has_the_same_evalue_as_a_causal_one():
    est = s.estimate(0.5, 0.3, 0.7, 0.01)
    association = confounding_evalue(est, 2.0, claim_type="association", contrast=SD_X)
    assert association == confounding_evalue(est, 2.0, claim_type="causal", contrast=SD_X)
    assert association["point"] > 1


def test_no_evalue_for_a_result_with_no_estimate_and_a_gap_for_a_prediction():
    assert confounding_evalue(None, 2.0, contrast=SD_X) is None
    est = s.estimate(0.5, 0.3, 0.7, 0.01)
    gap = confounding_evalue(est, 2.0, claim_type="prediction", contrast=SD_X)
    assert set(gap) == {"gap"} and "prediction" in gap["gap"]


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
    ("estimate", "sd", "contrast", "word"),
    [
        (s.estimate(0.5, 0.3, 0.7, 0.01, metric="cramers_v"), 2.0, SD_X, "cramers_v"),
        (s.estimate(0.5, 0.3, 0.7, 0.01), 2.0, None, "contrast"),
        (s.estimate(0.5, 0.3, 0.7, 0.01), None, SD_X, "standard deviation"),
        (s.estimate(0.5, 0.3, 0.7, 0.01), 0.0, SD_X, "standard deviation"),
        (s.estimate(0.5, 0.3, 0.7, 0.01, metric="log_odds_ratio"), None, SD_X, "event"),
    ],
)
def test_a_causal_estimate_with_no_evalue_gives_a_recorded_gap(estimate, sd, contrast, word):
    got = confounding_evalue(estimate, sd, contrast=contrast)
    assert set(got) == {"gap"} and word in got["gap"]


def test_a_recorded_limitation_costs_one_point_and_names_itself():
    text = "the estimate no longer reaches the smallest effect of interest at a shift of -1"
    got = grade("supported", [], False, False, [text])
    assert got["grade"] == "B" and got["points"] == 3
    assert got["reasons"] == [f"missing-data sensitivity: {text}"]
    assert grade("supported", ["not_robust"], False, False, [text])["grade"] == "C"
    assert grade("supported", [], False, False, [])["grade"] == "A"
