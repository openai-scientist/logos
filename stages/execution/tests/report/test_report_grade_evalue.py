import pytest

from logos_execution.report.evalue import confounding_evalue
from logos_execution.report.grade import grade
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
    assert len(got["reasons"]) == 6
    for word in ("observational", "exploratory", "not robust", "diagnostic", "negative control"):
        assert any(word in reason for reason in got["reasons"]), word
    assert any("permutation" in reason for reason in got["reasons"])


@pytest.mark.parametrize(
    ("flags", "letter"),
    [([], "B"), (["not_robust"], "C"), (["not_robust", "bad_diagnostic"], "D")],
)
def test_points_map_to_letters(flags, letter):
    assert grade("supported", flags, True, False)["grade"] == letter


def test_fallback_used_costs_nothing():
    got = grade("supported", ["fallback_used"], observational=False, exploratory=False)
    assert got["grade"] == "A" and got["reasons"] == []


def test_not_computed_is_d():
    got = grade("not_computed", [], observational=False, exploratory=False)
    assert got["grade"] == "D" and got["reasons"]


def test_confounding_evalue_matches_a_hand_computed_value():
    # value 0.5, sd 2.0: d = 0.25; RR = exp(0.91 * 0.25) = exp(0.2275) = 1.25546;
    # E = RR + sqrt(RR * (RR - 1)) = 1.25546 + sqrt(1.25546 * 0.25546) = 1.25546 + 0.56630.
    # Interval [0.3, 0.7]: nearest limit 0.3; d = 0.15; RR = exp(0.1365) = 1.14625;
    # E = 1.14625 + sqrt(1.14625 * 0.14625) = 1.14625 + 0.40945.
    got = confounding_evalue(s.estimate(0.5, 0.3, 0.7, 0.01), 2.0)
    assert got["d"] == pytest.approx(0.25)
    assert got["point"] == pytest.approx(1.82177, abs=1e-4)
    assert got["interval"] == pytest.approx(1.5557, abs=1e-4)


def test_an_interval_that_crosses_zero_gives_one_and_the_sign_does_not_matter():
    crossing = confounding_evalue(s.estimate(0.5, -0.1, 0.7, 0.2), 2.0)
    assert crossing["interval"] == 1.0
    negative = confounding_evalue(s.estimate(-0.5, -0.7, -0.3, 0.01), 2.0)
    assert negative["point"] == pytest.approx(1.82177, abs=1e-4)
    assert negative["d"] == pytest.approx(-0.25)


def test_no_evalue_without_a_causal_linear_claim_and_a_standard_deviation():
    est = s.estimate(0.5, 0.3, 0.7, 0.01)
    assert confounding_evalue(est, 2.0, claim_type="association") is None
    assert confounding_evalue(s.estimate(0.5, 0.3, 0.7, 0.01, metric="log_odds_ratio"), 2.0) is None
    assert confounding_evalue(est, None) is None
    assert confounding_evalue(est, 0.0) is None
    assert confounding_evalue(None, 2.0) is None
