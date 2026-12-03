import numpy as np
import pytest
from scipy import integrate
from scipy.stats import nct, norm
from scipy.stats import t as student

from logos_analysis.planned_power import planned_power, planned_power_words, type_m_ratio
from logos_analysis.verdict import weak_confirmation


def _by_integration(effect: float, se: float, alpha: float = 0.05) -> tuple[float, float]:
    """The power and the mean |estimate| / effect among significant estimates, by quadrature."""
    cut = norm.isf(alpha / 2) * se
    power = norm.sf(cut, effect, se) + norm.cdf(-cut, effect, se)

    def weighted(x: float) -> float:
        return abs(x) * norm.pdf(x, effect, se)

    mass = integrate.quad(weighted, cut, np.inf)[0] + integrate.quad(weighted, -np.inf, -cut)[0]
    return float(power), mass / power / effect


@pytest.mark.parametrize(("effect", "se"), [(2.0, 8.1), (1.0, 0.5), (1.0, 1.0), (0.3, 0.1)])
def test_type_m_matches_numerical_integration(effect, se):
    power, expected = _by_integration(effect, se)
    assert type_m_ratio(power) == pytest.approx(expected, rel=1e-6)


def test_type_m_matches_gelman_and_carlin_example():
    # Gelman and Carlin (2014): a true effect of 2 with a standard error of 8.1 exaggerates by 9.7
    power, _ = _by_integration(2.0, 8.1)
    assert type_m_ratio(power) == pytest.approx(9.7, rel=0.03)


def test_type_m_is_undefined_when_a_significant_result_says_nothing_of_size():
    assert type_m_ratio(0.05) is None
    assert type_m_ratio(1.0) is None


def _hypothesis(sesoi, power=0.4):
    points = [
        {"id": "a", "value": 0.4, "power": power},
        {"id": "b", "value": 0.8, "power": 0.99},
        {"id": "c", "value": 1.0, "not_computed": "no spread"},
    ]
    rule = {"sesoi": sesoi, "power_curve": {"alpha": 0.05, "n": 100, "points": points}}
    return {"decision_rule": rule}


def test_the_plan_gives_the_point_of_the_stated_sesoi_or_every_candidate():
    stated = planned_power(_hypothesis(0.4))
    assert stated["kind"] == "at_sesoi"
    assert [p["id"] for p in stated["points"]] == ["a"]
    assert stated["points"][0]["type_m"] == pytest.approx(type_m_ratio(0.4))
    open_ = planned_power(_hypothesis(None))
    assert open_["kind"] == "candidates"
    assert [p["id"] for p in open_["points"]] == ["a", "b"]  # a point with no power is left out
    assert planned_power({"decision_rule": {}}) is None


def test_a_low_planned_power_alone_holds_no_claim_and_an_unsealed_run_does():
    hypothesis = {
        **_hypothesis(0.4, power=0.1),
        "split_choice": {"kind": "confirmatory", "power": 0.1},
    }
    assert weak_confirmation(hypothesis) is None
    assert weak_confirmation(hypothesis, unsealed=True) is not None  # positive control


@pytest.mark.parametrize(("df", "two_sided"), [(6, True), (30, True), (12, False)])
def test_type_m_of_a_t_test_matches_simulation(df, two_sided):
    rng = np.random.default_rng(7)
    shift = 1.4
    crit = student.isf(0.025 if two_sided else 0.05, df)
    z = rng.normal(shift, 1.0, 4_000_000)
    se = np.sqrt(rng.chisquare(df, z.size) / df)
    hit = (np.abs(z) if two_sided else z) > crit * se
    power = nct.sf(crit, df, shift) + (nct.cdf(-crit, df, shift) if two_sided else 0.0)
    assert hit.mean() == pytest.approx(power, abs=2e-3)
    expected = np.abs(z[hit]).mean() / shift
    assert type_m_ratio(power, 0.05, df, two_sided) == pytest.approx(expected, rel=5e-3)


def test_type_m_of_a_large_t_test_is_the_normal_closed_form():
    power = 0.4
    assert type_m_ratio(power, 0.05, 200_000) == pytest.approx(type_m_ratio(power), rel=1e-3)


def test_a_curve_with_its_test_reads_type_m_on_it_and_one_without_says_what_it_assumed():
    points = [{"id": "a", "value": 0.4, "power": 0.4}]
    rule = {"sesoi": 0.4, "power_curve": {"alpha": 0.05, "points": points, "df_den": 20}}
    own = planned_power({"decision_rule": rule})
    assert own["type_m_basis"].startswith("t test on 20 residual degrees")
    assert own["points"][0]["type_m"] == pytest.approx(type_m_ratio(0.4, 0.05, 20))
    rule["power_curve"] = {"alpha": 0.05, "points": points}
    assumed = planned_power({"decision_rule": rule})
    assert assumed["type_m_basis"] == "normal approximation, two-sided"
    assert assumed["points"][0]["type_m"] == pytest.approx(type_m_ratio(0.4))


def test_a_stated_effect_with_no_point_is_not_said_to_be_unstated():
    said = planned_power_words(planned_power(_hypothesis(0.5)))
    assert "none is stated" not in said and "0.5" in said
    assert "none is stated" in planned_power_words(planned_power(_hypothesis(None)))  # control
