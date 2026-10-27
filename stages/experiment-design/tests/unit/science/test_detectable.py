"""Minimum detectable effects, checked against values computed here from scipy."""

import math

import pytest
from scipy import stats
from scipy.optimize import brentq

from logos_experiment_design.science.models import CalculationRequest
from logos_experiment_design.science.registry import CALCULATORS, calculate


def mde_request(n_groups=[64, 64], **changes):  # noqa: B006 - never mutated
    values = dict(
        calculator_id="mde_two_groups",
        n_groups=n_groups,
        alpha=0.05,
        target_power=0.8,
        sidedness="two_sided",
    )
    return CalculationRequest(**(values | changes))


def correlation_request(n_total=85, **changes):
    values = dict(
        calculator_id="correlation_mde",
        n_total=n_total,
        alpha=0.05,
        target_power=0.8,
        sidedness="two_sided",
    )
    return CalculationRequest(**(values | changes))


def reference_d(n1, n2, alpha, power, two_sided):
    df = n1 + n2 - 2
    critical = stats.t.isf(alpha / (2 if two_sided else 1), df)

    def achieved(d):
        nc = d / math.sqrt(1 / n1 + 1 / n2)
        value = stats.nct.sf(critical, df, nc)
        return value + (stats.nct.cdf(-critical, df, nc) if two_sided else 0) - power

    return brentq(achieved, 1e-6, 1.5)


@pytest.mark.parametrize(
    "groups,alpha,power,sidedness",
    [
        ((64, 64), 0.05, 0.8, "two_sided"),
        ((30, 90), 0.05, 0.8, "two_sided"),
        ((20, 25), 0.01, 0.9, "two_sided"),
        ((64, 64), 0.05, 0.8, "one_sided"),
    ],
)
def test_mde_two_groups_matches_the_noncentral_t_reference(groups, alpha, power, sidedness):
    result = calculate(
        mde_request(list(groups), alpha=alpha, target_power=power, sidedness=sidedness),
        frozenset({"mde_two_groups"}),
    )
    expected = reference_d(*groups, alpha, power, sidedness == "two_sided")
    assert result.status == "computed"
    assert result.mde == pytest.approx(expected, abs=1e-6)
    assert result.df == sum(groups) - 2
    assert result.normalized_inputs["n1"] == groups[0]


def test_power_two_groups_refuses_an_effect_or_sd_that_is_not_positive():
    base = dict(
        calculator_id="power_two_groups",
        n_groups=[30, 40],
        alpha=0.05,
        sidedness="two_sided",
    )
    good = {"provenance": "assumption"}
    ok = CalculationRequest(**base, effect={"value": 1.0, **good}, sd={"value": 2.0, **good})
    assert CALCULATORS["power_two_groups"](ok).status == "computed"
    for effect, sd, word in ((0.0, 2.0, "effect"), (1.0, -1.0, "sd")):
        bad = CalculationRequest(**base, effect={"value": effect, **good}, sd={"value": sd, **good})
        result = CALCULATORS["power_two_groups"](bad)
        assert result.status == "not_computed" and word in " ".join(result.reasons)


def test_mde_two_groups_reproduces_the_textbook_value():
    # n = 64 per group, alpha 0.05 two-sided, power 0.8: d = 0.50 (Cohen); the normal
    # approximation (1.96 + 0.8416) * sqrt(2 / 64) gives 0.495
    result = CALCULATORS["mde_two_groups"](mde_request())
    assert result.mde == pytest.approx(0.50, abs=0.005)
    assert result.mde == pytest.approx((1.959964 + 0.841621) * math.sqrt(2 / 64), abs=0.01)


@pytest.mark.parametrize(
    "n,alpha,power,sidedness",
    [(85, 0.05, 0.8, "two_sided"), (200, 0.01, 0.9, "two_sided"), (50, 0.05, 0.8, "one_sided")],
)
def test_correlation_mde_matches_the_fisher_z_reference(n, alpha, power, sidedness):
    result = calculate(
        correlation_request(n, alpha=alpha, target_power=power, sidedness=sidedness),
        frozenset({"correlation_mde"}),
    )
    tail = 2 if sidedness == "two_sided" else 1
    z = stats.norm.isf(alpha / tail) + stats.norm.ppf(power)
    assert result.status == "computed"
    assert result.mde == pytest.approx(math.tanh(z / math.sqrt(n - 3)), abs=1e-9)


def test_correlation_mde_for_85_rows_is_about_0_30():
    assert CALCULATORS["correlation_mde"](correlation_request()).mde == pytest.approx(
        0.30, abs=0.005
    )


@pytest.mark.parametrize(
    "request_,reason",
    [
        (mde_request(n_groups=[64]), "n_groups"),
        (mde_request(n_groups=[64, 1]), "n_groups"),
        (mde_request(n_groups=None), "n_groups"),
        (mde_request(alpha=1.5), "alpha"),
        (mde_request(sidedness="both"), "sidedness"),
        (mde_request(target_power=1.0), "power"),
        (mde_request(alpha=0.5, target_power=0.4), "exceed alpha"),
        (correlation_request(n_total=3), "n_total"),
        (correlation_request(n_total=None), "n_total"),
        (correlation_request(alpha=0), "alpha"),
    ],
)
def test_an_unusable_request_is_not_computed_with_its_reason(request_, reason):
    result = CALCULATORS[request_.calculator_id](request_)
    assert result.status == "not_computed" and result.mde is None
    assert any(reason in r for r in result.reasons)


def test_the_pack_gate_applies_to_the_new_calculators():
    result = calculate(mde_request(), frozenset({"holm"}))
    assert result.status == "not_computed" and "not enabled" in result.reasons[0]
