"""Minimum detectable effects, checked against values computed here from scipy."""

import math

import pytest
from scipy import stats
from scipy.optimize import brentq

from logos_experiment_design.science.models import CalculationRequest
from logos_experiment_design.science.registry import calculate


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


@pytest.mark.parametrize(
    "n,alpha,power,sidedness",
    [(85, 0.05, 0.8, "two_sided"), (200, 0.01, 0.9, "two_sided"), (50, 0.05, 0.8, "one_sided")],
)
def test_correlation_mde_matches_the_fisher_z_reference(n, alpha, power, sidedness):
    result = calculate(
        correlation_request(n, alpha=alpha, target_power=power, sidedness=sidedness),
        frozenset({"correlation_mde"}),
    )
    two_sided = sidedness == "two_sided"
    critical = stats.norm.isf(alpha / (2 if two_sided else 1))

    def reach(z):  # the power of a z test of mean z, both tails when two-sided
        return stats.norm.sf(critical - z) + (stats.norm.cdf(-critical - z) if two_sided else 0.0)

    z = brentq(lambda s: reach(s) - power, 0.0, 20.0, xtol=1e-13)
    assert result.status == "computed"
    assert result.mde == pytest.approx(math.tanh(z / math.sqrt(n - 3)), abs=1e-9)
