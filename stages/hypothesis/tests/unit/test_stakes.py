"""The stakes of a hypothesis: the smallest detectable effect, the scenario table, the sign and size
errors and the fixed table of what each verdict would change, all computed by code."""

import math

import pytest
from scipy.stats import norm

from logos_hypothesis.evidence import stakes


def _gelman_carlin(r, n, alpha):
    """Power, wrong-sign share and exaggeration in closed form (Gelman and Carlin 2014): the
    estimate over its error is normal around lam, and significant beyond z."""
    lam = math.atanh(r) * math.sqrt(n - 3)
    z = norm.isf(alpha / 2)
    upper, lower = norm.sf(z - lam), norm.cdf(-z - lam)
    power = upper + lower
    size = lam * upper + norm.pdf(z - lam) + norm.pdf(z + lam) - lam * lower
    return power, lower / power, size / power / lam


def test_the_worked_example_eight_hundred_rows_and_three_hypotheses():
    alpha = 0.05 / 3
    power_10, _, _ = stakes.sign_and_size_errors(0.10, 800, alpha)
    power_05, wrong_05, ratio_05 = stakes.sign_and_size_errors(0.05, 800, alpha)
    assert power_10 == pytest.approx(0.67, abs=0.02)
    assert power_05 == pytest.approx(0.16, abs=0.02)
    assert ratio_05 >= 1.7
    for found, expected in zip(
        (power_05, wrong_05, ratio_05), _gelman_carlin(0.05, 800, alpha), strict=True
    ):
        assert found == pytest.approx(expected, rel=1e-3, abs=1e-6)


def test_the_chance_of_supported_is_the_power_of_the_one_side_when_no_equivalence_can_hold():
    # a margin far below the error: the equivalence test never passes, so trivial and equivalent
    # never happen and supported is significant with the predicted sign
    n, alpha, r = 400, 0.05, 0.12
    chances = stakes.verdict_chances(r, n, alpha, "> 0", 1e-4)
    lam = math.atanh(r) * math.sqrt(n - 3)
    assert chances["supported"] == pytest.approx(norm.sf(norm.isf(alpha / 2) - lam), abs=1e-3)
    assert chances["contradicted"] == pytest.approx(norm.cdf(-norm.isf(alpha / 2) - lam), abs=1e-4)
    assert chances["trivial"] == chances["equivalent"] == 0
    assert sum(chances.values()) == pytest.approx(1)


def test_a_standardized_mean_difference_reads_as_a_correlation_and_a_ratio_does_not():
    assert stakes.as_correlation(0.2, "standardized mean difference") == pytest.approx(
        0.2 / math.sqrt(4.04)
    )
    assert stakes.as_correlation(1.5, "odds ratio") is None
