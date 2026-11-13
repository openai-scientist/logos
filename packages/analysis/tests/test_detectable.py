"""The smallest detectable correlation, checked against statsmodels' normal power solver, which
finds the effect by root search and shares no code with the closed form."""

import math

import pytest
from statsmodels.stats.power import NormalIndPower

from logos_analysis.detectable import correlation_mde


@pytest.mark.parametrize(
    ("n", "alpha", "power", "two_sided"),
    [
        (85, 0.05, 0.8, True),
        (200, 0.01, 0.9, True),
        (50, 0.05, 0.8, False),
        (800, 0.05 / 3, 0.8, True),
    ],
)
def test_the_mde_matches_the_statsmodels_solver_on_the_fisher_z_scale(n, alpha, power, two_sided):
    # a one-sample normal test (ratio 0) of n - 3 rows: the Fisher z of r has error 1 / sqrt(n - 3);
    # the solver stops at its own tolerance and counts the far tail, so they agree to 1e-5
    z = NormalIndPower().solve_power(
        effect_size=None,
        nobs1=n - 3,
        alpha=alpha,
        power=power,
        ratio=0,
        alternative="two-sided" if two_sided else "larger",
    )
    assert correlation_mde(n, alpha, power, two_sided) == pytest.approx(math.tanh(z), abs=1e-5)


def test_eight_hundred_rows_at_the_worst_holm_level_of_three_detect_about_0_114():
    assert correlation_mde(800, 0.05 / 3, 0.8) == pytest.approx(0.114, abs=0.001)


def test_a_power_at_or_below_the_level_has_no_mde_and_too_few_rows_are_refused():
    assert correlation_mde(100, 0.05, 0.02) is None
    with pytest.raises(ValueError):
        correlation_mde(3, 0.05, 0.8)
