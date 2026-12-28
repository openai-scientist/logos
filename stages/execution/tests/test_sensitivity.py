"""Type S and M (Gelman & Carlin 2014): the closed form against a simulation of the estimate."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from logos_execution.sensitivity import retrodesign


@pytest.mark.parametrize(("truth", "se"), [(0.02, 0.01), (0.02, 0.03), (0.15, 0.04), (-0.1, 0.2)])
def test_the_closed_form_agrees_with_a_simulation(truth, se):
    found = retrodesign(truth, se, alpha=0.05)
    rng = np.random.default_rng(7)
    estimates = rng.normal(abs(truth), se, 400_000)
    significant = np.abs(estimates) > 1.959963984540054 * se
    assert found.power == pytest.approx(significant.mean(), abs=0.003)
    wrong = (estimates[significant] < 0).mean()
    assert found.type_s == pytest.approx(wrong, abs=0.004)
    exaggeration = np.abs(estimates[significant]).mean() / abs(truth)
    assert found.exaggeration == pytest.approx(exaggeration, rel=0.01)


def test_the_power_of_a_t_test_is_that_of_its_degrees_of_freedom():
    """Table of the noncentral t: 4 degrees of freedom, critical 2.776, a truth of 2 and 3
    standard errors; the normal approximation says 0.516 and 0.851."""
    for truth, df in ((2.0, 4), (3.0, 4), (2.0, 1)):
        crit = stats.t.ppf(0.975, df)
        exact = stats.nct.sf(crit, df, truth) + stats.nct.cdf(-crit, df, truth)
        assert retrodesign(truth, 1.0, df=df).power == pytest.approx(exact, abs=1e-4)
    # the far tail once came out as not a number, which read as a study without power
    assert retrodesign(250.0, 12.4, df=1e9).power == pytest.approx(1.0)
    assert retrodesign(2.8016, 1.0).power == pytest.approx(0.8, abs=1e-4)


def test_a_design_far_from_its_margin_neither_misses_nor_exaggerates():
    found = retrodesign(1.0, 0.01)
    assert found.power == pytest.approx(1.0)
    assert found.type_s == pytest.approx(0.0, abs=1e-12)
    assert found.exaggeration == pytest.approx(1.0, abs=1e-6)


def test_a_weak_design_exaggerates_what_it_finds():
    found = retrodesign(0.02, 0.05)
    assert found.power < 0.1 and found.exaggeration > 4 and found.type_s > 0.05


def test_a_retrodesign_needs_a_spread_and_a_truth():
    with pytest.raises(ValueError):
        retrodesign(0.0, 0.1)
    with pytest.raises(ValueError):
        retrodesign(0.1, 0.0)
