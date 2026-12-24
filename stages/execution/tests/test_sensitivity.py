"""Type S and M (Gelman & Carlin 2014): the closed form against a simulation of the estimate."""

from __future__ import annotations

import numpy as np
import pytest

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


def test_a_retrodesign_needs_a_spread_and_a_truth():
    with pytest.raises(ValueError):
        retrodesign(0.0, 0.1)
    with pytest.raises(ValueError):
        retrodesign(0.1, 0.0)
