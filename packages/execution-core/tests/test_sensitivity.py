"""Type S and M (Gelman & Carlin 2014): the closed form against a simulation of the estimate."""

from __future__ import annotations

import numpy as np
import pytest

from logos_execution_core.sensitivity import retrodesign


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
