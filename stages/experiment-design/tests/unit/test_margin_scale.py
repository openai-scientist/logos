"""The tail ratio of a release and the smallest detectable effect, against closed forms."""

import math

import pytest
from scipy import stats

from logos_experiment_design import releases
from logos_experiment_design.science.noncentrality import detectable_effect, scaled_power


def test_the_tail_ratio_of_a_lognormal_column_matches_its_closed_form():
    levels = [0.01, 0.25, 0.75, 0.99]
    sigma = 2.0
    values = [math.exp(sigma * stats.norm.ppf(q)) for q in levels]
    column = {"kind": "numeric", "quantiles": {"levels": levels, "values": values}}
    by_hand = (math.exp(sigma * 2.3263) - math.exp(-sigma * 2.3263)) / (
        math.exp(sigma * 0.6745) - math.exp(-sigma * 0.6745)
    )
    assert releases.tail_ratio(column) == pytest.approx(by_hand, rel=1e-3)
    assert by_hand > 6.0  # the default limit
    normal = [stats.norm.ppf(q) for q in levels]
    column["quantiles"]["values"] = normal
    assert releases.tail_ratio(column) == pytest.approx(3.45, abs=0.01)  # a normal variable


def test_the_smallest_detectable_effect_matches_the_noncentrality_by_hand():
    # power 0.5 at the SESOI: the noncentrality is z_(0.975) = 1.95996; power 0.8 needs 2.80159
    assert detectable_effect(0.2, 0.5, 0.05, 0.8, 1000) == pytest.approx(
        0.2 * 2.80159 / 1.95996, rel=1e-4
    )
    assert detectable_effect(0.2, 0.8, 0.05, 0.8, 1000) == pytest.approx(0.2, rel=1e-9)
    # a design with power above the target detects less than the SESOI
    assert detectable_effect(0.2, 0.95, 0.05, 0.8, 1000) < 0.2
    # round trip: the power at the effect it returns is the target
    found = detectable_effect(0.2, 0.3, 0.05, 0.8, 1000)
    assert scaled_power(0.3, 0.05, found / 0.2, 1000) == pytest.approx(0.8, abs=1e-6)
    assert detectable_effect(0.2, 0.0001, 0.05, 0.8, 1_000_000) is None  # below its own alpha
