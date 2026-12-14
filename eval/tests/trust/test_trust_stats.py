"""The exact binomial rules of the trust bench, against numbers computed by hand or published."""

import math

import pytest

from logos_eval.trust import stats


def test_clopper_pearson_matches_the_published_bounds():
    assert stats.clopper_pearson(0, 60)[1] == pytest.approx(0.060, abs=5e-4)
    assert stats.clopper_pearson(8, 9)[0] == pytest.approx(0.518, abs=5e-4)
    assert stats.clopper_pearson(0, 5)[0] == 0.0 and stats.clopper_pearson(5, 5)[1] == 1.0


def test_the_one_sided_bounds_are_where_the_binomial_tail_is_five_percent():
    def at_most(k, n, p):
        return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))

    for k, n, bound in ((4, 80, 0.1108), (5, 240, 0.0433), (6, 240, 0.0487)):
        upper = stats.upper_one_sided(k, n)
        assert upper == pytest.approx(bound, abs=5e-5)
        assert at_most(k, n, upper) == pytest.approx(0.05)
    lower = stats.lower_one_sided(8, 80)
    assert 1 - at_most(7, 80, lower) == pytest.approx(0.05)
    assert stats.upper_one_sided(0, 59) < 0.05 < stats.upper_one_sided(0, 58)


def test_runs_needed_and_the_power_of_the_rule():
    assert stats.runs_needed(0.05, 0.10) == 231
    assert stats.runs_needed(0.05, 0.08) == 544
    assert stats.power_of_rule(240, 0.05) == pytest.approx(0.78, abs=0.01)
    assert stats.noninferiority_runs(0.20, 0.10) == 157


def test_three_states_and_a_look_before_the_last_only_fails():
    assert stats.three_state(0, 60) == stats.PASS
    assert stats.three_state(30, 100) == stats.FAIL
    assert stats.three_state(5, 60) == stats.INSUFFICIENT
    # the same count at a first look of two can fail, never pass
    assert stats.three_state(0, 60, look=1, looks=2) == stats.INSUFFICIENT
    assert stats.three_state(30, 100, look=1, looks=2) == stats.FAIL
    # Bonferroni: two looks need a wider interval to pass at the last
    assert stats.three_state(1, 60) == stats.PASS
    assert stats.three_state(1, 60, look=2, looks=2) == stats.INSUFFICIENT
    with pytest.raises(ValueError):
        stats.three_state(0, 10, look=3, looks=2)


def test_pass_hat_k_is_the_chance_all_k_repeats_pass():
    # task one passes 2 of 3: C(2,2)/C(3,2) = 1/3; task two passes 3 of 3: 1
    assert stats.pass_hat_k([(2, 3), (3, 3)], 2) == pytest.approx((1 / 3 + 1) / 2)
    assert stats.pass_hat_k([(2, 3)], 1) == pytest.approx(2 / 3)


def test_icc_of_anova_and_the_design_effect():
    # means 2 and 5, grand 3.5: MSB = 13.5, MSW = 1, k0 = 3 -> (13.5 - 1) / (13.5 + 2)
    assert stats.icc([[1, 2, 3], [4, 5, 6]]) == pytest.approx(12.5 / 15.5)
    assert stats.design_effect(0.1, 5) == pytest.approx(1.4)
    assert stats.runs_with_clusters(231, 0.1, 5) == 324


def test_noninferiority_resamples_whole_datasets_with_a_fixed_seed():
    a = [1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1]
    b = [1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1]
    clusters = [f"d{i // 3}" for i in range(12)]
    first = stats.noninferior(a, b, clusters)
    assert first == stats.noninferior(a, b, clusters)
    assert first["difference"] == 0.0
    lo, hi = first["interval_95"]
    assert lo <= 0 <= hi
    assert first["not_worse"] is (lo > -0.10)
    assert first["strength"]["label"] == "bằng chứng sơ bộ"
    worse = stats.noninferior([0] * 12, [1] * 12, clusters)
    assert worse["not_worse"] is False
