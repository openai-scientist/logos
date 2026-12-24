"""The exact rules of Spec 5, 2, checked against numbers the spec itself gives."""

from __future__ import annotations

import pytest

from logos_eval import stats


def test_zero_of_45_clean_tables_bounds_false_alarms_at_about_eight_percent():
    assert stats.clopper_pearson(0, 45)[1] == pytest.approx(0.0787, abs=5e-4)


def test_an_estimate_comes_with_its_interval_and_a_reading_after_it():
    said = stats.reading(3, 38, 0.10)
    assert said["estimate"] == pytest.approx(3 / 38)
    assert said["low"] < said["estimate"] < said["high"]
    assert said["reading"] == stats.NOT_ENOUGH and said["runs_needed"] > 38


def test_a_rate_well_under_the_mark_meets_it_and_one_over_misses_it():
    assert stats.reading(0, 60, 0.10)["reading"] == stats.MEETS
    assert stats.reading(20, 40, 0.10)["reading"] == stats.MISSES
    assert stats.reading(39, 40, 0.80, below=False)["reading"] == stats.MEETS


def test_an_early_look_may_refute_but_never_pass():
    assert stats.reading(0, 60, 0.10, look=1, looks=2)["reading"] == stats.NOT_ENOUGH
    assert stats.reading(20, 40, 0.10, look=1, looks=2)["reading"] == stats.MISSES


def test_38_null_runs_refute_a_rate_of_twenty_percent_with_power_about_eighty():
    # Spec 5, 8: batch 4 has 38 runs without an effect; at a true rate of 20% the lower bound
    # clears 5% (the old fail bound) with power about 0.8
    assert stats.power_of_reading(38, 0.20, 0.05, below=False) == pytest.approx(0.8, abs=0.05)


def test_paired_arms_on_the_same_tables_are_not_worse_when_they_agree():
    a = [1, 0, 1, 1, 0, 1, 1, 1] * 5
    found = stats.noninferior(a, a, [f"t{i % 20}" for i in range(40)])
    assert found["difference"] == 0 and found["not_worse"] and found["preliminary"]
    worse = stats.noninferior([0] * 40, [1] * 40, [f"t{i % 20}" for i in range(40)])
    assert not worse["not_worse"]


def test_pass_hat_k_and_icc():
    assert stats.pass_hat_k([(3, 3), (2, 3)], 3) == pytest.approx(0.5)
    assert stats.icc([[1, 1, 1], [0, 0, 0]]) == pytest.approx(1.0)
    assert stats.design_effect(0.02, 2) == pytest.approx(1.02)


def test_a_share_pooled_over_tables_draws_whole_tables_and_says_when_it_is_preliminary():
    counts = [(1, 2), (2, 2), (0, 2), (1, 2)]
    made = stats.cluster_share(counts)
    assert made["estimate"] == pytest.approx(0.5) and made["tables"] == 4
    assert made["low"] < 0.5 < made["high"] and made["preliminary"]
    assert made == stats.cluster_share(counts)  # the seed is fixed
    assert not stats.cluster_share([(1, 2)] * stats.STRONG_TABLES)["preliminary"]
    with pytest.raises(ValueError):
        stats.cluster_share([(0, 0)])


def test_the_icc_of_counts_is_high_when_tables_differ_and_none_with_one_table():
    assert stats.icc_of_counts([(5, 5), (0, 5), (5, 5), (0, 5)]) == pytest.approx(1.0)
    assert stats.icc_of_counts([(2, 4), (2, 4)]) < 0.1
    assert stats.icc_of_counts([(1, 2)]) is None
