"""The cancelled verdict limit that the timing bench measures: a verdict that the other adjustment
sets do not bear out becomes inconclusive."""

import pytest

from logos_eval.verdict_limit import limit_by_adjustment_sets

ALPHA = 0.05


def _estimate(value, low, high, p):
    return {
        "metric": "linear_coefficient",
        "value": value,
        "ci_low": low,
        "ci_high": high,
        "p_value": p,
    }


PLANNED = _estimate(0.8, 0.6, 1.0, 0.001)


def leg(name, value, p_adjusted, verdict="supported", covariates=()):
    estimate = None if value is None else _estimate(value, value - 0.2, value + 0.2, 0.01)
    return {
        "name": name,
        "covariates": list(covariates),
        "estimate": estimate,
        "p_adjusted": p_adjusted,
        "verdict": verdict,
    }


def limit(verdict, legs, confirmed=False, estimate=PLANNED, **over):
    return limit_by_adjustment_sets(
        verdict, estimate, legs, confirmed, alpha=ALPHA, planned_covariates=["age"], **over
    )


def test_supported_stays_when_every_leg_has_the_sign_and_a_p_below_alpha():
    both = [leg("no_adjustment", 0.7, 0.01), leg("wide_adjustment", 0.9, 0.001)]
    assert limit("supported", both) == {
        "verdict": "supported",
        "limited": False,
        "reason": None,
        "gaps": [],
    }


def test_a_same_sign_leg_that_is_not_significant_limits_supported():
    # positive control: the leg points the same way, but its adjusted p is not below alpha
    result = limit("supported", [leg("wide_adjustment", 0.3, 0.2, verdict="inconclusive")])
    assert result["verdict"] == "inconclusive" and result["limited"]
    assert "wide_adjustment" in result["reason"] and "age" in result["reason"]
    assert "0.8" in result["reason"] and "[0.6, 1]" in result["reason"]


def test_the_leg_s_own_verdict_word_does_not_matter_for_supported():
    kept = limit("supported", [leg("wide_adjustment", 0.5, 0.04, verdict="trivial")])
    assert not kept["limited"]


def test_a_leg_of_the_other_sign_limits_supported_and_a_zero_estimate_does_too():
    assert limit("supported", [leg("no_adjustment", -0.4, 0.001)])["limited"]
    assert limit("supported", [leg("no_adjustment", 0.0, 0.001)])["limited"]


def test_a_leg_with_no_adjusted_p_limits_supported():
    assert limit("supported", [leg("no_adjustment", 0.5, None)])["limited"]


@pytest.mark.parametrize("word", ["equivalent", "trivial"])
def test_a_flat_verdict_stays_only_when_every_leg_is_flat(word):
    flat = [leg("no_adjustment", 0.01, 0.9, verdict="equivalent")]
    flat.append(leg("wide_adjustment", 0.02, 0.8, verdict="trivial"))
    assert not limit(word, flat)["limited"]
    moved = [*flat, leg("x", 0.6, 0.001, verdict="supported")]
    assert limit(word, moved)["verdict"] == "inconclusive"
    unclear = [leg("x", 0.1, 0.3, verdict="inconclusive")]
    assert limit(word, unclear)["limited"]


@pytest.mark.parametrize("word", ["contradicted", "inconclusive", "not_computed"])
def test_other_verdicts_do_not_change(word):
    result = limit(word, [leg("no_adjustment", -0.9, 0.001)])
    assert result["verdict"] == word and not result["limited"]


def test_a_confirmed_timing_drops_the_no_adjustment_leg_only():
    flipped = leg("no_adjustment", -0.5, 0.001)
    assert limit("supported", [flipped])["limited"]
    assert not limit("supported", [flipped], confirmed=True)["limited"]
    wide = leg("wide_adjustment", -0.5, 0.001)
    assert limit("supported", [flipped, wide], confirmed=True)["limited"]


def test_a_leg_with_no_estimate_says_nothing_and_records_a_gap():
    result = limit("supported", [leg("wide_adjustment", None, None, verdict="not_computed")])
    assert result["verdict"] == "supported" and not result["limited"]
    assert result["gaps"] == [
        "wide_adjustment computed no estimate, so it says nothing about the verdict"
    ]
    both = limit(
        "supported", [leg("wide_adjustment", None, None), leg("no_adjustment", -0.5, 0.01)]
    )
    assert both["limited"] and len(both["gaps"]) == 1


def test_no_legs_change_nothing_and_a_main_without_an_estimate_is_kept():
    assert not limit("supported", [])["limited"]
    assert not limit("supported", [leg("no_adjustment", -0.5, 0.001)], estimate=None)["limited"]


def test_an_equivalence_hypothesis_is_judged_by_flatness():
    flat = [leg("wide_adjustment", 0.01, 0.9, verdict="supported")]
    assert not limit("supported", flat, direction="≈ 0")["limited"]
    off = [leg("wide_adjustment", 0.9, 0.001, verdict="contradicted")]
    assert limit("supported", off, direction="≈ 0")["limited"]
