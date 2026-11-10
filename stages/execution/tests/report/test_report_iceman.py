"""The credibility rating of a candidate, against ratings worked by hand from the ICEMAN form
(version 1.1): the bands of item 3 and the overall strategy of item 7."""

import pytest

from logos_execution.report import iceman
from logos_execution.report.iceman import DEFINITE, NONE, NOT_APPLICABLE, PROBABLE, ceiling, rate

SCANNED = {"surprise": True, "noise_bar": 2.5}


def _test(p_one_sided, agrees=True, adjusted=0.4):
    return {
        "computed": True,
        "p_one_sided": p_one_sided,
        "sign_agrees": agrees,
        "p_adjusted": adjusted,
    }


def _effects(record):
    return {name: item["effect"] for name, item in record["items"].items()}


def test_a_small_p_with_a_noise_bar_is_capped_by_the_post_hoc_direction_and_the_missing_prior():
    # Form: item 1 definitely no (post hoc), item 2 little or no support, item 3 p 0.001 (at
    # most 0.005), item 4 the number is considered, item 5 not applicable. One response
    # definitely and one probably reduces: at most moderate.
    record = rate(timing="before", test=_test(0.0005), entry=SCANNED)
    assert _effects(record) == {
        "timing": NONE,
        "direction": DEFINITE,
        "prior_evidence": PROBABLE,
        "chance": NONE,
        "number_of_modifiers": NONE,
        "cut_points": NOT_APPLICABLE,
    }
    assert record["items"]["chance"]["rating"] == "Chance an unlikely explanation"
    assert record["interaction_p"] == pytest.approx(0.001)
    assert record["overall"] == "moderate"


def test_two_responses_that_probably_reduce_and_one_that_definitely_does_cap_at_moderate():
    # p 0.03 is in (0.01, 0.05]: chance a likely explanation or unclear.
    record = rate(timing="at", test=_test(0.015), entry=SCANNED)
    assert record["items"]["chance"]["effect"] == PROBABLE
    assert record["overall"] == "moderate"


def test_a_p_above_0_05_is_a_second_definite_reduction_and_caps_at_low():
    record = rate(timing="before", test=_test(0.035), entry=SCANNED)
    assert record["interaction_p"] == pytest.approx(0.07)
    assert record["items"]["chance"]["rating"] == "Chance a very likely explanation"
    assert record["overall"] == "low"


def test_when_every_item_reduces_credibility_the_rating_is_very_low():
    # unclear timing, post hoc, no prior evidence, p 0.07, no noise bar for the number tried
    record = rate(timing="unknown", test=_test(0.035), entry={"surprise": False})
    assert record["items"]["timing"]["effect"] == PROBABLE
    assert record["items"]["number_of_modifiers"]["rating"] == "Probably no or unclear"
    assert record["overall"] == "very low"


def test_a_candidate_with_no_test_has_an_unclear_chance_item():
    record = rate(timing="before", test={"computed": False}, entry=SCANNED)
    assert record["interaction_p"] is None
    assert record["items"]["chance"]["effect"] == PROBABLE
    assert record["overall"] == "moderate"


def test_the_form_is_not_applied_above_an_interaction_p_of_0_1():
    record = rate(timing="before", test=_test(0.1), entry=SCANNED)
    assert record["interaction_p"] == pytest.approx(0.2)
    assert record["overall"] is None
    assert "Not rated" in record["note"]


def test_an_interaction_in_the_opposite_direction_is_a_definite_reduction():
    record = rate(timing="before", test=_test(0.99, agrees=False), entry=SCANNED)
    assert record["interaction_p"] == pytest.approx(0.02)
    assert record["items"]["chance"]["effect"] == DEFINITE
    assert "opposite direction" in record["items"]["chance"]["comment"]
    assert record["overall"] == "low"


@pytest.mark.parametrize(
    ("p_one_sided", "rating"),
    [
        (0.0025, "Chance an unlikely explanation"),  # p 0.005
        (0.0026, "Chance may not explain"),  # p 0.0052
        (0.005, "Chance may not explain"),  # p 0.01
        (0.0051, "Chance a likely explanation or unclear"),  # p 0.0102
        (0.025, "Chance a likely explanation or unclear"),  # p 0.05
        (0.0251, "Chance a very likely explanation"),  # p 0.0502
    ],
)
def test_the_bands_of_the_interaction_p_value_are_the_forms(p_one_sided, rating):
    record = rate(timing="before", test=_test(p_one_sided), entry=SCANNED)
    assert record["items"]["chance"]["rating"] == rating


def test_the_strategy_of_the_form_for_the_overall_rating():
    assert ceiling([NONE, NONE, NOT_APPLICABLE]) == "high"
    assert ceiling([PROBABLE, DEFINITE, NONE]) == "moderate"
    assert ceiling([PROBABLE, PROBABLE, NONE]) == "moderate"
    assert ceiling([DEFINITE, DEFINITE, NONE]) == "low"
    assert ceiling([DEFINITE, PROBABLE, NOT_APPLICABLE]) == "very low"
    # one probable alone: the form names no cap; it stays below the high given for none
    assert ceiling([PROBABLE, NONE]) == "moderate"


def test_the_record_says_it_is_an_adaptation_that_changes_no_verdict_and_no_tier():
    record = rate(timing="before", test=_test(0.0005), entry=SCANNED)
    assert record["adaptation"] == iceman.ADAPTATION
    assert "randomised trials" in record["adaptation"] and "no tier" in record["adaptation"]
