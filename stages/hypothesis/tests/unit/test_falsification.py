"""The falsification and the smallest effect of interest are computed by code, from the prediction,
the columns and the published range of the cited cards."""

import pytest

from logos_hypothesis.falsification import falsification, sesoi_suggestion

_R = {"value": 0.08, "metric": "correlation"}


@pytest.mark.parametrize(
    ("prediction", "zone", "within", "words"),
    [
        ("> 0", [None, 0.08], None, "at or below 0.08"),
        ("< 0", [-0.08, None], None, "at or above -0.08"),
        ("!= 0", [-0.08, 0.08], None, "between -0.08 and 0.08"),
        ("≈ 0", [None, None], [-0.08, 0.08], "outside -0.08 and 0.08"),
    ],
)
def test_a_published_threshold_sets_the_zone_the_unit_and_the_words(
    prediction, zone, within, words
):
    made = falsification(prediction, ["Hours"], ["Score"], _R)
    assert made["zone"] == zone and made.get("within") == within
    assert made["unit"] == "correlation"
    assert words in made["text"] and "Hours" in made["text"] and "Score" in made["text"]


@pytest.mark.parametrize(
    ("prediction", "zone"),
    [("> 0", [None, 0.0]), ("< 0", [0.0, None]), ("!= 0", [0.0, 0.0]), ("≈ 0", [None, None])],
)
def test_without_a_published_threshold_the_text_names_the_margin_of_the_design_stage(
    prediction, zone
):
    made = falsification(prediction, ["Hours"], ["Score"], {"value": None, "limitation": "x"})
    assert made["zone"] == zone and "within" not in made
    assert "smallest effect of interest" in made["text"] and "Hours" in made["text"]
    assert made == falsification(prediction, ["Hours"], ["Score"])


@pytest.mark.parametrize(
    ("low", "high", "measure", "value"),
    [
        (0.21, 0.4, "correlation", 0.1),  # a large published effect only tightens the convention
        (0.04, 0.3, "correlation", 0.04),
        (-0.3, -0.04, "correlation", 0.04),
        (0.15, 0.5, "standardized mean difference", 0.15),
        (0.6, 0.9, "standardized mean difference", 0.2),
    ],
)
def test_the_suggestion_is_the_smallest_published_effect_at_most_the_conventional_small_one(
    low, high, measure, value
):
    found = {"measure": measure, "low": low, "high": high, "card_ids": ["c1"]}
    made = sesoi_suggestion(found)
    assert (made["value"], made["metric"], made["card_ids"]) == (value, measure, ["c1"])
    assert made["source"] and "limitation" not in made


@pytest.mark.parametrize(
    ("found", "word"),
    [
        (None, "no cited card"),
        ({"measure": "odds ratio", "low": 1.2, "high": 1.9, "card_ids": ["c1"]}, "ratio"),
        ({"measure": "correlation", "low": -0.2, "high": 0.3, "card_ids": ["c1"]}, "sign"),
        ({"measure": "correlation", "low": 0.0, "high": 0.3, "card_ids": ["c1"]}, "sign"),
    ],
)
def test_a_range_that_gives_no_threshold_records_the_limitation(found, word):
    made = sesoi_suggestion(found)
    assert made["value"] is None and word in made["limitation"]


def test_only_a_causal_claim_names_an_effect():
    association = falsification("> 0", ["Hours"], ["Score"])["text"]
    assert "association of Hours with Score" in association and "effect of Hours" not in association
    causal = falsification("> 0", ["Hours"], ["Score"], causal=True)["text"]
    assert "the effect of Hours on Score" in causal
