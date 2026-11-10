"""The order of a column read from its labels alone."""

import pytest

from logos_tables.scales import read_scale

AGE = [
    "25-34 years old",
    "Under 18 years old",
    "35-44 years old",
    "18-24 years old",
    "65 years or older",
    "45-54 years old",
    "55-64 years old",
    "Prefer not to say",
]


def test_age_bands_are_ordered_with_the_refusal_outside_the_order():
    scale = read_scale(AGE)
    assert scale is not None and scale.family == "interval"
    assert scale.order == (
        "Under 18 years old",
        "18-24 years old",
        "25-34 years old",
        "35-44 years old",
        "45-54 years old",
        "55-64 years old",
        "65 years or older",
    )
    assert scale.outside == ("Prefer not to say",)
    assert scale.uppers["18-24 years old"] == 24
    assert scale.uppers["65 years or older"] is None


def test_thousands_and_a_shared_unit_are_read():
    scale = read_scale(
        ["10,000 or more employees", "20 to 99 employees", "Less than 20 employees", "I don't know"]
    )
    assert scale is not None
    assert scale.order[0] == "Less than 20 employees" and scale.outside == ("I don't know",)


def test_likert_with_an_outside_answer():
    scale = read_scale(
        ["Unfavorable", "Very favorable", "Indifferent", "Favorable", "Very unfavorable", "Unsure"]
    )
    assert scale is not None and scale.family == "favourability"
    assert scale.order == (
        "Very unfavorable",
        "Unfavorable",
        "Indifferent",
        "Favorable",
        "Very favorable",
    )
    assert scale.outside == ("Unsure",)


def test_trust_scale():
    scale = read_scale(
        [
            "Somewhat trust",
            "Somewhat distrust",
            "Neither trust nor distrust",
            "Highly distrust",
            "Highly trust",
        ]
    )
    assert scale is not None
    assert scale.order == (
        "Highly distrust",
        "Somewhat distrust",
        "Neither trust nor distrust",
        "Somewhat trust",
        "Highly trust",
    )


def test_frequency_words():
    scale = read_scale(["Often", "Never", "Sometimes", "Always", "Rarely"])
    assert scale is not None and scale.order == ("Never", "Rarely", "Sometimes", "Often", "Always")


@pytest.mark.parametrize(
    "labels",
    [
        ["Remote", "Hybrid (some remote, leans heavy to in-person)", "In-person", "Your choice"],
        ["Germany", "India", "United States of America", "Brazil"],
        ["Yes", "No", "Maybe"],
        ["Agree", "Disagree"],  # two levels order nothing
        ["1-2 days", "3-5 years", "6 years or more"],  # the bands count different things
        ["10-20", "15-25", "30-40"],  # overlapping bands are no scale
        ["A1", "B2", "C3"],
        ["Very favorable", "Somewhat trust", "Neutral"],  # words of two scales
    ],
)
def test_labels_without_an_order_are_left_alone(labels):
    assert read_scale(labels) is None


def test_the_order_does_not_depend_on_the_order_the_labels_arrive_in():
    for labels in (AGE, ["Often", "Never", "Sometimes", "Always", "Rarely", "I don't know"]):
        want = read_scale(labels)
        assert want is not None
        for shift in range(len(labels)):
            assert read_scale(labels[shift:] + labels[:shift]) == want
        assert read_scale(labels[::-1]) == want


def test_one_unread_level_leaves_the_column_alone():
    assert read_scale(["Under 18", "18-24", "25-34", "Just me"]) is None
