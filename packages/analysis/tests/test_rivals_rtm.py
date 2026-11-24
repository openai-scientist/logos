"""The regression-to-the-mean rival the plan lists: which columns code proposes it for, and when
the design closes it."""

import pytest

from logos_analysis.rivals import LOWERS_KIND, rtm_closed, rtm_proposals

SCALE = {"concept": "grade", "measure": "scale", "unit": "points 0-20"}
DICTIONARY = [
    {"column": "tutoring", "concept": "programme", "measure": "nominal", "unit": ""},
    {"column": "G3", **SCALE},
    {"column": "G1", **SCALE},
    {"column": "G2", **SCALE},
    {"column": "G_other_scale", **{**SCALE, "unit": "percent"}},
    {"column": "G_other_group", **SCALE},
]
# the confirmed measurement series of the source: G1, G2 and G3 were made the same way
GROUPS = [["G1", "G2", "G3", "G_other_scale"], ["G_other_group", "tutoring"]]


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        # G1 shares the outcome's group and scale and is grounded before: a rival that names it
        (["G1"], [], [("G1", [])]),
        # one dated after the exposure cannot be adjusted for: a stated limit that names no column
        ([], ["G2"], [("", ["G2"])]),
        # the same concept in another group, another unit, or an order nobody grounded: none
        (["G_other_group"], [], []),
        (["G_other_scale"], [], []),
        ([], [], []),
    ],
)
def test_a_proposal_needs_the_same_group_scale_and_a_grounded_order(before, after, expected):
    found = rtm_proposals(
        DICTIONARY, ["tutoring"], ["G3"], groups=GROUPS, before=before, after=after
    )
    assert [((r["columns"] or [""])[0], r.get("after_exposure", [])) for r in found] == expected
    assert all(r["kind"] not in LOWERS_KIND and not rtm_closed(r, []) for r in found)


def test_no_group_entry_gives_no_proposal():
    assert rtm_proposals(DICTIONARY, ["tutoring"], ["G3"], groups=[], before=["G1"], after=[]) == []


def test_adjusting_for_the_earlier_measure_closes_it():
    (rival,) = rtm_proposals(
        DICTIONARY, ["tutoring"], ["G3"], groups=GROUPS, before=["G1"], after=[]
    )
    assert rtm_closed(rival, ["G1", "age"]) and not rtm_closed(rival, ["age"])
