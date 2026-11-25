"""The regression-to-the-mean rival the plan lists: which columns code proposes it for, and when
the design closes it."""

import pytest

from logos_analysis.rivals import LOWERS_KIND, rtm_closed, rtm_proposals

SCALE = {"concept": "grade", "measure": "scale", "unit": "points 0-20"}
# G1, G2 and G3 are one stated series; the rest share the measure and the unit and are no series
DICTIONARY = [
    {"column": "tutoring", "concept": "programme", "measure": "nominal", "unit": ""},
    {"column": "G3", **SCALE, "series": "grade", "occasion": 3},
    {"column": "G1", **SCALE, "series": "grade", "occasion": 1},
    {"column": "G2", **SCALE, "series": "grade", "occasion": 2},
    {"column": "G_later", **SCALE, "series": "grade", "occasion": 4},
    {"column": "G_no_occasion", **SCALE, "series": "grade"},
    {"column": "G_other_series", **SCALE, "series": "exam", "occasion": 1},
    {"column": "G_no_series", **SCALE},
]
NO_SERIES = [{k: v for k, v in r.items() if k not in ("series", "occasion")} for r in DICTIONARY]


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        # G1 is in the outcome's series and grounded before: a rival that names it
        (["G1"], [], [("G1", [])]),
        # one dated after the exposure cannot be adjusted for: a stated limit that names no column
        ([], ["G2"], [("", ["G2"])]),
        # another series, no series though the measure and unit are the same, or an order nobody
        # grounded: none
        (["G_other_series"], [], []),
        (["G_no_series"], [], []),
        # the series of the outcome with a larger occasion, or with none stated: not earlier
        (["G_later"], [], []),
        (["G_no_occasion"], [], []),
        ([], [], []),
    ],
)
def test_a_proposal_needs_the_same_series_and_a_grounded_order(before, after, expected):
    found = rtm_proposals(DICTIONARY, ["tutoring"], ["G3"], before=before, after=after)
    assert [((r["columns"] or [""])[0], r.get("after_exposure", [])) for r in found] == expected
    assert all(r["kind"] not in LOWERS_KIND and not rtm_closed(r, []) for r in found)


def test_no_series_gives_no_proposal():
    assert rtm_proposals(NO_SERIES, ["tutoring"], ["G3"], before=["G1"], after=[]) == []


def test_adjusting_for_the_earlier_measure_closes_it():
    (rival,) = rtm_proposals(DICTIONARY, ["tutoring"], ["G3"], before=["G1"], after=[])
    assert rtm_closed(rival, ["G1", "age"]) and not rtm_closed(rival, ["age"])
