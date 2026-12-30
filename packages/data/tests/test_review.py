"""One reading of a review's point for the four Workspaces: the author answers, only the reviewer
closes, and only a broken integrity rule nobody answered stops a handoff."""


import pytest

from logos_data.review import (
    MENTIONED,
    PERSON,
    Point,
    answerable,
    as_it_stands,
    open_blockers,
)

RULE = {"rule": "provenance", "clear_when": "the quote is on the page"}
IMPORTANT = {"important": True}


@pytest.mark.parametrize(
    ("said", "stops", "asks"),
    [
        ({}, False, False),
        (IMPORTANT, False, True),  # heavy, no rule: an answer or a limitation, no stop
        (RULE, True, True),
        ({"rule": "provenance"}, False, False),  # nothing says what clears it
        (RULE | {"answer": "fixed"}, False, False),
        (RULE | {"answer": "fixed", "closed": False}, True, True),  # read again, still there
        (RULE | {"answer": "limit"}, False, False),
        (RULE | {"closed": True}, False, False),
    ],
)
def test_what_stops_and_what_asks(said, stops, asks):
    point = Point(id=0, text="x", **said)
    assert (point.stops, point.asks) == (stops, asks)
    assert bool(open_blockers([point])) is stops


def test_only_the_reviewer_closes_a_point_and_its_words_say_how_it_stands():
    def stands(**said):
        return Point(id=0, text="x", important=True, **said).stands

    fixed = {"answer": "fixed", "reason": "The unit is named."}
    assert stands() == "no answer"
    assert stands(**fixed) == (
        "the assistant says it is fixed: The unit is named; nobody checked it again"
    )
    assert "still stands: the unit is wrong" in stands(
        **fixed, closed=False, why="the unit is wrong"
    )
    assert stands(**fixed, closed=True) == "closed by the reviewer"
    assert stands(answer=MENTIONED) == "mentioned since; how it was handled is not known"


def test_the_person_s_answer_stands_and_no_answer_opens_a_closed_point():
    theirs = Point(id=0, text="x", rule="r", clear_when="c", answer="fixed", reason="done",
                   by=PERSON)  # fmt: skip
    word = {"0": {"closed": False, "why": "no", "answer": "fixed", "reason": "done"}}
    (left,) = as_it_stands([theirs], [(word, [])])
    assert left.stops and not left.asks  # shown to the person, asked of nobody else
    with pytest.raises(ValueError, match="researcher"):
        answerable([left], 0, "fixed", by_agent=True)
    answerable([left], 0, "fixed", by_agent=False)
    late = {"answer": "disagree", "reason": "late"}
    (closed,) = as_it_stands([theirs], [({"0": word["0"] | {"closed": True}}, [(0, late)])])
    assert closed.closed and closed.answer == "fixed"
    with pytest.raises(ValueError, match="no standing point 0"):
        answerable([closed], 0, "disagree", by_agent=False)
    # but the person may keep it as a limitation all the same, and only they
    answerable([closed], 0, "limit", by_agent=False)
    with pytest.raises(ValueError, match="no standing point 0"):
        answerable([closed], 0, "limit", by_agent=True)
    kept = {"answer": "limit", "reason": "readers should know", "by": PERSON}
    (left,) = as_it_stands([theirs], [({"0": word["0"] | {"closed": True}}, [(0, kept)])])
    assert left.closed and left.travels and "kept as a limitation" in left.stands
