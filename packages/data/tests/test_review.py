"""One reading of a review's point for the four Workspaces: the author answers, only the reviewer
closes, and only a broken integrity rule nobody answered stops a handoff."""

from dataclasses import replace

import pytest

from logos_data.review import (
    MENTIONED,
    PERSON,
    Point,
    answerable,
    as_it_stands,
    counts,
    failures,
    gave_up,
    open_blockers,
    standing,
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


def test_the_points_in_one_line_count_the_minor_ones_apart_and_never_as_open():
    important = [
        Point(id=0, text="x", **IMPORTANT, answer="fixed", closed=True),
        Point(id=1, text="x", **IMPORTANT, answer="limit"),
    ]
    minor = [Point(id=i, text="x") for i in range(2, 6)]
    assert counts([*important, *minor]) == (
        "2 important points: 1 fixed and confirmed, 1 kept as a limitation; "
        "4 minor ones in the appendix"
    )
    assert counts(minor[:1]) == "1 minor one in the appendix"
    assert counts([]) == ""


def test_a_review_that_failed_twice_in_a_row_is_given_up():
    assert not gave_up(failures(["failed", "done", "failed"]))
    assert gave_up(failures(["done", "failed", "failed"]))


@pytest.mark.parametrize(
    ("ends", "changed", "state"),
    [
        ([], False, None),
        (["failed"], False, "failed"),
        (["failed", "failed"], False, "unavailable"),
        (["unavailable"], True, "unavailable"),  # an older record
        (["done", "failed", "failed"], False, "done"),  # it still reads what it read
        (["done"], True, "stale"),
        (["done", "failed"], True, "stale"),  # one failure does not hide the change
        (["done", "failed", "failed"], True, "unavailable"),
        (["failed", "failed", "not_independent"], True, "stale"),
    ],
)
def test_how_a_review_stands_after_a_change_and_failed_attempts(ends, changed, state):
    assert standing(ends, changed) == state


def test_what_travels_is_one_rule_and_a_heavier_point_takes_no_answer_to_the_lighter():
    point = Point(id=0, text="x", important=True)
    travels = {(a, c): replace(point, answer=a, closed=c).travels
               for a in (None, "fixed", "disagree", "limit") for c in (None, False, True)}
    assert [k for k, goes in travels.items() if not goes] == [
        (None, True), ("fixed", True), ("disagree", True)]  # fmt: skip
    now = {"where": "", "text": "y", "harm": "", "evidence": [], "important": True, "rule": "r",
           "clear_when": "c"}  # fmt: skip
    word = {"0": {"closed": False, "why": "y", "answer": None, "reason": "", "now": now}}
    meanwhile = (0, {"answer": "fixed", "reason": "said while it read"})
    (heavier,) = as_it_stands([point], [({}, [meanwhile]), (word, [])])
    assert heavier.stops and heavier.answer is None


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
