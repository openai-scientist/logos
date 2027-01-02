import json

import pytest
from logos_agent import CellDisclosure
from logos_agent.ports import Refused, Withheld
from logos_data.review import Point, open_blockers, read_again

from management.core.errors import APIError
from management.workspace.review import _as_text, require_clear, reviewer_tools


def test_an_open_point_refuses_completion_naming_it_what_clears_it_and_the_way_on():
    rule = {"rule": "provenance", "clear_when": "the question serves the goal"}
    with pytest.raises(APIError) as refused:
        require_clear(open_blockers([Point(id=7, text="the unit is wrong", **rule)]))
    said = refused.value.message
    assert refused.value.code == "REVIEW_RECHECK_REQUIRED" and "answer_review" in said
    assert "#7 the unit is wrong (clears when: the question serves the goal)" in said
    require_clear(open_blockers([Point(id=7, text="x", **rule, answer="limit")]))


async def test_a_minor_point_found_to_break_a_rule_blocks_and_never_less_by_saying_it_again():
    """Said again with same_as, only its text was kept: the rule was dropped and nothing stopped."""
    said = {"where": "price", "harm": "read as measured", "evidence": ["run-1"]}
    kept = Point(id=0, text="odd", answer="limit", reason="known")
    checks: dict = {}
    point, _ = reviewer_tools([], checks, [kept], lambda note: note)
    await point.fn(text="nobody can trace it", level="important", rule="provenance",
                   clear_when="a run traces it", same_as="0", **said)  # fmt: skip
    (now,) = read_again([kept], checks)
    assert now.stops and now.answer is None  # the answer was to a lighter point
    assert (now.text, now.harm, now.evidence) == ("nobody can trace it", said["harm"], ["run-1"])

    checks = {}
    point, _ = reviewer_tools([], checks, [now], lambda note: note)
    await point.fn(text="less so", level="minor", same_as="0", **said)
    assert read_again([now], checks)[0].stops


async def test_a_point_said_to_repeat_one_that_does_not_stand_is_still_heard():
    """Runs of 2026-12-29: first reviews named a settled point, and the doubt was refused."""
    said = {"where": "interval", "text": "too narrow", "harm": "too sure", "evidence": ["x"]}
    notes: list = []
    (point, *_) = reviewer_tools(notes, {}, [], lambda note: note)
    await point.fn(level="important", same_as="settled-2", **said)
    assert [n["text"] for n in notes] == ["too narrow"]
    point, _ = reviewer_tools([], {}, [Point(id=0, text="odd")], lambda note: note)
    with pytest.raises(Refused, match="one of 0"):  # one that stands may be meant: it is named
        await point.fn(level="important", same_as="settled-2", **said)


def test_a_review_passes_the_disclosure_as_one_text_and_rows_stay_withheld():
    """Bench run 1221-104500-1072: the review of a finding was withheld as if it held rows, so the
    assistant could not read it, nor see it closed. A row beside it is still withheld."""
    review = {"review_id": "critique-1", "version": 1, "state": "done",
              "findings": [{"index": 0, "text": "The sealed rows hold no outcome.",
                            "critic_evidence": ["finding-1"], "status": "open"}]}  # fmt: skip
    check = CellDisclosure(min_cell=5).check
    with pytest.raises(Withheld):  # what the assistant met in that run
        check(review)
    shown = _as_text("review", review)
    passed = check(shown.data, allowed=frozenset(shown.words))
    assert json.loads(passed["review"]) == review
    rows = {"rows": [{"DateTime": "1/1/2017 0:00", "Temperature": 6.559}]}
    with pytest.raises(Withheld):
        check({**shown.data, **rows}, allowed=frozenset(shown.words))
