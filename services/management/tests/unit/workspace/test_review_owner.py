import json

import pytest
from logos_agent import CellDisclosure, Refused
from logos_agent.ports import Withheld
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


async def test_a_reviewer_reading_again_closes_a_point_or_says_more_of_the_same_one():
    """One doubt was counted two to four times: each reading made it anew."""
    notes, checks = [], {}
    standing = [Point(id=i, text="x", important=True) for i in ("1.1", "1.2", "1.3")]
    point, close = reviewer_tools(notes, checks, standing, lambda note: note)
    said = {"where": "the title", "harm": "read as a cause", "evidence": ["d1"],
            "level": "important"}  # fmt: skip
    await point.fn(text="it still says cause", same_as="1.1", **said)
    await close.fn("1.2", "the title now says goes with")
    with pytest.raises(Refused, match="1.9"):
        await point.fn(text="x", same_as="1.9", **said)
    with pytest.raises(Refused, match="harm"):
        await point.fn(text="x", **said | {"harm": " "})
    await point.fn(text="new", **said)
    assert [n["text"] for n in notes] == ["new"]
    assert [checks[i]["closed"] for i in ("1.1", "1.2", "1.3")] == [False, True, False]
    assert read_again(standing, checks)[0].text == "it still says cause"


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
