"""A plan is reviewed whole once. A live design was reviewed six times, each time by a reader who
had not seen the notes before, and came back to the plan it had."""

import asyncio
from types import SimpleNamespace as N

import pytest
from logos_data.review import PERSON, answerable
from logos_design.critique import (
    accepted_limits,
    answer_problems,
    critique_problems,
    points,
    resolve,
)
from logos_design.model import Critique, CritiqueItem

from management.workspace.design import critic, service

RAW = [{"id": f"critic:{k}", "source": "critic", "ref": "SAP 12", "text": f"about {k}",
        "harm": "Too sure.", "verdict": "fix"} for k in "abc"]  # fmt: skip


def _said(answer, reason, by="the assistant") -> dict:
    return {"answer": answer, "reason": reason, "by": by}


def _word(closed, answer=None, reason="", **more) -> dict:
    return {"closed": closed, "why": "Seen.", "answer": answer, "reason": reason, **more}


def _plan(*rounds, items=RAW) -> Critique:
    """The review as the plan carries it: each reading's word, and the answers given since."""
    design = service.Design.__new__(service.Design)
    design.critic, design.rounds, design.promised = {"items": items}, [], None
    for checks, answers in rounds:
        design.rounds.append((service._checks(design, checks), answers))
    found, answers = service.reviewed_items(design)
    return Critique(plan_hash="p", by_point=True, items=resolve(found, answers))


def test_a_point_nobody_closed_goes_with_the_plan_with_its_answer():
    given = [("critic:a", _said("fixed", "Added.")), ("critic:b", _said("disagree", "5% errors."))]
    told = accepted_limits(_plan(({}, given)))
    assert "nobody checked it again" in told[0] and "disagrees: 5% errors" in told[1]
    assert "about c (no answer)" in told[2]
    found = _plan(({}, given), ({
        "critic:a": _word(True, "fixed", "Added."),
        "critic:b": _word(False, "fixed", "Other."),  # the answer changed while it read
        "critic:c": _word(False),
    }, []))  # fmt: skip
    assert [p.closed for p in points(found)] == [True, None, False]
    assert len(accepted_limits(found)) == 2


def test_an_older_record_and_an_older_locked_plan_are_still_read():
    given = [("critic:a", _said("fixed", "Added.")), ("critic:c", _said("fixed", "Done."))]
    found = _plan(({}, given), ({
        "critic:a": {"resolved": True, "why": "Yes."}, "critic:b": {"resolved": None},
        "critic:c": {"resolved": False, "why": "No."},
    }, []))  # fmt: skip
    assert [p.closed for p in points(found)] == [True, None, False]
    # a plan locked before kept a fix only once the reviewer had confirmed it, but for one that
    # blocked: it could be locked with a repair nobody had read
    item = CritiqueItem.model_validate(RAW[0] | {"resolution": "answered", "reason": "Shown."})
    old = [item, item.model_copy(update={"blocking": True, "resolution": "fixed"})]
    settled, repaired = points(Critique(plan_hash="p", items=old))
    assert settled.closed and settled.answer == "disagree"
    assert repaired.closed is None and not repaired.stops


def test_a_point_said_again_takes_all_the_reviewer_says_now_and_its_old_answer_falls():
    minor = [RAW[0] | {"verdict": "limit"}]
    now = {"where": "income", "text": "It leaks.", "harm": "Too good.", "evidence": ["L2"],
           "important": True, "rule": "no_leaking_columns", "clear_when": ""}  # fmt: skip
    first = ({}, [("critic:a", _said("limit", "Fine."))])
    # an answer given to the lighter point while the reviewer read falls too
    again = ({"critic:a": _word(False, "disagree", "Before.", now=now)}, [])
    (item,) = _plan(first, again, items=minor).items
    assert (item.rule, item.verdict, item.ref) == ("no_leaking_columns", "fix", "L2")
    assert item.text == "It leaks." and item.resolution is None
    # said again without its rule, it still breaks it
    lighter = ({"critic:a": _word(False, now=now | {"rule": None, "important": False})}, [])
    assert _plan(first, again, lighter, items=minor).items[0].rule == "no_leaking_columns"


def test_who_may_answer_a_point_of_the_plan():
    theirs = ({}, [("critic:a", _said("fixed", "Done.", PERSON))])
    refused = points(_plan(theirs, ({"critic:a": _word(False, "fixed", "Done.")}, [])))
    with pytest.raises(ValueError, match="researcher"):
        answerable(refused, "critic:a", "fixed", by_agent=True)
    answerable(refused, "critic:a", "fixed", by_agent=False)
    closed = points(_plan(theirs, ({"critic:a": _word(True, "fixed", "Done.")}, [])))
    with pytest.raises(ValueError, match="no standing point"):
        answerable(closed, "critic:a", "fixed", by_agent=False)
    # an older point that names no rule does not clear by itself: its repair is said
    old = CritiqueItem.model_validate(RAW[0] | {"blocking": True})
    assert "answer `fixed`" in answer_problems(old, "limit")[0].message
    assert not answer_problems(old, "fixed")


def test_a_rule_code_finds_broken_stops_the_plan_whatever_is_answered():
    item = CritiqueItem(id="critic:a", source="critic", ref="L2", text="It leaks.", verdict="fix",
                        rule="no_leaking_columns", blocking=True, resolution="fixed")  # fmt: skip
    broken = Critique(plan_hash="p", by_point=True, items=[item])
    (stop,) = critique_problems(broken, required=False)
    assert stop.blocking and stop.field == "critic:a"
    mended = item.model_copy(update={"blocking": False})
    found = Critique(plan_hash="p", by_point=True, items=[mended])
    assert critique_problems(found, required=False) == []


def test_a_change_of_the_main_number_goes_to_the_critic_which_can_still_stop_it(monkeypatch):
    seen = {}

    class Runtime:
        def __init__(self, **given):
            seen["instructions"] = given["instructions"]
            self.note, self.close = given["tools"]

        async def run(self, text, turn_id):
            seen["text"] = text
            await self.close.fn("critic:a", "It is gone.")
            await self.note.fn(
                where="outcome", text="It leaks, by 4242.", harm="The score is too good.",
                evidence=["L3.1", "decisions.outcome"], level="important", rule="time_order",
            )  # fmt: skip
            return N(output="", status="completed", reason=None)

    async def reviewer(*_):
        return N(model=object(), name="other", why=None, settings=None)

    async def reviewed(_context, _workspace, _role, instructions):
        return N(instructions=instructions, turn_id=None, skills=[])

    async def ran(runtime, text, turn_id):
        await runtime.run(text, turn_id)
        return "done", ""

    async def nothing(*_):
        return []

    class Reads:
        def __init__(self, *_):
            pass

        async def __aenter__(self):
            return None

        async def __aexit__(self, *_):
            return None

    monkeypatch.setattr(critic, "Runtime", Runtime)
    monkeypatch.setattr(critic, "_critic", reviewer)
    monkeypatch.setattr(critic.guidance, "for_review", reviewed)
    monkeypatch.setattr(critic.reviews, "ran", ran)
    monkeypatch.setattr(critic.settled, "points", nothing)
    monkeypatch.setattr(critic, "study_reads", Reads)
    monkeypatch.setattr(critic, "protocol_text", lambda _p: "{}")
    monkeypatch.setattr(critic, "WorkspaceContext", lambda **given: N(**given))
    monkeypatch.setattr(critic, "StudyRecordPort", lambda _c: None)
    monkeypatch.setattr(critic, "budget_of", lambda _c: None)
    dry = N(leakage=[N(code="L3.1", status="fail", detail="read late")])
    protocol = N(question_type="compare_groups", dry_run=dry, matrix=[], analysis=None)
    standing = points(_plan(({}, [("critic:a", _said("limit", "none, 4242"))])))[:1]
    change = [{"part": "outcome", "before": "gpa", "now": "income"}]
    found = asyncio.run(
        critic.read(None, N(id="w", project_id="s"), "D", protocol, None, standing, change)
    )
    assert '"now": "income"' in seen["text"] and critic.CHANGED in seen["instructions"]
    assert found["checks"]["critic:a"]["closed"]
    (item,) = found["items"]
    assert item["rule"] == "time_order" and "read late" in item["text"]
    # a number of an earlier point is still not the Protocol's
    assert "not in the Protocol: 4242" in item["text"]
    CritiqueItem.model_validate(item)
