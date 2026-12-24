"""A second review of a design starts where the first ended. A live design was reviewed six times,
each time by a reader who had not seen the notes before, and came back to the plan it had."""

import asyncio
from types import SimpleNamespace as N

from management.workspace.design import critic, service


def _note(id: str, blocking: bool = False) -> dict:
    return {"id": id, "ref": "SAP 12", "text": f"about {id}", "blocking": blocking}


def _design(**changes) -> N:
    given = {
        "critic": {"plan_hash": "p1", "items": [_note("a"), _note("b"), _note("c", True)]},
        "answers": {"a": {"resolution": "limit", "reason": "no later rows"}},
        "verified": None,
    }
    return N(**{**given, **changes})


def test_an_answered_limitation_goes_on_and_a_level_one_note_still_waits():
    kept = [n["id"] for n in service.kept_notes(_design(), "p2")]
    assert kept == ["c", "a"]  # "b" got no answer: the next review judges it again
    assert [n["id"] for n in service.kept_notes(_design(), "p2", ["a", "c"])] == ["c"]
    claimed = _design(answers={"c": {"resolution": "fixed", "reason": "done"}})
    assert [n["id"] for n in service.kept_notes(claimed, "p2")] == ["c"]


def test_the_notes_of_every_earlier_review_are_told_with_their_answers():
    first = service.told_before(_design())
    assert [(n["id"], n["answer"], n["reason"]) for n in first][:2] == [
        ("a", "limit", "no later rows"),
        ("b", "none given", ""),
    ]
    later = _design(critic={"plan_hash": "p2", "items": [_note("d")], "told": first})
    assert [n["id"] for n in service.told_before(later)] == ["a", "b", "c", "d"]


def test_the_critic_reads_them_and_can_still_stop_the_plan(monkeypatch):
    seen = {}

    class Runtime:
        def __init__(self, **given):
            seen["instructions"] = given["instructions"]
            self.note, self.gone = given["tools"]

        async def run(self, text, turn_id):
            seen["text"] = text
            await self.note.fn(
                ref="L1", text="It leaks, by 4242.", verdict="fix", level_one="time_order"
            )
            await self.gone.fn("a")
            return N(output="", status="completed", failure=None)

    async def reviewer(*_):
        return N(model=object(), name="other", why=None, settings=None)

    async def reviewed(_context, _workspace, _role, instructions):
        return N(instructions=instructions, turn_id=None, skills=[])

    monkeypatch.setattr(critic, "Runtime", Runtime)
    monkeypatch.setattr(critic, "_critic", reviewer)
    monkeypatch.setattr(critic.guidance, "for_review", reviewed)
    monkeypatch.setattr(critic, "_finished", lambda _out: None)
    monkeypatch.setattr(critic, "protocol_text", lambda _p: "{}")
    monkeypatch.setattr(critic, "WorkspaceContext", lambda **given: N(**given))
    monkeypatch.setattr(critic, "StudyRecordPort", lambda _c: None)
    monkeypatch.setattr(critic, "budget_of", lambda _c: None)
    protocol = N(question_type="compare_groups", dry_run=None, matrix=[], analysis=None)
    told = service.told_before(_design())
    told[1]["text"] += " (4242)"  # an earlier review's number is still not the Protocol's
    workspace = N(id="w", project_id="s")
    found = asyncio.run(critic.run_critic(None, workspace, "D", protocol, None, told))
    assert "no later rows" in seen["text"] and critic.AGAIN in seen["instructions"]
    assert found["items"][0]["blocking"] and found["gone"] == ["a"]
    assert "not in the Protocol: 4242" in found["items"][0]["text"]


def test_an_answer_with_evidence_stands_only_once_the_reviewer_agrees():
    said = {"b": {"resolution": "answered", "reason": "the rehearsal shows 5% errors"}}
    alone = service.standing_answers(_design(answers=said))
    assert alone["b"] == {**said["b"], "resolution": "limit"}  # carried, with the answer beside it
    refused = {"plan_hash": "p1", "checks": {"b": {"resolved": False}}}
    assert service.standing_answers(_design(answers=said, verified=refused)) == alone
    agreed = {"plan_hash": "p1", "checks": {"b": {"resolved": True}}}
    assert service.standing_answers(_design(answers=said, verified=agreed)) == said
