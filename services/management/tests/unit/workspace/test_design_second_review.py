"""A plan is reviewed whole once. A live design was reviewed six times, each time by a reader who
had not seen the notes before, and came back to the plan it had."""

import asyncio
from types import SimpleNamespace as N

from logos_design.critique import critique_problems, text_hash
from logos_design.model import Critique, CritiqueItem

from management.workspace.design import critic, service


def _note(id: str, blocking: bool = False) -> dict:
    return {"id": id, "ref": "SAP 12", "text": f"about {id}", "blocking": blocking}


def _design(**changes) -> N:
    given = {
        "critic": {"items": [_note("a"), _note("b"), _note("c", True)]},
        "answers": {},
        "verified": None,
    }
    return N(**{**given, **changes})


def test_a_point_the_reviewer_does_not_find_settled_is_a_limitation_unless_it_blocks():
    said = {
        "a": {"resolution": "fixed", "reason": "added"},
        "b": {"resolution": "answered", "reason": "the rehearsal shows 5% errors"},
        "c": {"resolution": "fixed", "reason": "done"},
    }
    alone = service.standing_answers(_design(answers=said), {})
    assert [alone[k]["resolution"] for k in "abc"] == ["limit", "limit", "fixed"]
    assert alone["b"]["reason"] == said["b"]["reason"]  # carried, with the answer beside it
    found = Critique(plan_hash="p", items=[
        CritiqueItem(source="critic", verdict="fix", resolution="fixed", **_note("c", True))
    ])  # fmt: skip
    (stop,) = critique_problems(found, required=False, checks={})
    assert stop.blocking and stop.field == "c"  # a word alone never lifts a level one point
    agreed = {k: {"resolved": True, "why": "it does"} for k in "abc"}
    assert service.standing_answers(_design(answers=said), agreed) == said
    assert critique_problems(found, required=False, checks=agreed) == []


def test_a_limitation_the_reviewer_finds_gone_is_settled_until_it_is_kept_again():
    gone = {"a": {"resolved": True, "why": "the plan now reads later rows"}}
    kept = {"resolution": "limit", "reason": "no later rows"}
    read = {"answers": {"a": text_hash(service.answer_text(kept))}}
    found = service.standing_answers(_design(answers={"a": kept}, verified=read), gone)
    assert found["a"]["resolution"] == "fixed"
    again = {**kept, "reason": "they are too few"}
    found = service.standing_answers(_design(answers={"a": again}, verified=read), gone)
    assert found["a"] == again


def test_a_change_of_the_main_number_goes_to_the_critic_which_can_still_stop_it(monkeypatch):
    seen = {}

    class Runtime:
        def __init__(self, **given):
            seen["instructions"] = given["instructions"]
            self.check, self.note = given["tools"]

        async def run(self, text, turn_id):
            seen["text"] = text
            await self.check.fn("a", True, "It is gone.")
            await self.note.fn(
                ref="L1", text="It leaks, by 4242.", verdict="fix", level_one="time_order"
            )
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
    late = N(code="L3.1", status="fail", detail="read late")
    dry = N(leakage=[late])
    protocol = N(question_type="compare_groups", dry_run=dry, matrix=[], analysis=None)
    item = {"id": "a", "text": "no later rows (4242)", "answer": "limit", "reason": "none"}
    change = [{"part": "outcome", "before": "gpa", "now": "income"}]
    found = asyncio.run(
        critic.verify_fixes(None, N(id="w", project_id="s"), "D", protocol, [item], None, change)
    )
    assert '"now": "income"' in seen["text"] and critic.CHANGED in seen["instructions"]
    assert found["checks"]["a"]["resolved"] and found["items"][0]["blocking"]
    # a number of an earlier note is still not the Protocol's
    assert "not in the Protocol: 4242" in found["items"][0]["text"]
