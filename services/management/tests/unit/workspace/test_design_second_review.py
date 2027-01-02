"""A plan is reviewed whole once. A live design was reviewed six times, each time by a reader who
had not seen the notes before, and came back to the plan it had."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace as N

import pytest
from logos_agent.ports import Refused
from logos_data.review import PERSON, answerable
from logos_design.critique import (
    answer_problems,
    critique_problems,
    points,
    resolve,
)
from logos_design.model import Critique, CritiqueItem

from management.workspace.design import critic, routes, service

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

    async def rests(*_):
        return {"person_said": [{"text": "Held 77 days."}]}

    class Reads:
        def __init__(self, *_):
            pass

        async def __aenter__(self):
            return None

        async def __aexit__(self, *_):
            return None

    monkeypatch.setattr(critic, "Runtime", Runtime)
    monkeypatch.setattr(critic, "critic_of", reviewer)
    monkeypatch.setattr(critic.guidance, "for_review", reviewed)
    monkeypatch.setattr(critic.reviews, "ran", ran)
    monkeypatch.setattr(critic.settled, "points", nothing)
    monkeypatch.setattr(critic, "rests_on", rests)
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
    assert "Held 77 days." in seen["text"]  # what the lock rests on goes with the plan
    assert found["checks"]["critic:a"]["closed"]
    (item,) = found["items"]
    assert item["rule"] == "time_order" and "read late" in item["text"]
    # a number of an earlier point is still not the Protocol's
    assert "not in the Protocol: 4242" in item["text"]
    CritiqueItem.model_validate(item)


def test_a_doubt_is_not_lost_for_how_it_names_its_source(monkeypatch):
    """Of 994 points written in 74 bench runs 83 were refused for a name they cited, and 19 of
    them never came back: one said that the sealed rows were not independent."""
    monkeypatch.setattr(critic, "protocol_text", lambda _p: '{"finding-1": "x"}')
    accept = critic._accept(N(dry_run=None), "", [], [])
    said = {"where": "sealed rows", "text": "One substance is on both sides.", "harm": "Too sure.",
            "rule": None, "important": True}  # fmt: skip
    for cited, kept in (
        (["Protocol data.sealed"], "Protocol data.sealed"),
        (["Protocol.estimand.claim"], "Protocol.estimand.claim"),
        (["settled: critic:0b95:2"], "settled: critic:0b95:2"),
        (["estimand.unit", "nowhere[2]"], "estimand.unit"),  # what is not there is not kept
        (["finding-1"], "finding-1"),
    ):
        assert accept(said | {"evidence": cited})["ref"] == kept
    with pytest.raises(Refused, match="nowhere"):
        accept(said | {"evidence": ["nowhere[2]", "Protocol"]})


def test_answering_a_point_starts_no_review_only_a_changed_plan_does(monkeypatch):
    """Run 1227-111646-1bcd: seven reviews, three of them of a plan already read, each after the
    assistant had answered the points of the one before."""
    path = Path(__file__).parents[2] / "fixtures/real_runs/reviewed_again.json"
    asked = [r["payload"]["work"] for r in json.loads(path.read_text("utf-8"))["records"]
             if r["kind"] == "final_review.started"]  # fmt: skip
    answered = CritiqueItem.model_validate(RAW[0] | {"resolution": "fixed", "reason": "Done."})
    design = N(object_id="d", read=None, critic=None, rounds=[])
    read, checks = [], {}

    async def run(*_args, work, **_more):
        read.append(work)
        design.read = {"main_sha256": work, "seq": len(read), "checks_read": dict(checks)}
        design.critic = design.read
        return {"items": [], "independent": True, "model": "other"}

    async def same(*_args, **_kwargs):
        return design

    class Writes:
        def __init__(self, *_):
            pass

        async def __aenter__(self):
            return N(get=same)

        async def __aexit__(self, *_):
            return None

    monkeypatch.setattr(routes.reviewed, "reading", lambda p: {
        "main_sha256": p.work, "main": {}, "checks_read": dict(checks)})  # fmt: skip
    monkeypatch.setattr(routes.reviews, "run", run)
    monkeypatch.setattr(routes, "study_writes", Writes)
    monkeypatch.setattr(routes, "append_record", same)
    monkeypatch.setattr(routes, "_design", same)
    monkeypatch.setattr(routes, "_ensure_editable", lambda _d: None)
    for work in asked:
        made = N(protocol=N(work=work, critique=Critique(plan_hash="p", by_point=True,
                                                         items=[answered])))  # fmt: skip
        asyncio.run(routes.critique_design(None, N(id="w"), design, made, None, "code"))
    print("asked", len(asked), "read", len(read))
    assert len(asked) == 7 and read == list(dict.fromkeys(asked))
    # another check beside the same main number is read, once
    checks["Only the rows where price <= 50000"] = {"restrict": {"column": "price"}}
    for _ in range(2):
        asyncio.run(routes.critique_design(None, N(id="w"), design, made, None, "code"))
    assert len(read) == len(set(asked)) + 1


def test_what_the_plan_computes_beside_never_takes_the_place_of_the_reviewers_word():
    """The payload of a second reading as ``critique_design`` writes it, read back."""
    plan = {"main": {}, "main_sha256": "m", "beside": {}, "checks_read": {"without pairs": True}}

    def row(seq, kind, **payload):
        return N(object_id="d", version=1, object_kind=service.KIND if kind is None else "x",
                 kind=kind, seq=seq, created_at=None, payload=payload)  # fmt: skip

    first = row(1, service.CRITIQUE, independent=True, items=RAW[:1], **plan)
    again = {"independent": True, "items": [], "checks": {"critic:a": _word(True)}}
    design = service.Design.__new__(service.Design)
    design.critic = design.read = {**first.payload, "seq": 1}
    design.rounds, design.promised = [], None
    service._reread(design, row(2, service.VERIFIED, **again, **plan))
    _, answers = service.reviewed_items(design)
    assert answers["critic:a"]["closed"] and design.read["checks_read"] == plan["checks_read"]
