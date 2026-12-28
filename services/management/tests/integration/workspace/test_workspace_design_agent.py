"""Design phase progress exposed by the Workspace API."""

import asyncio
import json
from types import SimpleNamespace
from uuid import UUID

import pytest
from agents.testing import assistant_message, function_call
from logos_agent import Refused
from logos_data.objects import PhaseEntered
from logos_data.record import MemoryRecord
from logos_design.check import plan_hash
from logos_design.critique import PROMISE, checklist, resolve
from logos_design.lifecycle import lock_hash

from management.workspace import objects, turns
from management.workspace.design import decision, initiative, researcher, service, toolkit
from management.workspace.design.run import design_jobs
from management.workspace.models import AgentSession, Workspace
from management.workspace.phases import going_on
from management.workspace.record import CORE, append_record, study_reads, study_writes
from tests.integration.workspace.helpers import (
    agent_session,
    phases_url,
    records,
    settle,
    study,
    turn,
    workspace,
)
from tests.integration.workspace.test_workspace_prepare import _approve, _finished, _say


async def _draft(harness, s, ws, **question):
    workspace_id = UUID(ws["id"])
    user_id = UUID(s.session["user"]["id"])
    async with study_writes(harness.app.state, workspace_id) as db:
        mine = await db.get(Workspace, workspace_id)
        # the rows live in another Workspace, as they always do
        rows = Workspace(project_id=mine.project_id, kind="data", name="Rows", created_by=user_id)
        db.add(rows)
        await db.flush()
        made = await objects.create_object(
            db, mine, object_kind=service.KIND,
            status="draft", actor_user_id=user_id, actor_kind="user",
            data={
                "title": "Bank plan", "created_by": str(user_id),
                "question": {"object_id": "Q1", "version": 1, "status": "approved",
                             "question_type": "compare_methods", "text": "Compare two methods.",
                             **question},
                "data_workspace_id": str(rows.id),
                "data": {
                    "handoff_schema_version": "1.2", "workspace_id": str(workspace_id),
                    "data_version_id": "dv", "clean_version_id": "cv", "clean_sha256": "0" * 64,
                    "rows": 800, "outcome": "y", "outcome_kind": "binary", "positive_class": "yes",
                    "columns": [{"name": "income"}, {"name": "y", "role": "outcome"}],
                    "readiness": "exploration", "published": True,
                },
            },
        )  # fmt: skip
        await append_record(
            db, workspace_id, kind="design.decided", object_id=made.object_id,
            object_kind=service.KIND, actor_kind="user", actor_user_id=user_id,
            payload={"decisions": {
                "level": "exploration", "primary_metric": "average_precision", "outcome": "y",
                "arms": ["imbalance:none", "imbalance:class_weight"], "sesoi": 0.02,
                "sesoi_basis": "practical", "sesoi_source": "A two-point gain changes the choice.",
            }},
        )  # fmt: skip
        return made.object_id


async def test_what_fits_is_kept_and_what_does_not_is_named(harness):
    """One bad field lost the whole call."""
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="design")
        design = await _draft(harness, s, ws)
        session = await agent_session(client, s, ws["id"])
        await _say(harness, client, s, ws, session, function_call(
            "design_decide", {"why_text": "It fits.", "fields": [
                {"field": "primary_metric", "value_json": '"roc_auc"'},
                {"field": "horizon", "value_json": '"soon"'},
                {"field": "statement", "value_json": '"I will conclude from the ROC AUC."'},
            ]}, call_id="many"))  # fmt: skip
        records_ = await records(harness, ws["id"])
        async with study_reads(harness.app.state, UUID(ws["id"])) as db:
            made = await service.design_of(db, UUID(ws["id"]), design)
    done = _finished(records_)["many"]
    assert done["status"] == "ran", done
    assert "not_set" in done["sent_text"] and "horizon takes" in done["sent_text"]
    assert made.decisions.primary_metric == "roc_auc"
    assert made.statement == "I will conclude from the ROC AUC."


async def test_decision_shows_impact_then_writes_after_approval(harness):
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="design")
        design = await _draft(harness, s, ws)
        session = await agent_session(client, s, ws["id"])
        await _say(harness, client, s, ws, session, function_call(
            "design_decide",
            {"design_id": design,
             "fields": [{"field": "population", "value_json": '"Eligible adults"'},
                        {"field": "primary_metric", "value_json": '"roc_auc"'},
                        {"field": "sesoi", "value_json": "0.02"}],
             "why_text": "This cohort is the hypothesis population.", "refs": []},
            call_id="approve_design",
        ))  # fmt: skip
        before = await records(harness, ws["id"])
        (card,) = [r.payload for r in before if r.kind == "approval.requested"]
        assert card["preview"]["impact_preview"]["after"]["configurations"] > 0
        assert not any(r.kind == "design.decided" and r.actor_kind == "agent" for r in before)
        await _approve(harness, client, s, ws, session, "approve_design")
        after = await records(harness, ws["id"])
        async with study_reads(harness.app.state, UUID(ws["id"])) as db:
            made = await service.design_of(db, UUID(ws["id"]), design)
    by = {r.payload["field"]: r.payload["approved_by"] for r in after
          if r.kind == "design.decided" and r.actor_kind == "agent"}  # fmt: skip
    # the card showed the population alone: the rest of the call stays the assistant's
    assert by == {"population": s.session["user"]["id"], "primary_metric": None, "sesoi": None}
    assert made.accepted == ["population"] and "primary_metric" in made.alone
    assert made.decisions.population == "Eligible adults"
    assert _finished(after)["approve_design"]["status"] == "ran"


async def test_a_value_the_researcher_approved_is_not_asked_again_for_a_new_reason(harness):
    def decide(value, why, call_id):
        return function_call(
            "design_decide",
            {"design_id": design, "why_text": why, "refs": [],
             "fields": [{"field": "population", "value_json": value}]},
            call_id=call_id,
        )  # fmt: skip

    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="design")
        design = await _draft(harness, s, ws)
        session = await agent_session(client, s, ws["id"])
        await _say(harness, client, s, ws, session, decide('"Adults"', "The cohort.", "first"))
        await _approve(harness, client, s, ws, session, "first")
        await _say(
            harness, client, s, ws, session,
            decide('"Adults"', "Repeated rows are kept.", "again"),
            decide('"Adults over 40"', "Narrower.", "other"),
        )  # fmt: skip
        journal = await records(harness, ws["id"])
    asked = [r.payload["call_id"] for r in journal if r.kind == "approval.requested"]
    assert asked == ["first", "other"]  # another value is the researcher's to approve
    told = [r for r in journal if r.kind == "design.decided" and r.actor_kind == "agent"][-1]
    assert told.payload["why"] == "Repeated rows are kept."
    assert told.payload["approved_by"] is None


async def test_received_starts_the_unbound_assistant(harness):
    async with harness.client() as client:
        s = await study(harness, client, steps=[[assistant_message("Question inputs received.")]])
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="design")
        session = await agent_session(client, s, ws["id"])
        app_state = harness.app.state
        initiative.received(app_state, UUID(ws["id"]), UUID(s.session["user"]["id"]))
        for task in tuple(app_state.design_initiative_tasks.values()):
            await task
        await settle(harness)
        found = await records(harness, ws["id"])
    (start,) = [r.payload for r in found if r.kind == "design.turn_asked"]
    assert start["session_id"] == session["id"]
    assert any(r.kind == "turn.finished" for r in found)


async def test_a_drafted_statement_alone_makes_no_plan_ready_to_lock(harness):
    """The screen asked for a lock the gate refuses: only the last event was read."""
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="design")
        design = await _draft(harness, s, ws)
        workspace_id = UUID(ws["id"])
        async with study_writes(harness.app.state, workspace_id) as db:
            await append_record(
                db, workspace_id, kind="design.statement", actor_kind="agent", actor_user_id=None,
                object_id=design, object_kind=service.KIND, 
                payload={"summary": "Drafted.", "statement": "Video sells for more."},
            )  # fmt: skip
        async with study_writes(harness.app.state, workspace_id) as db:
            assert await initiative.stands(None, db, await db.get(Workspace, workspace_id)) is None


async def test_a_method_choice_runs_at_once_and_is_recorded_as_the_assistants(harness):
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="design")
        design = await _draft(harness, s, ws)
        session = await agent_session(client, s, ws["id"])
        await _say(harness, client, s, ws, session, function_call(
            "design_decide",
            {"design_id": design,
             "fields": [{"field": "primary_metric", "value_json": '"roc_auc"'}],
             "why_text": "Both classes matter.", "refs": []},
            call_id="metric",
        ))  # fmt: skip
        journal = await records(harness, ws["id"])
        assert _finished(journal)["metric"]["status"] == "ran", _finished(journal)["metric"]
        assert not any(r.kind == "approval.requested" for r in journal)
        (event,) = [r for r in journal if r.kind == "design.decided" and r.actor_kind == "agent"]
        assert event.payload["approved_by"] is None
        async with study_writes(harness.app.state, UUID(ws["id"])) as db:
            made = service.filled(await service.design_of(db, UUID(ws["id"]), design))
        choice = next(c for c in made.protocol.choices if c.field == "primary_metric")
        assert (choice.value, choice.set_by) == ("roc_auc", "agent")
        page = (await client.get(f"{s.base}/{ws['id']}/design/designs/{design}")).json()["data"]
        (chosen,) = [sec for sec in page["brief"]["sections"] if sec["id"] == "chosen"]
        assert ["What is measured", "roc auc", "no", "Both classes matter."] in (
            chosen["blocks"][0]["rows"]
        )


async def test_a_move_made_alone_keeps_what_it_left_open(harness):
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="design")
        design = await _draft(harness, s, ws)
        await _in_decision(harness, s, ws)
        session = await agent_session(client, s, ws["id"])
        url = phases_url(f"{s.base}/{ws['id']}/design")
        phases = (await client.get(url)).json()["data"]["phases"]
        (left,) = [p for p in phases if p["current"]]
        why = "The spread of the outcome is not known yet."
        reasons = [{"key": c["key"], "why": why} for c in left["exit"]
                   if c["minimum"] and not c["met"]]  # fmt: skip
        await _say(harness, client, s, ws, session, function_call(
            "design_decide",
            {"design_id": design, "fields": [{"field": "sesoi_basis", "value_json": '"practical"'}],
             "why_text": "It is what a user would notice.", "refs": []},
            call_id="basis",
        ), function_call(
            "propose_phase_change",
            {"to": "robustness", "summary": "The rule is written.", "open_reasons": reasons},
            call_id="on",
        ))  # fmt: skip
        journal = await records(harness, ws["id"])
        now = (await client.get(url)).json()["data"]
    assert _finished(journal)["on"]["status"] == "ran", _finished(journal)["on"]
    assert not any(r.kind == "approval.requested" for r in journal)
    assert now["current"] == "robustness"
    assert now["limitations"], left["exit"]


async def _in_decision(harness, s, ws):
    phase_record = MemoryRecord()
    phase_record.append(
        PhaseEntered(
            plan="design",
            number=1,
            by="tester",
            phase="decision",
            from_phase="analysis",
        )
    )
    async with study_writes(harness.app.state, UUID(ws["id"])) as db:
        await append_record(
            db, UUID(ws["id"]), kind="design.phase", payload={CORE: phase_record.lines[0]},
            actor_kind="user", actor_user_id=UUID(s.session["user"]["id"]),
        )  # fmt: skip


async def test_a_margin_the_assistant_sets_is_its_own_and_says_it_is_not_the_questions(harness):
    """margin-doubled-at-lock: the question set 0.015 and the assistant proposes 0.03."""
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="design")
        design = await _draft(harness, s, ws, hypothesis={"asked": {"sesoi": 0.015}})
        session = await agent_session(client, s, ws["id"])
        await _in_decision(harness, s, ws)
        await _say(
            harness, client, s, ws, session,
            function_call("design_decide", {"fields": [{"field": "sesoi", "value_json": "0.03"}],
                          "why_text": "Two points change the choice."}, call_id="margin"),
        )  # fmt: skip
        await _approve(harness, client, s, ws, session, "margin")
        done = _finished(await records(harness, ws["id"]))["margin"]
        assert done["status"] == "ran", done
        # the researcher approved the new size: the assistant is not told to undo it
        assert "The question set 0.015" not in str(s.model.last_call.input)
        async with study_writes(harness.app.state, UUID(ws["id"])) as db:
            made = service.filled(await service.design_of(db, UUID(ws["id"]), design))
        choice = next(c for c in made.protocol.choices if c.field == "sesoi")
        assert (choice.value, choice.set_by) == (0.03, "agent_accepted")
        assert "Entered by the researcher" not in choice.why


async def _level_is_settled(harness, ws, design) -> bool:
    async with study_writes(harness.app.state, UUID(ws["id"])) as db:
        made = await service.design_of(db, UUID(ws["id"]), design)
    (item,) = [i for i in checklist(service.filled(made).protocol) if i.id == PROMISE]
    (item,) = resolve([item], service.reviewed_items(made)[1])
    return item.resolution == "limit"


async def test_a_level_approved_on_its_card_is_settled_and_a_bad_question_says_why(harness):
    """A live newcomer's plan locked itself: a question refused for its options said only that
    nobody answered, and the same change approved on a card still stood as a fault."""
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="design")
        asked = {"level": "confirmatory", "confirm_on": "unseen rows"}
        design = await _draft(harness, s, ws, hypothesis={"asked": asked})
        session = await agent_session(client, s, ws["id"])
        await _in_decision(harness, s, ws)
        await _say(harness, client, s, ws, session, function_call("ask_researcher", {
            "stop": "sesoi", "subject": design, "kind": "value", "question": "Which one?",
            "context": {"seen": "Two groups are compared."},
            "options": [
                {"label": "3 points", "consequence": "Act on it.", "recommended": True},
                {"label": "5 points", "consequence": "Later.", "recommended": False},
            ],
        }, call_id="bad"))  # fmt: skip
        told = _finished(await records(harness, ws["id"]))["bad"]
        await design_jobs(harness.app.state).settle()  # the tests share one connection
        assert "reads_as amount" in told["refusal"]
        async with study_writes(harness.app.state, UUID(ws["id"])) as db:
            made = await service.design_of(db, UUID(ws["id"]), design)
            decisions = made.decisions.model_dump(mode="json") | {"level": "confirmation"}
            await append_record(
                db, UUID(ws["id"]), kind="design.decided", object_id=design,
                object_kind=service.KIND, actor_kind="user", payload={"decisions": decisions},
                actor_user_id=UUID(s.session["user"]["id"]),
            )  # fmt: skip
        await _say(harness, client, s, ws, session, function_call("design_decide", {
            "design_id": design, "fields": [{"field": "level", "value_json": '"exploration"'}],
            "why_text": "They want a first answer.", "refs": [],
        }, call_id="card"))  # fmt: skip
        await _approve(harness, client, s, ws, session, "card")
        assert await _level_is_settled(harness, ws, design)


async def test_researcher_supplies_sesoi_through_a_named_stop(harness):
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="design")
        design = await _draft(harness, s, ws)
        session = await agent_session(client, s, ws["id"])
        await _in_decision(harness, s, ws)
        payload = {
            "stop": "sesoi",
            "subject": design,
            "question": "What gain matters?",
            "kind": "value",
            "context": {"seen": "Two methods will be compared."},
            "options": [
                {
                    "label": "3 points",
                    "consequence": "Enough to act on.",
                    "recommended": True,
                    "reads_as": "amount",
                    "amount": 0.03,
                },
                {
                    "label": "5 points",
                    "reads_as": "amount",
                    "amount": 0.05,
                    "consequence": "Fewer gains count.",
                    "recommended": False,
                },
            ],
        }
        await _say(
            harness,
            client,
            s,
            ws,
            session,
            function_call("ask_researcher", payload, call_id="ask_sesoi"),
        )
        response = await client.post(
            f"{s.base}/{ws['id']}/sessions/{session['id']}/approvals",
            json={"decisions": [{"call_id": "ask_sesoi", "approve": True, "response": "choose",
                                "answer": "3 points"}]},
            headers=s.headers,
        )  # fmt: skip
        assert response.status_code == 202, response.text
        await settle(harness)
        journal = await records(harness, ws["id"])
    answers = [r for r in journal if r.kind == "design.researcher_answered"]
    finished = _finished(journal)
    assert len(answers) == 1, {
        key: {field: val.get(field) for field in ("status", "reason", "refusal", "error")}
        for key, val in finished.items()
    }
    (event,) = answers
    assert event.actor_kind == "user"
    cards = {r.payload["call_id"]: r.payload for r in journal if r.kind == "approval.requested"}
    assert cards.keys() == {"ask_sesoi"}
    assert cards["ask_sesoi"]["arguments"]["stop"] == "sesoi"


async def test_a_card_for_a_confirmation_the_data_cannot_give_says_so_and_does_not_push_it(
    harness,
):
    """With no row kept aside, the card recommended "a test on rows not used to find the idea"."""
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="design")
        design = await _draft(harness, s, ws)
        session = await agent_session(client, s, ws["id"])
        await _in_decision(harness, s, ws)
        async with study_writes(harness.app.state, UUID(ws["id"])) as db:
            made = await service.design_of(db, UUID(ws["id"]), design)
            data = made.data.model_copy(update={"sealed": None, "readiness": "analysis"})
            await append_record(
                db, UUID(ws["id"]), kind="design.refreshed", object_id=design,
                object_kind=service.KIND, actor_kind="system", actor_user_id=None,
                payload={"data": data.model_dump(mode="json")},
            )  # fmt: skip
            decisions = made.decisions.model_dump(mode="json") | {"level": "exploration"}
            await append_record(
                db, UUID(ws["id"]), kind="design.decided", object_id=design,
                object_kind=service.KIND, actor_kind="user", payload={"decisions": decisions},
                actor_user_id=UUID(s.session["user"]["id"]),
            )  # fmt: skip
        await _say(harness, client, s, ws, session, function_call("design_decide", {
            "design_id": design, "fields": [{"field": "level", "value_json": '"confirmation"'}],
            "why_text": "asked", "refs": [],
        }, call_id="up"))  # fmt: skip
        (asked,) = [r for r in await records(harness, ws["id"]) if r.kind == "approval.requested"]
    card = asked.payload["preview"]["card"]
    assert card["recommended"] == "decline"
    (change,) = card["changes"]
    assert change["to"].startswith("A lead, not a proof") and "No unseen rows exist" in change["to"]


async def test_an_amount_read_from_free_words_stays_the_assistants_reading(harness):
    """The number the assistant read from an answer was saved as the researcher's."""
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="design")
        words = "khoảng một phần mười điểm"
        design = await _draft(harness, s, ws, hypothesis={"asked": {"level": "exploratory"}})
        await _size_is_open(harness, s, ws, design)
        session = await agent_session(client, s, ws["id"])
        await _in_decision(harness, s, ws)
        question = "Tăng bao nhiêu thì đáng?"
        await _say(
            harness, client, s, ws, session,
            function_call("ask_researcher", {
                "stop": "sesoi", "subject": design, "kind": "value", "question": question,
                "context": {"seen": "Điểm trên thang 10."},
                "options": [
                    {"label": "0,1 điểm", "consequence": "Đáng.", "recommended": True,
                     "reads_as": "amount", "amount": 0.1},
                    {"label": "0,5 điểm", "consequence": "Ít khi đạt.", "recommended": False,
                     "reads_as": "amount", "amount": 0.5},
                ],
            }, call_id="size"),
        )  # fmt: skip
        response = await client.post(
            f"{s.base}/{ws['id']}/sessions/{session['id']}/approvals",
            json={"decisions": [{"call_id": "size", "approve": True, "response": "answer",
                                "answer": words}]},
            headers=s.headers,
        )  # fmt: skip
        assert response.status_code == 202, response.text
        await settle(harness)

        def read(amount, call_id):
            return function_call("design_decide", {
                "design_id": design, "why_text": f"Their answer: {words}",
                "fields": [{"field": "sesoi", "value_json": amount}],
            }, call_id=call_id)  # fmt: skip

        old = {"question": question, "stop": "sesoi", "subject": design, "amount": 0.1}
        await _say(
            harness, client, s, ws, session,
            function_call("design_record_answer", old, call_id="old"),
            read("0.1", "first"), read("0.5", "second"),
        )  # fmt: skip
        journal = await records(harness, ws["id"])
        async with study_reads(harness.app.state, UUID(ws["id"])) as db:
            made = await service.design_of(db, UUID(ws["id"]), design)
    assert _finished(journal)["size"]["status"] == "ran"
    assert not [r for r in journal if r.kind == "design.researcher_answered"]
    # another amount from the same answer is put to them on a card
    assert made.decisions.sesoi == 0.1 and "sesoi" in made.alone and not made.accepted
    assert [r.payload["call_id"] for r in journal if r.kind == "approval.requested"][-1] == "second"


@pytest.mark.parametrize("own_words", [False, True])
async def test_a_person_who_said_to_wait_is_not_followed_by_a_turn_of_the_platform(
    harness, own_words
):
    """The plan is not ready to lock and the assistant ended its turn: without their word to
    wait, the platform would ask it to go on."""
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="design")
        await _draft(harness, s, ws)
        session = await agent_session(client, s, ws["id"])
        await _in_decision(harness, s, ws)
        question, label = "Do we go on without the ages?", "Đợi tôi hỏi lại"
        read = {"question": question, "reads_as": "wait"}
        after = [function_call("design_record_answer", read, call_id="read")] if own_words else []
        async with study_reads(harness.app.state, UUID(ws["id"])) as db:
            held = await service.designs_of(db, UUID(ws["id"]))
        assert not initiative._waits_for_the_lock(held)
        await _say(harness, client, s, ws, session, function_call("ask_researcher", {
            "question": question, "kind": "value",
            "context": {"seen": "A column is missing."},
            "options": [
                {"label": "Go on", "consequence": "A limitation.", "recommended": True},
                {"label": label, "consequence": "Nothing runs.", "recommended": False,
                 "reads_as": "wait"},
            ],
        }, call_id="card"), *after)  # fmt: skip
        s.model.extend([[assistant_message("I wait.")]] * 6)
        answer = {"response": "answer", "answer": "Khoan đã"} if own_words else {
            "response": "choose", "answer": label
        }  # fmt: skip
        response = await client.post(
            f"{s.base}/{ws['id']}/sessions/{session['id']}/approvals",
            json={"decisions": [{"call_id": "card", "approve": True, **answer}]},
            headers=s.headers,
        )  # fmt: skip
        assert response.status_code == 202, response.text
        await settle(harness)
        for task in tuple(getattr(harness.app.state, "design_initiative_tasks", {}).values()):
            await task
        await settle(harness)
        journal = await records(harness, ws["id"])
    (kept,) = [r for r in journal if r.kind == "design.researcher_answered"]
    assert (kept.payload["answer"], kept.payload["reads_as"]) == (answer["answer"], "wait")
    assert [r for r in journal if r.kind == initiative.ASKED and r.seq > kept.seq] == []


async def _size_is_open(harness, s, ws, design):
    async with study_writes(harness.app.state, UUID(ws["id"])) as db:
        made = await service.design_of(db, UUID(ws["id"]), design)
        no = {"sesoi": None, "sesoi_basis": None, "sesoi_source": None}
        await append_record(
            db, UUID(ws["id"]), kind="design.decided", object_id=design,
            object_kind=service.KIND, actor_kind="user",
            actor_user_id=UUID(s.session["user"]["id"]),
            payload={"decisions": made.decisions.model_dump(mode="json") | no},
        )  # fmt: skip


async def _rehearsal_fails(harness, workspace_id, user_id, design, by="user"):
    """One ``by`` started, on the plan as it stands."""
    async with study_writes(harness.app.state, workspace_id) as db:
        plan = service.filled(await service.design_of(db, workspace_id, design)).protocol
        code = plan.run_function_sha256
        await append_record(
            db, workspace_id, kind=service.DRY_RUN, actor_kind=by, actor_user_id=user_id,
            object_id=design, object_kind=service.KIND,
            payload={"dry_run": {"plan_hash": plan_hash(plan, code), "status": "failed",
                                 "rows": 800, "run_function_sha256": code}},
        )  # fmt: skip
    initiative.turn_ended(harness.app.state, workspace_id, user_id)
    await _quiet(harness)


async def _quiet(harness):
    for _ in range(4):
        for task in tuple(getattr(harness.app.state, "design_initiative_tasks", {}).values()):
            await task
        await settle(harness)


async def test_a_failed_rehearsal_waits_for_the_open_card_and_leaves_the_wait_standing(harness):
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="design")
        design = await _draft(harness, s, ws)
        at, user = UUID(ws["id"]), UUID(s.session["user"]["id"])
        session = await agent_session(client, s, ws["id"])

        async def card(status, state):
            async with study_writes(harness.app.state, at) as db:
                row = await db.get(AgentSession, UUID(session["id"]))
                row.status, row.run_state = status, state

        async def begun():
            return [r.payload["text"] for r in await records(harness, ws["id"])
                    if r.kind == "turn.started"]  # fmt: skip

        async with study_writes(harness.app.state, at) as db:
            await append_record(
                db, at, kind=service.SIZE_ANSWERED, actor_kind="user", actor_user_id=user,
                payload={"answer": "wait", "reads_as": "wait", "summary": "x"},
            )  # fmt: skip
        s.model.extend([[assistant_message("Done.")]] * 8)
        await card("waiting_approval", "{}")
        await _rehearsal_fails(harness, at, user, design)
        assert await begun() == []
        await card("idle", None)
        initiative.turn_ended(harness.app.state, at, user)
        await _quiet(harness)
        (mended,) = await begun()  # once, and no turn follows it: they said to wait
        assert mended.startswith(initiative.MEND)
        await turn(harness, client, s, ws["id"], session["id"], "What is a p value?")
        await _quiet(harness)
        assert len(await begun()) == 2


async def test_the_plan_shows_what_was_asked_for_and_is_not_answered_as_a_limit(harness):
    """The one who approves the plan did not see it."""
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="design")
        design = await _draft(harness, s, ws)
        async with study_writes(harness.app.state, UUID(ws["id"])) as db:
            await append_record(
                db, UUID(ws["id"]), kind="design.request", actor_kind="agent",
                actor_user_id=UUID(s.session["user"]["id"]),
                payload={"request_id": "r1", "what": "When was the income measured?"},
            )  # fmt: skip
        got = await client.get(f"{s.base}/{ws['id']}/design/designs/{design}")
    assert got.status_code == 200, got.text
    view = got.json()["data"]
    assert any(x.endswith("When was the income measured?") for x in view["limits"]), got.text
    assert "When was the income measured?" in str(view["brief"])


async def test_a_rehearsal_that_still_fails_after_two_repairs_is_asked_once_on_a_card(harness):
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="design")
        design = await _draft(harness, s, ws)
        at, user = UUID(ws["id"]), UUID(s.session["user"]["id"])
        session = await agent_session(client, s, ws["id"])
        s.model.extend([[assistant_message("Mended.")]] * 12)

        async def mends():
            return [r for r in await records(harness, ws["id"])
                    if r.kind == initiative.ASKED and r.payload.get("mends")]  # fmt: skip

        for _ in range(4):
            await _rehearsal_fails(harness, at, user, design, by="platform")
        # two repairs, then one turn to ask the person with options, and no more
        assert [bool(r.payload.get("stuck")) for r in await mends()] == [False, False, True]
        assert "with options they can tap" in str(s.model.last_call.input)
        async with study_reads(harness.app.state, at) as db:
            told = await initiative.stands(harness.app.state, db, await db.get(Workspace, at))
        assert told.on == "you" and "still fails after 2 repairs" in told.what
        await turn(harness, client, s, ws["id"], session["id"], "Try the simple one.")
        await _quiet(harness)
        assert len(await mends()) == 4  # they spoke: it goes on


async def test_the_platform_rehearses_a_ready_plan_and_asks_to_go_on_only_when_something_moved(
    harness, monkeypatch
):
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="design")
        design = await _draft(harness, s, ws)
        at, user = UUID(ws["id"]), UUID(s.session["user"]["id"])
        await agent_session(client, s, ws["id"])
        s.model.extend([[assistant_message("Nothing more to do.")]] * 8)

        async def held(kind):
            return [r for r in await records(harness, ws["id"]) if r.kind == kind]

        await initiative.entered(harness.app.state, at, user, "robustness")
        assert await held(service.DRY_RUN_STARTED) == []
        await initiative.entered(harness.app.state, at, user, "dry_run")
        (started,) = await held(service.DRY_RUN_STARTED)
        assert (started.actor_kind, started.object_id) == ("platform", design)

        async def none_to_rehearse(*_):
            return False

        monkeypatch.setattr(initiative, "_rehearse", none_to_rehearse)
        await design_jobs(harness.app.state).settle()
        await _quiet(harness)

        async def moved(reads_as):
            async with study_writes(harness.app.state, at) as db:
                await append_record(
                    db, at, kind=service.SIZE_ANSWERED, actor_kind="user", actor_user_id=user,
                    object_id=design, object_kind=service.KIND,
                    payload={"stop": "sesoi", "answer": "x", "reads_as": reads_as, "summary": "x"},
                )  # fmt: skip
            for _ in range(2):  # the second time nothing moved since the first
                initiative.turn_ended(harness.app.state, at, user)
                await _quiet(harness)
            return len(await held(initiative.ASKED))

        # the readings older studies hold are still read
        first = await moved("unknown")
        assert await moved("delegated") == first + 1


async def test_what_a_person_says_while_the_platform_works_is_taken_up_after_a_stop(
    harness, monkeypatch
):
    async with harness.client() as client:
        s = await study(harness, client, steps=[[assistant_message("Read.")]] * 8)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="design")
        design = await _draft(harness, s, ws)
        at, user = UUID(ws["id"]), UUID(s.session["user"]["id"])
        await agent_session(client, s, ws["id"])
        run = (await client.post(f"{s.base}/{ws['id']}/runs", json={"title": "R"},
                                 headers=s.headers)).json()["data"]  # fmt: skip
        begun, goes, real = asyncio.Event(), asyncio.Event(), initiative.follow

        async def slow(*args):
            begun.set()
            await goes.wait()
            return await real(*args)

        monkeypatch.setattr(initiative, "follow", slow)
        initiative.turn_ended(harness.app.state, at, user)
        await begun.wait()
        ended = await client.post(f"{s.base}/{ws['id']}/runs/{run['id']}/finish",
                                  json={"status": "stopped", "reason": "enough"},
                                  headers=s.headers)  # fmt: skip
        assert ended.status_code == 200, ended.text
        async with study_reads(harness.app.state) as db:
            seq = (await service.design_of(db, at, design)).last_seq
        said = await client.put(f"{s.base}/{ws['id']}/design/designs/{design}/statement",
                                json={"statement": "Income in euro.", "base_seq": seq},
                                headers=s.headers)  # fmt: skip
        assert said.status_code == 200, said.text
        goes.set()
        await _quiet(harness)
        await design_jobs(harness.app.state).settle()
        await _quiet(harness)
        rows = await records(harness, ws["id"])
        assert [r.kind for r in rows if r.kind == "run.started"] == ["run.started"] * 2
        assert [r for r in rows if r.kind == "turn.started"]


async def test_a_question_to_the_tutor_does_not_take_back_a_no(harness):
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="design")
        await _draft(harness, s, ws)
        at, user = UUID(ws["id"]), UUID(s.session["user"]["id"])
        asked = {"call_id": "c", "preview": {"card": {"key": "K"}}}
        async with study_writes(harness.app.state, at) as db:
            no = {"call_id": "c", "decision": "rejected"}
            for kind, body in (("approval.requested", asked), ("approval.decided", no)):
                await append_record(
                    db, at, kind=kind, payload=body, actor_kind="user", actor_user_id=user
                )
        s.model.extend([[assistant_message("Power is...")]] * 4)
        told = await client.post(
            f"{s.base}/{ws['id']}/ask", json={"text": "What is power?"}, headers=s.headers
        )
        assert told.status_code in (201, 202), told.text
        await _quiet(harness)
        async with study_reads(harness.app.state, at) as db:
            assert await decision.declined(db, at, {"key": "K"})


async def test_a_turn_a_person_stopped_is_not_started_again_by_the_platform(harness):
    """Bench run 1224-052002-a4a4: one second after each cancel, the platform began a new turn."""
    async with harness.client() as client:
        s = await study(
            harness, client,
            steps=[[function_call("slow", {"group": "a"}, call_id="s1")], [assistant_message("x")]],
        )  # fmt: skip
        kits = harness.app.state.workspace_toolkits
        kits["design"] = kits["data"]  # the tool that waits
        ws = await workspace(client, s, kind="design")
        await _draft(harness, s, ws)
        path = f"{s.base}/{ws['id']}/sessions/{(await agent_session(client, s, ws['id']))['id']}"
        await client.post(f"{path}/turns", json={"text": "go"}, headers=s.headers)
        await asyncio.wait_for(s.gate["started"].wait(), 5)
        s.gate["release"].set()
        stopped = await client.post(f"{path}/cancel", headers=s.headers)
        assert stopped.status_code == 200, stopped.text
        await settle(harness)
    kinds = [r.kind for r in await records(harness, ws["id"])]
    assert "turn.finished" in kinds and initiative.ASKED not in kinds


async def test_a_failed_rehearsal_closes_nothing_but_the_lock(harness):
    """A live study walked sixty times between two phases, its plan failed three rehearsals: no
    move, no question and no end of the turn was left to its assistant."""
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="design")
        design = await _draft(harness, s, ws)
        workspace_id = UUID(ws["id"])
        entered = MemoryRecord()
        entered.append(PhaseEntered(plan="design", number=1, by="tester", phase="dry_run",
                                    from_phase="robustness"))  # fmt: skip
        async with study_writes(harness.app.state, workspace_id) as db:
            plan = service.filled(await service.design_of(db, workspace_id, design)).protocol
            code = plan.run_function_sha256
            failed = {"plan_hash": plan_hash(plan, code), "status": "failed", "rows": 800,
                      "run_function_sha256": code}  # fmt: skip
            for kind, body in (("design.phase", {CORE: entered.lines[0]}),
                               *[(service.DRY_RUN, {"dry_run": failed})] * 3):  # fmt: skip
                await append_record(
                    db, workspace_id, kind=kind, payload=body, actor_kind="platform",
                    actor_user_id=None, object_id=None if CORE in body else design,
                    object_kind=None if CORE in body else service.KIND,
                )  # fmt: skip
        session = await agent_session(client, s, ws["id"])
        await _say(
            harness, client, s, ws, session,
            function_call("propose_phase_change", {
                "to": "lock", "summary": "Three rehearsals failed.",
                "open_reasons": [{"key": "dry_run", "why": "the smote arm does not run"}],
            }, call_id="move"),
            function_call("design_decide", {"design_id": design, "why_text": "It fits.", "fields": [
                {"field": "primary_metric", "value_json": '"roc_auc"'},
                {"field": "missing_mechanism", "value_json": '"mar"', "why_text": "Seen by age."},
            ]}, call_id="both"),
            function_call("ask_researcher", {
                "question": "Was the income written down before the call?", "kind": "fact",
                "context": {"seen": "The file does not say when it was written."},
                "options": [
                    {"label": "Before the call", "consequence": "It stays in the comparison.",
                     "recommended": True},
                    {"label": "After the call", "consequence": "It is left out.",
                     "recommended": False},
                ],
            }, call_id="fact"),
        )  # fmt: skip
        journal = await records(harness, ws["id"])
        page = (await client.get(f"{s.base}/{ws['id']}/design/designs/{design}")).json()["data"]
    done = _finished(journal)
    for call in ("move", "both"):
        assert done[call]["status"] == "ran", done[call]
    assert [r.payload["call_id"] for r in journal if r.kind == "approval.requested"] == ["fact"]
    fields = {r.payload["field"]: r.payload["why"] for r in journal
              if r.kind == "design.decided" and r.actor_kind == "agent"}  # fmt: skip
    assert fields == {"primary_metric": "It fits.", "missing_mechanism": "Seen by age."}
    # the lock itself still waits for a rehearsal that passed, and for the independent review
    stops = {p["field"] for p in page["submit_blockers"]}
    assert {"dry_run", "critique"} <= stops


async def test_the_assistant_may_end_its_turn_and_say_what_stands_in_the_way():
    async def phase():
        return SimpleNamespace(key="dry_run")

    settle_ = going_on(phase, "lock")
    assert "that is a good place to stop" in await settle_()
    assert await settle_() is None


async def _waiting(client, s, ws) -> dict:
    response = await client.get(f"{s.base}/{ws['id']}/phases", headers=s.headers)
    assert response.status_code == 200, response.text
    return response.json()["data"]["waiting"]


async def test_a_change_of_the_question_is_put_to_the_person_once_on_a_card(harness):
    """Bench run 1224-140323-779a: nine draft answers "for you to decide" and never a card; one
    tap 46 minutes later unlocked the study."""

    def answer(call_id):
        return function_call("answer_review", {"on": design, "answers": [
            {"point": PROMISE, "answer": "disagree", "reason": "The rows are too few."},
        ]}, call_id=call_id)  # fmt: skip

    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="design")
        design = await _draft(
            harness, s, ws, hypothesis={"asked": {"sesoi": 0.015, "outcome": "y"}}
        )
        session = await agent_session(client, s, ws["id"])
        await _in_decision(harness, s, ws)
        await _say(harness, client, s, ws, session, answer("first"))
        (card,) = [r.payload for r in await records(harness, ws["id"])
                   if r.kind == "approval.requested"]  # fmt: skip
        asked = card["preview"]["card"]
        assert [(c["from"], c["to"]) for c in asked["changes"]] == [("0.015", "0.02")]
        assert asked["why"] == "The rows are too few." and asked["recommended"] == "approve"
        assert card["title"] == asked["title"]
        line = await _waiting(client, s, ws)
        assert line["on"] == "you" and card["title"] in line["line"]
        assert line["answer"][0]["call_id"] == "first"

        await client.post(
            f"{s.base}/{ws['id']}/sessions/{session['id']}/approvals",
            json={"decisions": [{"call_id": "first", "approve": False}]}, headers=s.headers,
        )  # fmt: skip
        await settle(harness)
        # the platform goes on by itself and the assistant tries again: told no, nobody is asked
        s.model.extend([[answer("again")], [assistant_message("done")]])
        await turns.start(
            harness.app.state, await _of(harness, ws), await _session(harness, session),
            UUID(s.session["user"]["id"]), "[platform] Go on.",
        )  # fmt: skip
        await settle(harness)
        found = await records(harness, ws["id"])
        assert len([r for r in found if r.kind == "approval.requested"]) == 1
        assert "declined this change" in _finished(found)["again"]["refusal"]
        # the person brings it up themselves: it may be asked again, and one tap settles it
        await _say(harness, client, s, ws, session, answer("third"))
        await _approve(harness, client, s, ws, session, "third")
        assert await _level_is_settled(harness, ws, design)
        assert (await _waiting(client, s, ws))["answer"][0]["by"] == "message"


async def _of(harness, ws) -> Workspace:
    async with study_reads(harness.app.state, UUID(ws["id"])) as db:
        return await db.get(Workspace, UUID(ws["id"]))


async def _session(harness, session) -> AgentSession:
    async with study_reads(harness.app.state, None) as db:
        return await db.get(AgentSession, UUID(session["id"]))


async def test_every_workspace_says_who_it_waits_for_and_what_answers_it(harness):
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        for kind in ("data", "question", "design", "execution"):
            line = await _waiting(client, s, await workspace(client, s, kind=kind))
            assert line["on"] == "you" and line["answer"], kind
            assert line["line"].startswith("Waiting for you: "), kind


async def _lock(harness, s, ws, design):
    workspace_id = UUID(ws["id"])
    async with study_writes(harness.app.state, workspace_id) as db:
        mine = await db.get(Workspace, workspace_id)
        plan = service.filled(await service.design_of(db, workspace_id, design)).protocol
        await objects.create_object(
            db, mine, object_kind=service.KIND, object_id=design, status="committed",
            actor_kind="user", actor_user_id=UUID(s.session["user"]["id"]),
            data={"protocol": plan.model_dump(mode="json"), "lock_hash": lock_hash(plan)},
        )  # fmt: skip
    return plan


@pytest.mark.parametrize("tool, arguments", [
    ("design_decide", {"fields": [{"field": "primary_metric", "value_json": '"roc_auc"'}],
                       "why_text": "Both classes matter.", "refs": []}),
    ("design_decide", {"fields": [{"field": "sesoi", "value_json": "0.02"}],
                       "why_text": "The team acts on two points."}),
    ("design_own_method", {"id": "forest", "kind": "model", "label": "Forest of trees",
                           "learns": True, "why_text": "It bends where a line cannot.",
                           "code": "", "columns": [], "refs": []}),
])  # fmt: skip
async def test_a_change_of_a_locked_plan_opens_a_new_version_and_says_so(harness, tool, arguments):
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="design")
        design = await _draft(harness, s, ws)
        plan = await _lock(harness, s, ws, design)
        session = await agent_session(client, s, ws["id"])
        call = function_call(tool, {"design_id": design, **arguments}, call_id="change")
        await _say(harness, client, s, ws, session, call)
        journal = await records(harness, ws["id"])
        ran = _finished(journal)["change"]
        assert ran["status"] == "ran", ran
        assert "opened version 3" in ran["sent_text"] and "Version 2 stays" in ran["sent_text"]
        page = (await client.get(f"{s.base}/{ws['id']}/design/designs/{design}")).json()["data"]
    assert page["status"] == "draft"
    assert [(v["version"], v["status"]) for v in page["versions"]] == [
        (1, "draft"), (2, "committed"), (3, "draft"),
    ]  # fmt: skip
    (opened,) = [r for r in journal if r.kind == "object.draft" and r.version == 3]
    assert "opened version 3" in opened.payload["summary"]
    (locked,) = [r for r in journal if r.kind == "object.committed"]
    assert locked.payload["data"]["lock_hash"] == lock_hash(plan)


async def test_an_accepted_change_of_a_locked_plan_opens_its_new_version_once(harness):
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s, kind="design")
        design, workspace_id = await _draft(harness, s, ws), UUID(ws["id"])
        await _lock(harness, s, ws, design)
        async with study_writes(harness.app.state, workspace_id) as db:
            mine, user = await db.get(Workspace, workspace_id), UUID(s.session["user"]["id"])
            made = await service.design_of(db, workspace_id, design)
            for said in ("Yes.", "Yes, once more."):
                item = SimpleNamespace(text="The plan reads another size.")
                await researcher.settle_change(db, mine, made, user, item, said)
            now = await service.design_of(db, workspace_id, design)
    assert [(v["version"], v["status"]) for v in now.versions] == [
        (1, "draft"), (2, "committed"), (3, "draft"),
    ]  # fmt: skip
    _, answers = service.reviewed_items(now)
    assert answers[PROMISE]["reason"] == "The researcher chose: Yes, once more."


ESTIMATE = "def estimate(rows, y, group, adjust_for):\n    return 0.0, 1.0, None\n"


async def test_a_method_leaves_the_plan_only_when_it_is_taken_out(harness):
    """Its code left empty deleted it."""
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s, kind="design")
        design = await _draft(harness, s, ws, question_type="compare_groups")
        context = SimpleNamespace(
            app_state=harness.app.state, workspace_id=UUID(ws["id"]), session_id=None,
            study_id=UUID(s.project["id"]), user_id=UUID(s.session["user"]["id"]),
            role="assistant", model="test",
        )  # fmt: skip
        write = {t.name: t.fn for t in toolkit.design_toolkit(context)}["design_own_method"]

        async def own(id, kind="estimator", label="Pairs", **more):
            told = await write(kind=kind, id=id, label=label, learns=False, why_text="It fits.",
                               refs=[], design_id=design, **more)  # fmt: skip
            async with study_reads(harness.app.state, UUID(ws["id"])) as db:
                made = await service.design_of(db, UUID(ws["id"]), design)
            return json.loads(told.data["design"]), {m.id: m for m in made.decisions.own_methods}

        with pytest.raises(Refused, match="Define estimate"):
            await own("pairs")
        await own("pairs", code=ESTIMATE, columns=["income"])
        _, held = await own("pairs", label="Matched pairs")
        assert (held["pairs"].label, held["pairs"].code) == ("Matched pairs", ESTIMATE)
        assert held["pairs"].columns == ["income"]
        _, held = await own("trimmed", code=ESTIMATE, beside=True)
        assert set(held) == {"pairs", "trimmed"}
        _, held = await own("blocks", code=ESTIMATE)
        assert set(held) == {"trimmed", "blocks"}
        with pytest.raises(Refused, match="no method pairs"):
            await own("pairs", remove=True)
        told, held = await own("trimmed", remove=True)
        assert told["removed"] == "own:trimmed" and set(held) == {"blocks"}
