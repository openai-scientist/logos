"""Design phase progress exposed by the Workspace API."""

import json
from pathlib import Path
from uuid import UUID

import numpy as np
import pandas as pd
import pytest
from agents.testing import assistant_message, function_call
from logos_data.objects import PhaseEntered
from logos_data.record import MemoryRecord
from logos_design.critique import PROMISE, checklist, resolve
from logos_design.lifecycle import lock_hash

from management.workspace import objects, turns
from management.workspace.design import aggregates, decision, initiative, service, toolkit
from management.workspace.models import AgentSession, Workspace
from management.workspace.record import CORE, Actor, append_record, study_reads, study_writes
from management.workspace.statements import state
from tests.integration.workspace.helpers import (
    agent_session,
    records,
    settle,
    study,
    workspace,
)
from tests.integration.workspace.test_workspace_prepare import _approve, _finished, _say

ONLY_BESIDE = Path(__file__).parents[2] / "fixtures" / "real_runs" / "severity_only_beside.json"


async def _draft(harness, s, ws, data=None, decisions=None, **question):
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
                    "readiness": "exploration", "published": True, **(data or {}),
                },
            },
        )  # fmt: skip
        if decisions is False:  # nobody chose anything yet
            return made.object_id
        await append_record(
            db, workspace_id, kind="design.decided", object_id=made.object_id,
            object_kind=service.KIND, actor_kind="user", actor_user_id=user_id,
            payload={"decisions": decisions or {
                "level": "exploration", "primary_metric": "average_precision", "outcome": "y",
                "arms": ["imbalance:none", "imbalance:class_weight"], "sesoi": 0.02,
                "sesoi_basis": "practical", "sesoi_source": "A two-point gain changes the choice.",
            }},
        )  # fmt: skip
        return made.object_id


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


async def test_a_decision_says_back_what_only_a_side_comparison_holds(harness, monkeypatch):
    """Run 1227-111646-1bcd: sps was named by a side comparison alone, and the reply said that
    nothing was left out."""
    (kept,) = json.loads(ONLY_BESIDE.read_text(encoding="utf-8"))["records"]
    decisions = kept["payload"]["decisions"]
    checks = decisions.pop("rival_checks")
    rng, early = np.random.default_rng(1), np.arange(400) % 2 == 0
    rows = pd.DataFrame({
        "hospdead": rng.integers(0, 2, 400), "sps": rng.normal(25, 8, 400) + 8 * early,
        "early_palliative": np.where(early, "early", "usual"), "age": rng.normal(60, 10, 400),
        "sex": rng.choice(["f", "m"], 400), "dzgroup": rng.choice(["a", "b"], 400),
    })  # fmt: skip

    class Jobs:
        async def run(self, app_state, workspace_id, work, actor):
            return work(None)

    monkeypatch.setattr("management.workspace.data.jobs.jobs_of", lambda app_state: Jobs())
    monkeypatch.setattr(
        aggregates, "compute", lambda _, p, others: aggregates._compute(rows, rows, p)
    )
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="design")
        design = await _draft(
            harness, s, ws, decisions=decisions, question_type="compare_groups",
            data={"rows": 400, "outcome": "hospdead", "positive_class": "1",
                  "readiness": "confirmation", "columns": [{"name": c} for c in rows]},
        )  # fmt: skip
        session = await agent_session(client, s, ws["id"])
        await _in_decision(harness, s, ws)
        # what the person said of a column stands, and the assistant is told where it differs
        unsure = [{**v, "before": "unknown"} for v in decisions["variables"]]
        async with study_writes(harness.app.state, UUID(ws["id"])) as db:
            person = Actor("user", UUID(s.session["user"]["id"]))
            await state(db, UUID(ws["id"]), person, "sex", "timing", "before_groups",
                        because="It is on the admission form.")  # fmt: skip
            await state(db, UUID(ws["id"]), person, "age", "timing", "before_outcome")
        await _say(harness, client, s, ws, session, function_call("design_decide", {
            "design_id": design, "why_text": "Severity may explain it.", "refs": [],
            "fields": [{"field": "rival_checks", "value_json": json.dumps(checks)},
                       {"field": "variables", "value_json": json.dumps(unsure)}],
        }, call_id="beside"))  # fmt: skip
        ran = _finished(await records(harness, ws["id"]))["beside"]
    assert ran["status"] == "ran", ran
    said = json.loads(json.loads(ran["sent_text"])["design"])
    other = said["against_what_was_said"]
    assert "sex" in other and "on the admission form" in other and "age" not in other
    assert said["held_equal"] == ["age", "sex", "dzgroup"] and said["only_beside"] == ["sps"]
    assert "Only beside the main comparison: sps" in said["what_that_means"]
    most = said["most_unlike"][0]
    assert (most["column"], most["held"], most["timing"]) == ("sps", "beside", "open")


async def test_words_in_place_of_a_measure_leave_the_plan_its_own(harness, monkeypatch):
    """Runs 1228-173950-b34f and 1228-180236-f3a5: words written as the measure, while nothing
    could check them, stopped every rehearsal once Data had corrected the outcome."""
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="design")
        design = await _draft(harness, s, ws)
        session = await agent_session(client, s, ws["id"])
        await _in_decision(harness, s, ws)

        async def decide(call, value, *more):
            await _say(harness, client, s, ws, session, function_call("design_decide", {
                "design_id": design, "why_text": "It is what the question asks.", "refs": [],
                "fields": [{"field": "primary_metric", "value_json": json.dumps(value)}, *more],
            }, call_id=call))  # fmt: skip
            async with study_reads(harness.app.state, UUID(ws["id"])) as db:
                made = await service.design_of(db, UUID(ws["id"]), design)
            return _finished(await records(harness, ws["id"]))[call], made.decisions

        reason = {"field": "missing_reason", "value_json": '"Unknown."'}
        ran, kept = await decide("mixed", "how well it ranks, newspaper minus radio", reason)
        said = json.loads(json.loads(ran["sent_text"])["design"])["not_set"]["primary_metric"]
        assert "one of average_precision, roc_auc" in said
        assert (kept.primary_metric, kept.missing_reason) == ("average_precision", "Unknown.")
        ran, kept = await decide("alone", "how well it ranks")
        assert "roc_auc" in ran["refusal"] and kept.primary_metric == "average_precision"
        _, kept = await decide("right", "roc_auc")
        assert kept.primary_metric == "roc_auc"
        # no measure is offered for an outcome Data has not got right yet
        monkeypatch.setattr(toolkit, "offered_metrics", lambda *_: ([], {}))
        ran, _ = await decide("early", "mean_difference")
        assert "leave it out" in ran["refusal"]


async def test_a_statement_can_be_written_before_any_other_decision(harness):
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="design")
        design = await _draft(harness, s, ws, decisions=False)
        session = await agent_session(client, s, ws["id"])
        await _say(harness, client, s, ws, session, function_call("design_decide", {
            "design_id": design, "why_text": "", "refs": [],
            "fields": [{"field": "statement", "value_json": '"We will compare two methods."'}],
        }, call_id="words"))  # fmt: skip
        ran = _finished(await records(harness, ws["id"]))["words"]
    assert ran["status"] == "ran", ran
    assert "statement" in ran["sent_text"]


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


async def _quiet(harness):
    for _ in range(4):
        for task in tuple(getattr(harness.app.state, "design_initiative_tasks", {}).values()):
            await task
        await settle(harness)


@pytest.mark.parametrize(("again", "body"), [
    ("design.refreshed", {}), ("ask.resolved", {"question": "Use 250?", "answer": "No"}),
])  # fmt: skip
async def test_a_no_stands_through_the_tutor_until_the_question_changes_or_they_answer(
    harness, again, body
):
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="design")
        await _draft(harness, s, ws)
        at, user = UUID(ws["id"]), UUID(s.session["user"]["id"])
        asked = {"call_id": "c", "preview": {"card": {"key": "K"}}}
        async with study_writes(harness.app.state, at) as db:
            no = {"call_id": "c", "decision": "rejected"}
            for kind, said in (("approval.requested", asked), ("approval.decided", no)):
                await append_record(
                    db, at, kind=kind, payload=said, actor_kind="user", actor_user_id=user
                )
        s.model.extend([[assistant_message("Power is...")]] * 4)
        told = await client.post(
            f"{s.base}/{ws['id']}/ask", json={"text": "What is power?"}, headers=s.headers
        )
        assert told.status_code in (201, 202), told.text
        await _quiet(harness)
        async with study_reads(harness.app.state, at) as db:
            assert await decision.declined(db, at, {"key": "K"})
        # bench run 1227-073247-688e: the question changed after the no, and the person, who only
        # answers cards, had no way to take it back: the plan could never be finished
        async with study_writes(harness.app.state, at) as db:
            await append_record(db, at, kind=again, payload=body, actor_kind="platform",
                                actor_user_id=user)  # fmt: skip
        async with study_reads(harness.app.state, at) as db:
            assert not await decision.declined(db, at, {"key": "K"})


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


async def test_a_change_of_a_locked_plan_opens_a_new_version_and_says_so(harness):
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="design")
        design = await _draft(harness, s, ws)
        plan = await _lock(harness, s, ws, design)
        session = await agent_session(client, s, ws["id"])
        call = function_call("design_decide", {
            "design_id": design, "why_text": "Both classes matter.", "refs": [],
            "fields": [{"field": "primary_metric", "value_json": '"roc_auc"'}],
        }, call_id="change")  # fmt: skip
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


async def test_received_without_a_run_starts_and_records_nothing(harness):
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="design")
        app_state = harness.app.state
        initiative.received(app_state, UUID(ws["id"]), UUID(s.session["user"]["id"]))
        for task in tuple(app_state.design_initiative_tasks.values()):
            await task
        found = await records(harness, ws["id"])
    assert not any(r.kind in ("design.turn_asked", "turn.finished") for r in found)
