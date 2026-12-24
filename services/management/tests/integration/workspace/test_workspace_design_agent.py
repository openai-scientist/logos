"""Design phase progress exposed by the Workspace API."""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from uuid import UUID

from agents.testing import assistant_message, function_call
from logos_data.objects import PhaseEntered
from logos_data.record import MemoryRecord
from logos_design.critique import PROMISE, checklist, resolve

from management.workspace import objects
from management.workspace.design import initiative, service
from management.workspace.models import Workspace
from management.workspace.record import CORE, append_record, study_writes
from management.workspace.run_scope import requested_run
from tests.integration.workspace.helpers import (
    agent_session,
    phases_url,
    records,
    settle,
    study,
    workspace,
)
from tests.integration.workspace.test_workspace_prepare import _approve, _finished, _say


async def _run(client, s, ws) -> str:
    url = f"{s.base}/{ws['id']}/runs"
    made = await client.post(url, json={"title": "Design"}, headers=s.headers)
    assert made.status_code == 201, made.text
    return made.json()["data"]["id"]


@asynccontextmanager
async def _writes(harness, ws, run_id):
    """Write as a request of the Run does: what is kept outside it the Run's agent never sees."""
    token = requested_run.set((UUID(ws["id"]), run_id))
    try:
        async with study_writes(harness.app.state, UUID(ws["id"])) as db:
            yield db
    finally:
        requested_run.reset(token)


async def _draft(harness, s, ws, run_id, **question):
    workspace_id = UUID(ws["id"])
    user_id = UUID(s.session["user"]["id"])
    async with _writes(harness, ws, run_id) as db:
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


async def test_the_smallest_difference_is_set_only_by_its_own_tool(harness):
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="design")
        run_id = await _run(client, s, ws)
        design = await _draft(harness, s, ws, run_id)
        session = await agent_session(client, s, ws["id"])
        await _say(
            harness,
            client,
            s,
            ws,
            session,
            function_call(
                "design_decide",
                {
                    "design_id": design,
                    "field": "sesoi",
                    "value_json": "0.02",
                    "why_text": "A two-point gain matters.",
                    "refs": [],
                },
                call_id="sesoi",
            ),
        )
        records_ = await records(harness, ws["id"])
    assert "Current phase: 1 of 6" in s.model.calls[0].system_instructions
    assert _finished(records_)["sesoi"]["status"] == "refused"
    assert "the SESOI is set with design_propose_sesoi" in str(s.model.last_call.input)
    assert not any(r.kind == "approval.requested" for r in records_)


async def test_decision_shows_impact_then_writes_after_approval(harness):
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="design")
        run_id = await _run(client, s, ws)
        design = await _draft(harness, s, ws, run_id)
        session = await agent_session(client, s, ws["id"])
        await _say(harness, client, s, ws, session, function_call(
            "design_decide",
            {"design_id": design, "field": "population", "value_json": '"Eligible adults"',
             "why_text": "This cohort is the hypothesis population.", "refs": []},
            call_id="approve_design",
        ))  # fmt: skip
        before = await records(harness, ws["id"])
        (card,) = [r.payload for r in before if r.kind == "approval.requested"]
        assert card["preview"]["impact_preview"]["after"]["configurations"] > 0
        assert not any(r.kind == "design.decided" and r.actor_kind == "agent" for r in before)
        await _approve(harness, client, s, ws, session, "approve_design")
        after = await records(harness, ws["id"])
    (event,) = [r for r in after if r.kind == "design.decided" and r.actor_kind == "agent"]
    assert event.payload["decisions"]["population"] == "Eligible adults"
    assert event.payload["approved_by"] == s.session["user"]["id"]
    assert _finished(after)["approve_design"]["status"] == "ran"


async def test_a_value_the_researcher_approved_is_not_asked_again_for_a_new_reason(harness):
    def decide(value, why, call_id):
        return function_call(
            "design_decide",
            {"design_id": design, "field": "population", "value_json": value, "why_text": why,
             "refs": []},
            call_id=call_id,
        )  # fmt: skip

    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="design")
        run_id = await _run(client, s, ws)
        design = await _draft(harness, s, ws, run_id)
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
        await _run(client, s, ws)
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


async def test_a_plan_ready_to_lock_is_left_to_the_researcher_and_a_changed_one_is_not(harness):
    """Nobody is asked whether to lock, so the drafted statement is what ends the nudges: each one
    is a paid turn that could change a plan already ready."""
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="design")
        run_id = await _run(client, s, ws)
        design = await _draft(harness, s, ws, run_id)
        workspace_id, waits = UUID(ws["id"]), []
        for kind in ("design.statement", "design.decided"):
            async with _writes(harness, ws, run_id) as db:
                await append_record(
                    db, workspace_id, kind=kind, actor_kind="agent", actor_user_id=None,
                    object_id=design, object_kind=service.KIND, payload={"summary": kind},
                )  # fmt: skip
            async with _writes(harness, ws, run_id) as db:
                designs = [SimpleNamespace(object_id=design, status="draft")]
                waits.append(await initiative._waits_for_the_lock(db, workspace_id, designs))
    assert waits == [True, False]


async def test_a_method_choice_runs_at_once_and_is_recorded_as_the_assistants(harness):
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="design")
        run_id = await _run(client, s, ws)
        design = await _draft(harness, s, ws, run_id)
        session = await agent_session(client, s, ws["id"])
        await _say(harness, client, s, ws, session, function_call(
            "design_decide",
            {"design_id": design, "field": "primary_metric", "value_json": '"roc_auc"',
             "why_text": "Both classes matter.", "refs": []},
            call_id="metric",
        ))  # fmt: skip
        journal = await records(harness, ws["id"])
        assert _finished(journal)["metric"]["status"] == "ran", _finished(journal)["metric"]
        assert not any(r.kind == "approval.requested" for r in journal)
        (event,) = [r for r in journal if r.kind == "design.decided" and r.actor_kind == "agent"]
        assert event.payload["approved_by"] is None
        async with _writes(harness, ws, run_id) as db:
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
        run_id = await _run(client, s, ws)
        design = await _draft(harness, s, ws, run_id)
        await _in_decision(harness, s, ws, run_id)
        session = await agent_session(client, s, ws["id"])
        url = phases_url(f"{s.base}/{ws['id']}/design")
        phases = (await client.get(url)).json()["data"]["phases"]
        (left,) = [p for p in phases if p["current"]]
        why = "The spread of the outcome is not known yet."
        reasons = [{"key": c["key"], "why": why} for c in left["exit"]
                   if c["minimum"] and not c["met"]]  # fmt: skip
        await _say(harness, client, s, ws, session, function_call(
            "design_decide",
            {"design_id": design, "field": "sesoi_basis", "value_json": '"practical"',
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


async def _in_decision(harness, s, ws, run_id):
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
    async with _writes(harness, ws, run_id) as db:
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
        run_id = await _run(client, s, ws)
        design = await _draft(harness, s, ws, run_id, hypothesis={"asked": {"sesoi": 0.015}})
        session = await agent_session(client, s, ws["id"])
        await _in_decision(harness, s, ws, run_id)
        await _say(
            harness, client, s, ws, session,
            function_call("design_propose_sesoi", {"design_id": design, "value": 0.03,
                          "why_text": "Two points change the choice."}, call_id="margin"),
        )  # fmt: skip
        await _approve(harness, client, s, ws, session, "margin")
        done = _finished(await records(harness, ws["id"]))["margin"]
        assert done["status"] == "ran", done
        # the researcher approved the new size: the assistant is not told to undo it
        assert "The question set 0.015" not in str(s.model.last_call.input)
        async with _writes(harness, ws, run_id) as db:
            made = service.filled(await service.design_of(db, UUID(ws["id"]), design))
        choice = next(c for c in made.protocol.choices if c.field == "sesoi")
        assert (choice.value, choice.set_by) == (0.03, "agent_accepted")
        assert "Entered by the researcher" not in choice.why


async def test_the_level_a_researcher_chose_is_not_asked_of_them_again(harness):
    """A live newcomer chose to explore, in the words of the option, and was asked twice more."""
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="design")
        asked = {"level": "confirmatory", "confirm_on": "unseen rows"}
        run_id = await _run(client, s, ws)
        design = await _draft(harness, s, ws, run_id, hypothesis={"asked": asked})
        session = await agent_session(client, s, ws["id"])
        await _in_decision(harness, s, ws, run_id)
        label = "Exploration on the rows already read"
        await _say(
            harness, client, s, ws, session,
            function_call("ask_researcher", {
                "stop": "level", "subject": design, "kind": "value",
                "question": "May this plan explore only?",
                "context": {"seen": "The sealed rows cannot be used.", "refs": [design]},
                "options": [
                    {"label": label, "consequence": "A lead.", "recommended": True},
                    {"label": "Keep the confirmation", "consequence": "Wait.",
                     "recommended": False},
                ],
                "explanation": "It changes what the answer is worth.",
            }, call_id="level"),
        )  # fmt: skip
        response = await client.post(
            f"{s.base}/{ws['id']}/sessions/{session['id']}/approvals",
            json={"decisions": [{"call_id": "level", "approve": True, "response": "choose",
                                "answer": label}]},
            headers=s.headers,
        )  # fmt: skip
        assert response.status_code == 202, response.text
        await settle(harness)
        done = _finished(await records(harness, ws["id"]))["level"]
        assert done["status"] == "ran", done
        async with _writes(harness, ws, run_id) as db:
            made = await service.design_of(db, UUID(ws["id"]), design)
        (item,) = [i for i in checklist(service.filled(made).protocol) if i.id == PROMISE]
        (item,) = resolve([item], made.answers)
        assert item.resolution == "limit"


async def test_researcher_supplies_sesoi_through_a_named_stop(harness):
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="design")
        run_id = await _run(client, s, ws)
        design = await _draft(harness, s, ws, run_id)
        session = await agent_session(client, s, ws["id"])
        await _in_decision(harness, s, ws, run_id)
        payload = {
            "stop": "sesoi",
            "subject": design,
            "question": "What gain matters?",
            "kind": "value",
            "context": {"seen": "Two methods will be compared.", "refs": [design]},
            "options": [
                {"label": "unknown", "consequence": "Read an interval.", "recommended": True},
                {
                    "label": "delegate",
                    "consequence": "Consider a proposed margin.",
                    "recommended": False,
                },
            ],
            "explanation": "The minimum gain is your research decision.",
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
            json={"decisions": [{"call_id": "ask_sesoi", "approve": True, "response": "answer",
                                "answer": "0.03: Minimum gain the sponsors can act on."}]},
            headers=s.headers,
        )  # fmt: skip
        assert response.status_code == 202, response.text
        await settle(harness)
        await _say(
            harness, client, s, ws, session,
            function_call("ask_researcher", {**payload, "question": "What difference counts?"},
                          call_id="repeat_sesoi"),
        )  # fmt: skip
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
    assert _finished(journal)["repeat_sesoi"]["status"] == "refused"


async def test_the_lock_is_answered_again_once_the_plan_moved_on(harness, monkeypatch):
    """Bench run 1222-173830-a0c5: the lock was asked again after a change, the researcher
    answered, and their answer was refused because an older one was kept."""
    from management.workspace.design import researcher

    async def ready(*_):
        return {"phases": [{"key": k, "exit": []} for k in ("dry_run", "lock")]}

    monkeypatch.setattr(researcher.phases, "progress", ready)
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="design")
        run_id = await _run(client, s, ws)
        design = await _draft(harness, s, ws, run_id)
        session = await agent_session(client, s, ws["id"])
        await _in_decision(harness, s, ws, run_id)

        async def asked(stop, call, answer):
            await _say(
                harness, client, s, ws, session,
                function_call("ask_researcher", {
                    "stop": stop, "subject": design, "question": f"What of {call}?",
                    "kind": "value", "context": {"seen": "The plan is ready.", "refs": [design]},
                    "options": [
                        {"label": "0.03", "consequence": "The first.", "recommended": True},
                        {"label": "0.05", "consequence": "The second.", "recommended": False},
                    ],
                    "explanation": "It is your study.",
                }, call_id=call),
            )  # fmt: skip
            response = await client.post(
                f"{s.base}/{ws['id']}/sessions/{session['id']}/approvals",
                json={"decisions": [{"call_id": call, "approve": True, "response": "answer",
                                    "answer": answer}]},
                headers=s.headers,
            )  # fmt: skip
            assert response.status_code == 202, response.text
            await settle(harness)

        await asked("lock", "first", "Not yet: mend the rule.")
        await asked("sesoi", "size", "0.03: Minimum gain the sponsors can act on.")
        await asked("lock", "second", "Yes, use the rule as it stands.")
        journal = await records(harness, ws["id"])
    assert _finished(journal)["second"]["status"] == "ran", _finished(journal)["second"]
    answers = [r.payload["answer"] for r in journal if r.kind == "design.researcher_answered"]
    assert answers[-1] == "Yes, use the rule as it stands." and len(answers) == 3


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
        run_id = await _run(client, s, ws)
        await _draft(harness, s, ws, run_id)
        path = f"{s.base}/{ws['id']}/sessions/{(await agent_session(client, s, ws['id']))['id']}"
        await client.post(f"{path}/turns", json={"text": "go"}, headers=s.headers)
        await asyncio.wait_for(s.gate["started"].wait(), 5)
        s.gate["release"].set()
        stopped = await client.post(f"{path}/cancel", headers=s.headers)
        assert stopped.status_code == 200, stopped.text
        await settle(harness)
    kinds = [r.kind for r in await records(harness, ws["id"])]
    assert "turn.finished" in kinds and initiative.ASKED not in kinds
