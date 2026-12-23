"""Design phase progress exposed by the Workspace API."""

from contextlib import asynccontextmanager
from uuid import UUID

import pytest
from agents.testing import assistant_message, function_call
from logos_data.objects import PhaseEntered
from logos_data.record import MemoryRecord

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


async def _draft(harness, s, ws, run_id):
    workspace_id = UUID(ws["id"])
    user_id = UUID(s.session["user"]["id"])
    async with _writes(harness, ws, run_id) as db:
        made = await objects.create_object(
            db, await db.get(Workspace, workspace_id), object_kind=service.KIND,
            status="draft", actor_user_id=user_id, actor_kind="user",
            data={
                "title": "Bank plan", "created_by": str(user_id),
                "question": {"object_id": "Q1", "version": 1, "status": "approved",
                             "question_type": "compare_methods", "text": "Compare two methods."},
                "data_workspace_id": str(workspace_id),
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


async def test_design_workspace_exposes_six_phases(harness):
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="design")
        response = await client.get(phases_url(f"{s.base}/{ws['id']}/design"), headers=s.headers)

    assert response.status_code == 200, response.text
    phases = response.json()["data"]["phases"]
    assert [p["key"] for p in phases] == [
        "estimand",
        "analysis",
        "decision",
        "robustness",
        "dry_run",
        "lock",
    ]
    assert phases[0]["current"] and phases[0]["designs"] == 0


@pytest.mark.parametrize("field", ["sesoi", "level"])
async def test_workspace_agent_has_phase_and_researcher_tools(harness, field):
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="design")
        await _run(client, s, ws)
        session = await agent_session(client, s, ws["id"], mode="together")
        await _say(
            harness,
            client,
            s,
            ws,
            session,
            function_call(
                "design_decide",
                {
                    "design_id": "missing",
                    "field": field,
                    "value_json": "0.02",
                    "why_text": "This belongs to the researcher.",
                    "refs": [],
                },
                call_id="sesoi",
            ),
        )
        records_ = await records(harness, ws["id"])
    assert "Current phase: 1 of 6" in s.model.calls[0].system_instructions
    assert _finished(records_)["sesoi"]["status"] == "refused"
    assert not any(r.kind == "approval.requested" for r in records_)


async def test_decision_shows_impact_then_writes_after_approval(harness):
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="design")
        run_id = await _run(client, s, ws)
        design = await _draft(harness, s, ws, run_id)
        session = await agent_session(client, s, ws["id"], mode="together")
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
        await _approve(harness, client, s, ws, session, "approve_design", "together")
        after = await records(harness, ws["id"])
    (event,) = [r for r in after if r.kind == "design.decided" and r.actor_kind == "agent"]
    assert event.payload["decisions"]["population"] == "Eligible adults"
    assert event.payload["approved_by"] == s.session["user"]["id"]
    assert _finished(after)["approve_design"]["status"] == "ran"


async def test_received_starts_the_unbound_assistant(harness):
    async with harness.client() as client:
        s = await study(harness, client, steps=[[assistant_message("Question inputs received.")]])
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="design")
        await _run(client, s, ws)
        session = await agent_session(client, s, ws["id"], mode="together")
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


async def test_phase_move_waits_for_approval_and_other_phase_tool_is_refused(harness):
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="design")
        run_id = await _run(client, s, ws)
        design = await _draft(harness, s, ws, run_id)
        session = await agent_session(client, s, ws["id"], mode="together")
        url = phases_url(f"{s.base}/{ws['id']}/design")
        before = (await client.get(url)).json()["data"]["phases"][0]
        why = [
            {"key": c["key"], "why": "This test carries the unfinished estimand work."}
            for c in before["exit"]
            if c["minimum"] and not c["met"] and not c["integrity"]
        ]
        await _say(
            harness, client, s, ws, session,
            function_call("design_dry_run", {"design_id": design}, call_id="too_early"),
            function_call("propose_phase_change", {
                "to": "analysis", "summary": "The next phase can plan the comparisons.",
                "open_reasons": why,
            }, call_id="next_phase"),
        )  # fmt: skip
        journal = await records(harness, ws["id"])
        assert _finished(journal)["too_early"]["reason"] == "other_phase"
        assert [r.payload["call_id"] for r in journal if r.kind == "approval.requested"] == [
            "next_phase"
        ]
        assert (await client.get(url)).json()["data"]["phases"][0]["current"]
        await _approve(harness, client, s, ws, session, "next_phase", "together")
        assert (await client.get(url)).json()["data"]["phases"][1]["current"]


async def test_researcher_supplies_sesoi_through_a_named_stop(harness):
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="design")
        run_id = await _run(client, s, ws)
        design = await _draft(harness, s, ws, run_id)
        session = await agent_session(client, s, ws["id"], mode="together")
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
