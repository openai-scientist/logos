"""The nine phases through the API with a scripted model: a new Workspace is choosing its data and
is in the intake once it has some; the agent's instructions name the current phase and change
when it changes; ``propose_phase_change`` moves forward at once when nothing is left open, and
waits for the researcher in every mode when it goes back or leaves a condition open; a move writes
``phase.summary`` and ``phase.entered``; the phases go in order, so a move past the next
phase is refused; going back needs a reason; a tool that reads runs in any phase and records it,
a tool that writes another phase's outputs is refused; ``data_propose_meaning`` takes several
columns, each checked on its own."""

import json
from uuid import UUID

import pytest
from agents.testing import function_call
from logos_dataset.dictionary import add_document

from management.workspace.data.jobs import jobs_of
from management.workspace.record import Actor
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import (
    agent_session,
    phases_url,
    records,
    study,
    workspace,
)
from tests.integration.workspace.test_workspace_prepare import (
    MODES,
    _approve,
    _finished,
    _prepared,
    _received,
    _say,
)


async def _progress(client, base: str) -> dict:
    response = await client.get(phases_url(base))
    assert response.status_code == 200, response.text
    return response.json()["data"]


def _current(progress: dict) -> dict:
    (now,) = [p for p in progress["phases"] if p["current"]]
    return now


async def test_a_new_workspace_chooses_its_data_then_is_in_the_intake(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s)
        fresh = await _progress(client, f"{s.base}/{ws['id']}/data")
        assert _current(fresh)["key"] == "choose"
        assert [p["key"] for p in fresh["phases"]][-1] == "handoff"
        assert all(p["value"] and p["exit"] for p in fresh["phases"])

        s, ws, base = await _prepared(harness, client, sealed=False)
        now = _current(await _progress(client, base))
    assert now["key"] == "intake" and now["state"] == "in_progress"
    # the table is read; the seal is not decided yet
    assert {c["key"]: c["met"] for c in now["exit"]} == {
        "layer_read": True, "seal_decided": False, "order_read": True,
    }  # fmt: skip


@pytest.mark.parametrize("mode", MODES)
async def test_a_move_forward_with_nothing_open_is_made_at_once_and_one_back_waits(
    harness: Harness, mode
):
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client)
        sess = await agent_session(client, s, ws["id"], mode=mode)
        await _say(harness, client, s, ws, sess, function_call(
            "propose_phase_change",
            {"to": "understand", "summary": "The data is sealed and read."}, call_id="move",
        ))  # fmt: skip
        rows = await records(harness, ws["id"])
        progress = await _progress(client, base)
        assert not [r for r in rows if r.kind == "approval.requested"]
        assert _finished(rows)["move"]["status"] == "ran", _received(s, "move")
        assert _current(progress)["key"] == "understand"
        (entered,) = [r.payload for r in rows if r.kind == "phase.entered"]
        (summary,) = [r.payload for r in rows if r.kind == "phase.summary"]
        assert entered["phase"] == "understand" and entered["from_phase"] == "intake"
        assert entered["by"].startswith("agent:")  # the agent's move, told to the researcher
        assert summary["text"] == "The data is sealed and read."
        assert summary["open"] == [] and summary["counts"] == {"sealed": True}
        # the call read the intake in its instructions, the next one the new phase
        first = s.model.calls[0].system_instructions
        assert "(intake)" in first
        assert first.index("unit-of-observation:") < first.index("codes-and-zeros:")
        assert "dataset-context" in first
        assert "Current phase: 3 of 9" in s.model.calls[-1].system_instructions
        assert "(understand)" in s.model.calls[-1].system_instructions

        await _say(harness, client, s, ws, sess, function_call(
            "propose_phase_change",
            {"to": "intake", "summary": "Back.", "reason": "the seal must change"},
            call_id="back",
        ))  # fmt: skip
        rows = await records(harness, ws["id"])
        (asked,) = [r.payload for r in rows if r.kind == "approval.requested"]
        assert asked["call_id"] == "back" and asked["preview"]["direction"] == "back"
        assert _current(await _progress(client, base))["key"] == "understand"

        await _approve(harness, client, s, ws, sess, "back", mode)
        now = _current(await _progress(client, base))
    assert now["key"] == "intake"


async def test_a_change_of_phase_with_its_minimum_open_is_refused_without_asking(
    harness: Harness,
):
    # the seal is not decided: the move cannot happen, so nobody is asked to approve it
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client, sealed=False)
        sess = await agent_session(client, s, ws["id"], mode="auto")
        await _say(harness, client, s, ws, sess, function_call(
            "propose_phase_change",
            {"to": "understand", "summary": "The data is read."}, call_id="move",
        ))  # fmt: skip
        rows = await records(harness, ws["id"])
    assert not [r for r in rows if r.kind == "approval.requested"]
    assert _received(s, "move").startswith("refused:") and "minimum is open" in _received(s, "move")
    assert not [r for r in rows if r.kind == "phase.entered"]


async def test_a_move_past_the_next_phase_or_before_the_minimum_is_refused(harness: Harness):
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client)
        skip = await client.post(
            phases_url(base), json={"to": "survey", "summary": "Skip."}, headers=s.headers
        )
        assert skip.status_code == 422 and "Intake goes on to Understand next" in skip.text
        on = await client.post(
            phases_url(base), json={"to": "understand", "summary": "Read."}, headers=s.headers
        )
        assert on.status_code == 201, on.text
        early = await client.post(
            phases_url(base), json={"to": "survey", "summary": "On."}, headers=s.headers
        )
    assert early.status_code == 422 and "its minimum is open" in early.text


async def test_going_back_needs_a_reason_and_is_recorded(harness: Harness):
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client)
        forward = await client.post(
            phases_url(base), json={"to": "understand", "summary": "Read."}, headers=s.headers
        )
        assert forward.status_code == 201, forward.text
        bare = await client.post(
            phases_url(base), json={"to": "intake", "summary": "Back."}, headers=s.headers
        )
        assert bare.status_code in (409, 422) and "needs a reason" in bare.text
        assert _current(await _progress(client, base))["key"] == "understand"
        back = await client.post(
            phases_url(base),
            json={"to": "intake", "summary": "Back.", "reason": "the seal must change"},
            headers=s.headers,
        )
        assert back.status_code == 201, back.text
        rows = await records(harness, ws["id"])
        now = _current(await _progress(client, base))
    entered = [r.payload for r in rows if r.kind == "phase.entered"]
    assert [(e["phase"], e["reason"]) for e in entered] == [
        ("understand", None),
        ("intake", "the seal must change"),
    ]
    assert entered[-1]["by"] == str(rows[-1].actor_user_id)
    assert now["key"] == "intake"
    assert not [r for r in rows if r.kind == "phase.entered" and r.actor_kind == "agent"]


async def test_a_tool_that_reads_runs_in_any_phase_and_records_it(harness: Harness):
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client)
        sess = await agent_session(client, s, ws["id"])
        await _say(harness, client, s, ws, sess, function_call("data_findings", {}, call_id="f1"))
        rows = await records(harness, ws["id"])
    (started,) = [r.payload for r in rows if r.kind == "tool.started"]
    assert started["tool"] == "data_findings" and started["phase"] == "intake"
    assert _finished(rows)["f1"]["status"] == "ran"


async def test_meanings_of_several_columns_in_one_call_each_checked_alone(harness: Harness):
    text = "age: the age of the client, in years.\nprevious: contacts before this campaign"
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client)
        doc = await jobs_of(harness.app.state).run(
            harness.app.state,
            UUID(ws["id"]),
            lambda r: add_document(r, "names.txt", text, "upload"),
            Actor("user", None, None),
        )
        items = [
            {"column": "age", "meaning": "Age of the client", "role": "measure",
             "unit": "years", "document": doc.sha256, "quote": "the age of the client, in years"},
            {"column": "pdays", "meaning": "Days since contact", "role": "measure",
             "document": doc.sha256, "quote": "number of days that passed by"},
            {"column": "no_such_column", "meaning": "Nothing", "role": "measure"},
            {"column": "y", "meaning": "Subscribed", "role": "outcome", "document": "f" * 64,
             "quote": "y"},
        ]  # fmt: skip
        sess = await agent_session(client, s, ws["id"])
        # the meanings are the understanding's work: refused in the intake, run once there
        await _say(harness, client, s, ws, sess, function_call(
            "data_propose_meaning", {"items": items}, call_id="early"))  # fmt: skip
        assert "does the work of Understand" in _received(s, "early")
        moved = await client.post(
            phases_url(base), json={"to": "understand", "summary": "Read."}, headers=s.headers
        )
        assert moved.status_code == 201, moved.text
        await _say(harness, client, s, ws, sess, function_call(
            "data_propose_meaning", {"items": items}, call_id="m"))  # fmt: skip
        book = (await client.get(f"{base}/dictionary")).json()["data"]
    sent = json.loads(_received(s, "m"))
    assert sent["sourced"] == {"n": 1} and sent["unsourced"] == {"n": 1}
    assert sent["refused"] == {"n": 2}
    assert [why.split(":")[0] for why in sent["why_refused"]] == ["no_such_column", "y"]
    labels = {c["column"]: c["label"] for c in book["columns"]}
    assert labels == {"age": "sourced", "pdays": "no source"}
