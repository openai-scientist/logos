"""The nine phases through the API with a scripted model: a new Workspace is choosing its data and
is in the intake once it has some; the agent's instructions name the current phase and change
when it changes; ``propose_phase_change`` waits for the researcher in every mode and, approved,
writes ``phase.summary`` and ``phase.entered`` with the unmet exit conditions as open
limitations; going back needs a reason; a tool of another phase still runs and records the phase;
``data_propose_meaning`` takes several columns, each checked on its own."""

import json
from uuid import UUID

import pytest
from agents.testing import function_call
from logos_data.dictionary import add_document

from management.workspace.data.jobs import jobs_of
from management.workspace.data.store import Actor
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import agent_session, records, study, workspace
from tests.integration.workspace.test_workspace_prepare import (
    MODES,
    _approve,
    _finished,
    _prepared,
    _received,
    _say,
)


async def _progress(client, base: str) -> dict:
    response = await client.get(f"{base}/progress")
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
        assert all(p["goal"] and p["exit"] for p in fresh["phases"])

        s, ws, base = await _prepared(harness, client, sealed=False)
        now = _current(await _progress(client, base))
    # decision-rights-1: opened from a version allowed without a seal, the seal is not
    # applicable: the intake has nothing left to decide
    assert now["key"] == "intake" and now["state"] == "done"
    assert [(c["key"], c["met"]) for c in now["exit"]] == [("seal", True)] and now["todo"] == []


@pytest.mark.parametrize("mode", MODES)
async def test_a_change_of_phase_waits_for_the_researcher_in_every_mode(harness: Harness, mode):
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client)
        sess = await agent_session(client, s, ws["id"], mode=mode)
        await _say(harness, client, s, ws, sess, function_call(
            "propose_phase_change",
            {"to": "explore", "summary": "The data is sealed and read."}, call_id="move",
        ))  # fmt: skip
        rows = await records(harness, ws["id"])
        (asked,) = [r.payload for r in rows if r.kind == "approval.requested"]
        assert asked["call_id"] == "move"
        preview = asked["preview"]
        assert preview["from"] == "intake" and preview["to"] == "explore"
        assert preview["direction"] == "forward"
        # decision-rights-1: the phases moved past leave their open items (the meanings of the
        # understanding here) carried as limitations
        assert preview["open"] == []  # the intake has nothing open
        assert any("what the column means" in text for text in preview["carried"])
        assert not [r for r in rows if r.kind == "phase.entered"]
        assert _current(await _progress(client, base))["key"] == "intake"

        await _approve(harness, client, s, ws, sess, "move", mode)
        rows = await records(harness, ws["id"])
        progress = await _progress(client, base)
    assert _finished(rows)["move"]["status"] == "ran", _received(s, "move")
    assert _current(progress)["key"] == "explore"
    (entered,) = [r.payload for r in rows if r.kind == "phase.entered"]
    (summary,) = [r.payload for r in rows if r.kind == "phase.summary"]
    assert entered["phase"] == "explore" and entered["from_phase"] == "intake"
    assert summary["text"] == "The data is sealed and read."
    assert summary["open"] == preview["open"] and summary["counts"] == {"sealed": True}
    # decision-rights-1: nothing stored; what the phases moved past leave open is derived
    limits = [r.payload["data"] for r in rows if r.object_kind == "data.limitation"]
    assert not [x for x in limits if x["kind"] == "phase_exit_unmet"]
    assert progress["limitations"]
    # the model call after the approval read the new phase in its instructions
    assert "(intake)" in s.model.calls[0].system_instructions
    # the Skills of the phase head the index: the unit of observation in the intake
    assert "unit-of-observation:" in s.model.calls[0].system_instructions
    first = s.model.calls[0].system_instructions
    assert first.index("unit-of-observation") < first.index("codes-and-zeros")
    assert "dataset-context" in first
    assert "Current phase: 7 of 9" in s.model.calls[-1].system_instructions
    assert "(explore)" in s.model.calls[-1].system_instructions


async def test_going_back_needs_a_reason_and_is_recorded(harness: Harness):
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client)
        forward = await client.post(
            f"{base}/phase", json={"to": "survey", "summary": "Understood."}, headers=s.headers
        )
        assert forward.status_code == 201, forward.text
        bare = await client.post(
            f"{base}/phase", json={"to": "understand", "summary": "Back."}, headers=s.headers
        )
        assert bare.status_code == 409 and "needs a reason" in bare.text
        assert _current(await _progress(client, base))["key"] == "survey"
        back = await client.post(
            f"{base}/phase",
            json={"to": "understand", "summary": "Back.", "reason": "a code is unclear"},
            headers=s.headers,
        )
        assert back.status_code == 201, back.text
        rows = await records(harness, ws["id"])
        now = _current(await _progress(client, base))
    entered = [r.payload for r in rows if r.kind == "phase.entered"]
    assert [(e["phase"], e["reason"]) for e in entered] == [
        ("survey", None),
        ("understand", "a code is unclear"),
    ]
    assert entered[-1]["by"] == str(rows[-1].actor_user_id)
    assert now["key"] == "understand"
    assert not [r for r in rows if r.kind == "phase.entered" and r.actor_kind == "agent"]


async def test_a_tool_of_another_phase_runs_and_records_the_phase(harness: Harness):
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
        await _say(harness, client, s, ws, sess, function_call(
            "data_propose_meaning", {"items": items}, call_id="m"))  # fmt: skip
        book = (await client.get(f"{base}/dictionary")).json()["data"]
    sent = json.loads(_received(s, "m"))
    assert sent["sourced"] == {"n": 1} and sent["unsourced"] == {"n": 1}
    assert sent["refused"] == {"n": 2}
    assert [why.split(":")[0] for why in sent["why_refused"]] == ["no_such_column", "y"]
    labels = {c["column"]: c["label"] for c in book["columns"]}
    assert labels == {"age": "có nguồn", "pdays": "chưa có nguồn"}
