"""The nine phases through the API with a scripted model: a new Workspace is choosing its data; the
agent's instructions name the current phase and change when it changes; ``propose_phase_change``
moves forward at once when nothing is left open, and waits for the researcher, in auto mode too,
when it goes back; a move writes ``phase.summary`` and ``phase.entered``; the phases go in order,
so a move past the next phase is refused; going back needs a reason; a tool runs in any phase and
records it;
``data_describe_columns`` takes several columns, each checked on its own."""

import json
from uuid import UUID

from agents.testing import function_call
from logos_dataset.dictionary import add_document

from management.workspace.data.jobs import jobs_of
from management.workspace.record import Actor
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import (
    RAW_VALUE,
    agent_session,
    phases_url,
    records,
    workspace,
)
from tests.integration.workspace.test_workspace_prepare import (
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


async def test_a_move_forward_with_nothing_open_is_made_at_once_and_one_back_too(
    harness: Harness,
):
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client)
        sess = await agent_session(client, s, ws["id"])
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

        # past a phase with an integrity condition open the move cannot happen, and nobody is asked
        await _say(harness, client, s, ws, sess, function_call(
            "propose_phase_change", {"to": "handoff", "summary": "On."}, call_id="early",
        ))  # fmt: skip
        rows = await records(harness, ws["id"])
        assert _received(s, "early").startswith("refused:")
        assert "an integrity condition cannot be left open" in _received(s, "early")
        assert not [r for r in rows if r.kind == "approval.requested"]
        assert len([r for r in rows if r.kind == "phase.entered"]) == 1

        await _say(harness, client, s, ws, sess, function_call(
            "propose_phase_change",
            {"to": "intake", "summary": "Back.", "reason": "the seal must change"},
            call_id="back",
        ))  # fmt: skip
        rows = await records(harness, ws["id"])
        assert not [r for r in rows if r.kind == "approval.requested"]
        now = _current(await _progress(client, base))
    assert now["key"] == "intake"


async def test_the_researcher_moves_in_order_and_goes_back_with_a_recorded_reason(harness: Harness):
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client)
        skip = await client.post(
            phases_url(base), json={"to": "handoff", "summary": "Skip."}, headers=s.headers
        )
        assert skip.status_code == 422 and "cannot be left open" in skip.text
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
        empty = await workspace(client, s, name="No data yet")
        unchosen = _current(await _progress(client, f"{s.base}/{empty['id']}/data"))
    entered = [r.payload for r in rows if r.kind == "phase.entered"]
    assert [(e["phase"], e["reason"]) for e in entered] == [
        ("understand", None),
        ("intake", "the seal must change"),
    ]
    assert entered[-1]["by"] == str(rows[-1].actor_user_id)
    assert now["key"] == "intake"
    assert unchosen["key"] == "choose"  # a Workspace with no data yet is choosing it
    assert not [r for r in rows if r.kind == "phase.entered" and r.actor_kind == "agent"]


async def test_a_tool_that_reads_runs_in_any_phase_and_records_it(harness: Harness):
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client)
        sess = await agent_session(client, s, ws["id"])
        await _say(
            harness, client, s, ws, sess, function_call("data_findings", {}, call_id="findings")
        )
        rows = await records(harness, ws["id"])
    (started,) = [r.payload for r in rows if r.kind == "tool.started"]
    assert started["tool"] == "data_findings" and started["phase"] == "intake"
    finished = _finished(rows)["findings"]
    assert finished["status"] == "ran"
    assert any(ref["kind"] == "data.finding" for ref in finished["refs"])
    assert all(RAW_VALUE not in str(r.payload) for r in rows)
    assert s.tee.sent and all(RAW_VALUE not in str(event) for event in s.tee.sent)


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

        def says(quote: str, sha: str = doc.sha256) -> dict:
            return {"evidence": [{"ref": sha, "quote": quote}], "rests_on": "source"}

        items = [
            {"columns": ["age"], "meaning": "Age of the client", "role": "measure",
             "unit": "years", **says("the age of the client, in years")},
            {"columns": ["pdays"], "meaning": "Days since contact", "role": "measure"},
            {"columns": ["income"], "meaning": "Income", **says("the income of the client")},
            {"columns": ["no_such_column"], "meaning": "Nothing", "role": "measure"},
            {"columns": ["city"], "meaning": "City", **says("city", "f" * 64)},
        ]  # fmt: skip
        sess = await agent_session(client, s, ws["id"])
        await _say(harness, client, s, ws, sess, function_call(
            "data_describe_columns", {"items": items}, call_id="m"))  # fmt: skip
        book = (await client.get(f"{base}/dictionary")).json()["data"]
    sent = json.loads(_received(s, "m"))
    assert {c: x["sourced"] for c, x in sent["columns"].items()} == {"age": True, "pdays": False}
    assert set(sent["refused"]) == {"income", "no_such_column", "city"}
    labels = {c["column"]: c["label"] for c in book["columns"]}
    assert labels == {"age": "sourced", "pdays": "no source"}
