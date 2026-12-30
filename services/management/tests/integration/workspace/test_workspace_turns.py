"""Agent turns in a Workspace through the routes: the events in the Study Record, approvals,
modes, the raw-row barrier, cancelling, rebuilding, the audit chain, and the key."""

import asyncio
import json
import logging
from uuid import UUID

import httpx
from agents.testing import assistant_message, function_call
from agents.usage import Usage
from logos_agent import AgentConfig, build_model
from logos_agent.runtime import SETTLE_NUDGES
from sqlalchemy import select

from management.audit.chain import verify_chain
from management.audit.models import AuditEvent
from management.workspace.record import (
    AUDIT_ACTION,
    _sha256,
    record_content,
)
from management.workspace.review import background_of
from management.workspace.run_scope import requested_run, selected_run_id
from management.workspace.turns import turns_of
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import (
    RAW_VALUE,
    agent_session,
    records,
    settle,
    study,
    turn,
    workspace,
)

DELTA = "message.delta"


def usage(i: int, o: int) -> Usage:
    return Usage(requests=1, input_tokens=i, output_tokens=o, total_tokens=i + o)


def collapsed(kinds: list[str]) -> list[str]:
    out: list[str] = []
    for kind in kinds:
        if not (kind == DELTA and out and out[-1] == DELTA):
            out.append(kind)
    return out


async def test_a_turn_with_a_tool_fills_the_workspace_record_in_order(harness: Harness):
    async with harness.client() as client:
        s = await study(
            harness,
            client,
            steps=[
                {"output": [function_call("summarize", {"column": "age"}, call_id="c1")],
                 "usage": usage(20, 5)},
                {"output": [assistant_message("120 rows.")], "usage": usage(30, 4)},
            ],
        )  # fmt: skip
        ws = await workspace(client, s)
        other = await workspace(client, s, kind="question", name="Other")
        sess = await agent_session(client, s, ws["id"], role="critic")
        turn_id = await turn(harness, client, s, ws["id"], sess["id"])

    rows = await records(harness, ws["id"])
    assert [r.seq for r in rows] == list(range(1, len(rows) + 1))  # no gap
    assert [r.kind for r in rows] == [
        "workspace.created",
        "run.started",  # the first turn opens the Workspace's first Run
        "turn.started",
        "tool.started",
        "tool.finished",
        "exposure",  # what reached the model: one line of the ledger per result
        "message.done",
        "usage",
        "turn.finished",
    ]
    assert rows[-1].payload["status"] == "done"
    # each Workspace numbers its own records: the turn wrote none in the other one
    others = await records(harness, other["id"])
    assert [(r.seq, r.kind) for r in others] == [(1, "workspace.created")]
    (finished,) = [r for r in rows if r.kind == "tool.finished"]
    (seen,) = [r for r in rows if r.kind == "exposure"]
    assert seen.payload["call_id"] == finished.payload["call_id"]
    assert seen.payload["sent_sha256"] == finished.payload["sent_sha256"]
    assert seen.payload["scope"] == "strict" and seen.payload["part"] == "features"
    agent = [r for r in rows if r.actor_kind == "agent"]
    assert {(r.payload["role"], r.payload["model"], r.payload["turn_id"]) for r in agent} == {
        ("critic", "ScriptedModel", turn_id)
    }
    # the live stream had the deltas between the tool and the full answer; nothing else differs
    assert collapsed([e["type"] for e in s.tee.sent]) == [
        "turn.started",
        "tool.started",
        "tool.finished",
        DELTA,
        "message.done",
        "usage",
        "turn.finished",
    ]
    # the ledger is the record's own line, not an event of the stream; the record adds the session
    assert {r.payload["session_id"] for r in agent} == {sess["id"]}
    shown = [
        {k: v for k, v in r.payload.items() if k != "session_id"}
        for r in agent
        if r.kind != "exposure"
    ]
    assert shown == [e for e in s.tee.sent if e["type"] != DELTA]


async def test_a_data_change_waits_and_the_turn_goes_on_without_it_once_rejected(
    harness: Harness,
):
    async with harness.client() as client:
        s = await study(
            harness,
            client,
            steps=[
                [function_call("drop_rows", {"dataset": "d1", "rule": "age<0"}, call_id="c1")],
                # told to go on before the handoff, up to the limit
                *([assistant_message("done")] for _ in range(1 + SETTLE_NUDGES)),
            ],
        )
        ws = await workspace(client, s)
        sess = await agent_session(client, s, ws["id"])
        await turn(harness, client, s, ws["id"], sess["id"])
        first = await records(harness, ws["id"])
        assert [r.kind for r in first][-3:] == ["approval.requested", "usage", "turn.finished"]
        assert first[-1].payload["status"] == "waiting_approval"
        assert s.ran == []

        response = await client.post(
            f"{s.base}/{ws['id']}/sessions/{sess['id']}/approvals",
            json={"decisions": [{"call_id": "c1", "approve": False, "reason": "Show me first."}]},
            headers=s.headers,
        )
        assert response.status_code == 202, response.text
        await settle(harness)

    rows = await records(harness, ws["id"])
    assert [r.seq for r in rows] == list(range(1, len(rows) + 1))
    later = [r.kind for r in rows[len(first) :]]
    assert later[0] == "approval.decided"
    assert "tool.started" not in later and s.ran == []
    # why they declined is on the record, and is what the agent reads in place of a result
    assert rows[len(first)].payload["reason"] == "Show me first."
    told = [i for i in s.model.calls[1].input if i.get("type") == "function_call_output"]
    assert "Show me first." in str(told)
    assert rows[-1].kind == "turn.finished" and rows[-1].payload["status"] == "done"


async def test_raw_rows_reach_no_record_audit_or_log(harness: Harness, caplog):
    async with harness.client() as client:
        s = await study(
            harness,
            client,
            steps=[
                [function_call("peek", {"column": "name"}, call_id="p1")],
                [assistant_message("ok")],
            ],
        )
        ws = await workspace(client, s)
        sess = await agent_session(client, s, ws["id"])
        with caplog.at_level(logging.DEBUG):
            await turn(harness, client, s, ws["id"], sess["id"])

    rows = await records(harness, ws["id"])
    assert [r.kind for r in rows][3:6] == ["tool.started", "rule.withheld", "tool.finished"]
    async with harness.factory() as db:
        audit = [e.details for e in await db.scalars(select(AuditEvent))]
    for text in (
        json.dumps([r.payload for r in rows], ensure_ascii=False),
        json.dumps(s.tee.sent, ensure_ascii=False),
        json.dumps(audit, ensure_ascii=False),
        caplog.text,
    ):
        assert RAW_VALUE not in text


async def test_cancelling_a_turn_waits_for_the_running_tool_and_leaves_nothing_running(
    harness: Harness,
):
    async with harness.client() as client:
        s = await study(
            harness,
            client,
            steps=[[function_call("slow", {"group": "a"}, call_id="s1")], [assistant_message("x")]],
        )
        ws = await workspace(client, s)
        sess = await agent_session(client, s, ws["id"])
        sent = await client.post(
            f"{s.base}/{ws['id']}/sessions/{sess['id']}/turns",
            json={"text": "count slowly"},
            headers=s.headers,
        )
        assert sent.status_code == 202
        await asyncio.wait_for(s.gate["started"].wait(), 5)
        cancelling = asyncio.create_task(
            client.post(f"{s.base}/{ws['id']}/sessions/{sess['id']}/cancel", headers=s.headers)
        )
        (running,) = turns_of(harness.app.state).running.values()
        async with asyncio.timeout(5):
            while not running.runtime._turn.cancelled:  # the request is there, however slow
                await asyncio.sleep(0)
        assert not cancelling.done()  # the running tool finishes first
        s.gate["release"].set()
        response = await asyncio.wait_for(cancelling, 5)
        assert response.status_code == 200, response.text
        assert response.json()["data"]["status"] == "idle"

    assert s.ran == ["slow"]
    assert turns_of(harness.app.state).running == {}
    rows = await records(harness, ws["id"])
    assert [r.kind for r in rows][-4:] == ["tool.finished", "exposure", "usage", "turn.finished"]
    assert rows[-3].payload["discarded"] is True
    assert rows[-1].payload["status"] == "cancelled"
    assert s.model.remaining_steps == 1


async def test_every_record_is_in_the_audit_chain_and_the_chain_holds(harness: Harness):
    async with harness.client() as client:
        s = await study(
            harness,
            client,
            steps=[
                [function_call("summarize", {"column": "age"}, call_id="c1")],
                [assistant_message("ok")],
            ],
        )
        ws = await workspace(client, s)
        sess = await agent_session(client, s, ws["id"])
        await turn(harness, client, s, ws["id"], sess["id"])

    rows = await records(harness, ws["id"])
    async with harness.factory() as db:
        audit = {
            e.resource_id: e
            for e in await db.scalars(select(AuditEvent).where(AuditEvent.action == AUDIT_ACTION))
        }
        report = await verify_chain(db, key=None)
    for row in rows:
        assert row.record_sha256 == _sha256(record_content(row))
        assert audit[str(row.id)].details["record_sha256"] == row.record_sha256
        assert audit[str(row.id)].seq is not None  # chained
    assert report.intact


API_KEY = "sk-9router-workspace-test-0a1b2c3d4e"


def as_stream(content: str, usage: tuple[int, int]) -> bytes:
    base = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "router-model"}
    chunks = [
        {**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": content},
                              "finish_reason": None}]},
        {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {**base, "choices": [], "usage": {"prompt_tokens": usage[0],
                                         "completion_tokens": usage[1],
                                         "total_tokens": sum(usage)}},
    ]  # fmt: skip
    return "".join(f"data: {json.dumps(c)}\n\n" for c in chunks).encode() + b"data: [DONE]\n\n"


async def test_the_key_is_in_no_event_record_audit_or_log(harness: Harness, caplog):
    seen: list[str] = []

    def router(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers["authorization"])
        return httpx.Response(
            200,
            content=as_stream("Hello.", (12, 3)),
            headers={"content-type": "text/event-stream"},
        )

    config = AgentConfig(base_url="http://router.test/v1", model="router-model", api_key=API_KEY)
    model = build_model(
        config, http_client=httpx.AsyncClient(transport=httpx.MockTransport(router))
    )
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_models = lambda role: model
        ws = await workspace(client, s)
        sess = await agent_session(client, s, ws["id"])
        with caplog.at_level(logging.DEBUG):
            logging.getLogger("tool-author").warning("key %s", API_KEY)
            await turn(harness, client, s, ws["id"], sess["id"])

    assert set(seen) == {f"Bearer {API_KEY}"}  # the key did reach 9Router
    rows = await records(harness, ws["id"])
    assert rows[-1].payload["status"] == "done"
    assert rows[-1].payload["model"] == "router-model"
    async with harness.factory() as db:
        audit = [e.details for e in await db.scalars(select(AuditEvent))]
    for text in (
        json.dumps([r.payload for r in rows]),
        json.dumps(s.tee.sent),
        json.dumps(audit),
        caplog.text,
    ):
        assert API_KEY not in text


async def test_a_stop_ends_the_review_that_runs_beside_the_assistant(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s)
        sess = await agent_session(client, s, ws["id"])
        reads = background_of(harness.app.state)

        async def review() -> None:
            with reads.at_work(UUID(ws["id"])):
                await asyncio.Event().wait()

        async with harness.factory() as db:
            run_id = await selected_run_id(db, UUID(ws["id"]))
        scope = requested_run.set((UUID(ws["id"]), run_id))  # a review is of one Run
        reads.start(UUID(ws["id"]), review)
        await asyncio.sleep(0)
        url = f"{s.base}/{ws['id']}/sessions/{sess['id']}/cancel"
        stopped = await client.post(url, headers=s.headers)
        assert stopped.status_code == 200, stopped.text
        assert not reads.running(UUID(ws["id"]))
        requested_run.reset(scope)
        assert (await client.post(url, headers=s.headers)).status_code == 409
