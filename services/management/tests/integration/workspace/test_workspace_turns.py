"""Agent turns in a Workspace through the routes: the events in the Study Record, approvals,
modes, the raw-row barrier, cancelling, rebuilding, the audit chain, and the key."""

import asyncio
import json
import logging

import httpx
import pytest
from agents.testing import assistant_message, function_call
from agents.usage import Usage
from logos_agent import AgentConfig, build_model
from sqlalchemy import select

from management.audit.chain import verify_chain
from management.audit.models import AuditEvent
from management.workspace import turns
from management.workspace.record import AUDIT_ACTION, _sha256, record_content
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


async def test_the_agent_of_the_first_turn_works_in_the_run_that_turn_opens(
    harness: Harness, monkeypatch
):
    built = []
    real = turns.build_runtime

    def build(*args, **kwargs):
        built.append(kwargs["in_run"])
        return real(*args, **kwargs)

    monkeypatch.setattr(turns, "build_runtime", build)
    async with harness.client() as client:
        s = await study(harness, client, steps=[[assistant_message("Hello.")]])
        ws = await workspace(client, s, kind="question")
        sess = await agent_session(client, s, ws["id"])
        await turn(harness, client, s, ws["id"], sess["id"])
    assert built == [True]


async def test_two_workspaces_keep_their_events_and_numbers_apart(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client, steps=[[assistant_message("hi A")]])
        a = await workspace(client, s, name="A")
        b = await workspace(client, s, kind="question", name="B")
        sess = await agent_session(client, s, a["id"])
        await turn(harness, client, s, a["id"], sess["id"])

    rows_a, rows_b = await records(harness, a["id"]), await records(harness, b["id"])
    assert [r.seq for r in rows_a] == list(range(1, len(rows_a) + 1))
    assert [(r.seq, r.kind) for r in rows_b] == [(1, "workspace.created")]
    assert "turn.started" in [r.kind for r in rows_a]


@pytest.mark.parametrize("decision", ["approve", "reject"])
async def test_a_data_change_waits_and_the_turn_goes_on_after_the_decision(
    harness: Harness, decision
):
    async with harness.client() as client:
        s = await study(
            harness,
            client,
            steps=[
                [function_call("drop_rows", {"dataset": "d1", "rule": "age<0"}, call_id="c1")],
                [assistant_message("done")],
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
            json={"decisions": [{"call_id": "c1", "approve": decision == "approve"}]},
            headers=s.headers,
        )
        assert response.status_code == 202, response.text
        await settle(harness)

    rows = await records(harness, ws["id"])
    assert [r.seq for r in rows] == list(range(1, len(rows) + 1))
    later = [r.kind for r in rows[len(first) :]]
    assert later[0] == "approval.decided"
    if decision == "approve":
        assert later[1:3] == ["nudge.fast_approval", "tool.started"]  # approved within 3 s
        assert s.ran == ["drop:age<0"]
    else:
        assert "tool.started" not in later and s.ran == []
    assert rows[-1].kind == "turn.finished" and rows[-1].payload["status"] == "done"


async def test_guided_mode_needs_a_prediction_before_an_approval(harness: Harness):
    async with harness.client() as client:
        s = await study(
            harness,
            client,
            steps=[
                [function_call("drop_rows", {"dataset": "d1", "rule": "x"}, call_id="c1")],
                [assistant_message("done")],
            ],
        )
        ws = await workspace(client, s)
        sess = await agent_session(client, s, ws["id"], mode="guided")
        await turn(harness, client, s, ws["id"], sess["id"])
        url = f"{s.base}/{ws['id']}/sessions/{sess['id']}/approvals"
        bare = await client.post(
            url, json={"decisions": [{"call_id": "c1", "approve": True}]}, headers=s.headers
        )
        assert bare.status_code == 422
        assert bare.json()["error"]["code"] == "PREDICTION_REQUIRED"
        stated = await client.post(
            url,
            json={"decisions": [{"call_id": "c1", "approve": True, "prediction": "3 dòng"}]},
            headers=s.headers,
        )
        assert stated.status_code == 202, stated.text
        await settle(harness)

    rows = await records(harness, ws["id"])
    (asked,) = [r for r in rows if r.kind == "approval.requested"]
    assert asked.payload["question"] == "What do you expect to happen?"
    (decided,) = [r for r in rows if r.kind == "approval.decided"]
    assert decided.payload["prediction"] == "3 dòng"


async def test_an_outcome_read_runs_before_the_seal_and_is_recorded(harness: Harness):
    async with harness.client() as client:
        s = await study(
            harness,
            client,
            steps=[
                [function_call("outcome_rate", {"group": "a"}, call_id="c1")],
                [assistant_message("looked")],
            ],
        )
        ws = await workspace(client, s)
        sess = await agent_session(client, s, ws["id"], mode="auto")
        await turn(harness, client, s, ws["id"], sess["id"])
    rows = await records(harness, ws["id"])
    kinds = [r.kind for r in rows]
    assert kinds[3:7] == ["tool.started", "rule.look_recorded", "tool.finished", "exposure"]
    (seen,) = [r.payload for r in rows if r.kind == "exposure"]
    assert seen["reads_outcome"] is True and seen["part"] == "unsealed"


@pytest.mark.parametrize("mode", ["guided", "together", "auto"])
async def test_raw_rows_reach_no_record_audit_or_log(harness: Harness, mode, caplog):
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
        sess = await agent_session(client, s, ws["id"], mode=mode)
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
        await asyncio.sleep(0.05)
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
            content=as_stream("Xin chào.", (12, 3)),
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

    assert seen == [f"Bearer {API_KEY}"]  # the key did reach 9Router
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


async def seal(harness: Harness, workspace_id: str) -> None:
    """The seal of the Study, as the execution stage will record it."""
    from uuid import UUID

    from management.workspace.record import append_record, study_writes

    async with study_writes(harness.app.state) as db:
        await append_record(
            db,
            UUID(workspace_id),
            kind="seal.decided",
            payload={"summary": "Đã niêm phong."},
            actor_kind="user",
            actor_user_id=None,
        )


@pytest.mark.parametrize(
    ("sealed", "external", "early", "claim"),
    [
        (False, False, False, "exploratory"),
        (True, False, False, "confirmatory"),
        (True, True, False, "exploratory"),
        # the outcome read before the seal: its rows confirm nothing any more
        (True, False, True, "exploratory"),
    ],
)
async def test_the_claim_of_an_answer_is_read_from_the_graph(
    harness: Harness, sealed, external, early, claim
):
    async with harness.client() as client:
        s = await study(
            harness,
            client,
            steps=[
                [function_call("outcome_rate", {"group": "a"}, call_id="o1")],
                [assistant_message("Đã xác nhận chắc chắn.")],  # the agent cannot raise it
            ],
        )
        ws = await workspace(client, s)
        if external:
            await client.post(
                f"{s.base}/{ws['id']}/inputs",
                json={"external": {"source": "https://example.org/x.csv"}},
                headers=s.headers,
            )
        if early:
            from uuid import UUID

            from management.workspace import objects
            from management.workspace.models import Workspace
            from management.workspace.record import study_writes

            async with study_writes(harness.app.state) as db:
                row = await db.get(Workspace, UUID(ws["id"]))
                await objects.create_object(
                    db, row, object_kind="data.look", data={"seal": "unsealed", "columns": ["y"]},
                    status="committed", actor_kind="user", actor_user_id=None,
                )  # fmt: skip
        if sealed:
            await seal(harness, ws["id"])
        sess = await agent_session(client, s, ws["id"])
        await turn(harness, client, s, ws["id"], sess["id"])

    rows = await records(harness, ws["id"])
    kinds = [r.kind for r in rows]
    # a look before the seal is not refused: it is recorded, and the claim stays exploratory
    assert kinds[kinds.index("tool.started") + 1] == "rule.look_recorded"
    (done,) = [r for r in rows if r.kind == "message.done"]
    assert done.payload["claim"] == claim
