"""What holds when the work of a Workspace overlaps: approvals and turns sent twice at once,
the evidence that lets a value change run in auto mode, a resume that fails, the label after an
input is unpinned, stale marks given twice, and stale marks reaching another Study."""

import asyncio
from uuid import UUID

import pytest
from agents.testing import assistant_message, function_call
from logos_agent import tool

from management.core.errors import APIError
from management.workspace import objects, router
from management.workspace.models import AgentSession, Workspace
from management.workspace.phases import ONCE
from management.workspace.record import study_reads, study_writes
from management.workspace.skill_context import ensure_seeded
from management.workspace.turns import build_runtime, set_running, turns_of
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import (
    agent_session,
    make_object,
    records,
    settle,
    study,
    turn,
    workspace,
)


async def put(harness, workspace_id: str, kind: str, status: str, *, object_id=None, based_on=()):
    """An object (or a new version) in a Workspace at the first step of its life ``status``."""
    async with study_writes(harness.app.state) as db:
        ws = await db.get(Workspace, UUID(str(workspace_id)))
        row = await objects.create_object(
            db,
            ws,
            object_kind=kind,
            data={"n": 1},
            status=status,
            actor_kind="user",
            actor_user_id=None,
            object_id=object_id,
            based_on=based_on,
        )
        return objects.ref(kind, row.object_id, row.version)


async def session_row(harness, session_id: str) -> AgentSession:
    async with study_reads(harness.app.state) as db:
        return await db.get(AgentSession, UUID(session_id))


async def test_two_approvals_at_once_run_the_call_once(harness: Harness):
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
        url = f"{s.base}/{ws['id']}/sessions/{sess['id']}/approvals"
        body = {"decisions": [{"call_id": "c1", "approve": True}]}
        responses = await asyncio.gather(
            client.post(url, json=body, headers=s.headers),
            client.post(url, json=body, headers=s.headers),
        )
        await settle(harness)

    assert sorted(r.status_code for r in responses) == [202, 409]
    (refused,) = [r for r in responses if r.status_code == 409]
    assert refused.json()["error"]["code"] == "NOTHING_WAITING"
    assert s.ran == ["drop:age<0"]
    kinds = [r.kind for r in await records(harness, ws["id"])]
    assert kinds.count("approval.decided") == 1
    assert kinds.count("tool.started") == 1


async def test_two_turns_at_once_start_one_and_a_busy_session_starts_no_other(harness: Harness):
    async with harness.client() as client:
        s = await study(
            harness,
            client,
            steps=[
                [function_call("slow", {"group": "a"}, call_id="s1")],
                [assistant_message("ok")],
            ],
        )
        ws = await workspace(client, s)
        sess = await agent_session(client, s, ws["id"])
        # the Skills are seeded at start-up, which the harness does not run: seed them first,
        # so the two turns race only for the session
        await ensure_seeded(harness.app.state)
        url = f"{s.base}/{ws['id']}/sessions/{sess['id']}/turns"
        responses = await asyncio.gather(
            client.post(url, json={"text": "one"}, headers=s.headers),
            client.post(url, json={"text": "two"}, headers=s.headers),
        )
        await asyncio.wait_for(s.gate["started"].wait(), 5)

        # the turns of the process refuse a second turn of a session that has one running
        turns = turns_of(harness.app.state)
        row = await session_row(harness, sess["id"])
        async with study_reads(harness.app.state) as db:
            ws_row = await db.get(Workspace, UUID(ws["id"]))
        runtime = build_runtime(
            harness.app.state, ws_row, row, row.created_by, model=s.model, min_cell=5
        )
        with pytest.raises(APIError) as busy:
            turns.start(harness.app.state, row.id, runtime, ws_row.id, text="three")
        assert (busy.value.status_code, busy.value.code) == (409, "SESSION_BUSY")

        s.gate["release"].set()
        await settle(harness)

    assert sorted(r.status_code for r in responses) == [202, 409]
    (refused,) = [r for r in responses if r.status_code == 409]
    assert refused.json()["error"]["code"] == "SESSION_BUSY"
    assert turns.running == {}
    assert s.ran == ["slow"]
    kinds = [r.kind for r in await records(harness, ws["id"])]
    assert kinds.count("turn.started") == 1
    assert (await session_row(harness, sess["id"])).status == "idle"


def value_kit(ran: list[str]):
    """A Workspace tool that changes values of a dataset; ``evidence`` names its Findings."""

    def kit(ctx):
        @tool(
            reads_outcome=False,
            changes_data="value",
            decision=False,
            words={"changed"},
            target="dataset",
            title="Mend the values of {dataset}",
        )
        def fix_values(dataset: str, evidence: list[str]) -> dict:
            """Fix the values of a dataset."""
            ran.append(dataset)
            return {"changed": {"n": 3}}

        return [fix_values]

    return kit


@pytest.mark.parametrize(
    ("case", "runs"),
    [
        # a Finding still proposed is not evidence: the change waits for the researcher
        ("finding_not_official", False),
        # a newer draft of the dataset is not its current version: the official one is
        ("draft_after_official", True),
    ],
)
async def test_auto_mode_counts_only_official_versions_as_evidence(harness: Harness, case, runs):
    async with harness.client() as client:
        s = await study(harness, client)
        ran: list[str] = []
        harness.app.state.workspace_toolkits = {"data": value_kit(ran)}
        ws = await workspace(client, s)
        dataset = await make_object(harness, ws["id"], "dataset_version")
        if case == "draft_after_official":
            await put(harness, ws["id"], "dataset_version", "draft", object_id=dataset["id"])
        finding_status = "proposed" if case == "finding_not_official" else "committed"
        finding = await put(harness, ws["id"], "finding", finding_status, based_on=[dataset])
        s.model.extend(
            [
                [function_call(
                    "fix_values",
                    {"dataset": dataset["id"], "evidence": [finding["id"]]},
                    call_id="v1",
                )],
                [assistant_message("ok")],
            ]
            # auto mode before the last phase: told to go on, once in the phase
            + [[assistant_message("ok")]] * runs
        )  # fmt: skip
        sess = await agent_session(client, s, ws["id"])
        await turn(harness, client, s, ws["id"], sess["id"])

    rows = await records(harness, ws["id"])
    finished = [r for r in rows if r.kind == "turn.finished"]
    if runs:
        assert ran == [dataset["id"]]
        (started,) = [r for r in rows if r.kind == "tool.started"]
        assert started.payload["evidence"] == [finding["id"]]
        assert ONCE in str(s.model.last_call.input)
        assert finished[-1].payload["status"] == "done"
    else:
        assert ran == []
        assert finished[-1].payload["status"] == "waiting_approval"


async def test_a_session_whose_turn_never_started_is_not_busy_for_ever(harness, monkeypatch):
    """A failure between marking it running and its turn left it refusing every request."""
    async with harness.client() as client:
        s = await study(
            harness,
            client,
            steps=[
                [function_call("drop_rows", {"dataset": "d1", "rule": "age<0"}, call_id="c1")],
                [assistant_message("done")],
                *[[assistant_message("ok")]] * 8,
            ],
        )
        ws = await workspace(client, s)
        sess = await agent_session(client, s, ws["id"])
        base = f"{s.base}/{ws['id']}/sessions"
        await turn(harness, client, s, ws["id"], sess["id"])

        async def broken(*args, **kwargs):
            raise RuntimeError("no database")

        body = {"decisions": [{"call_id": "c1", "approve": True}]}
        with monkeypatch.context() as patch:
            patch.setattr(router, "close_declined", broken)
            failed = await client.post(
                f"{base}/{sess['id']}/approvals", json=body, headers=s.headers
            )
            assert failed.status_code == 500
        again = await client.post(f"{base}/{sess['id']}/approvals", json=body, headers=s.headers)
        assert again.status_code == 202, again.text
        await settle(harness)
        assert s.ran == ["drop:age<0"]

        # a request that died after it marked the session, with nothing written since
        await asyncio.create_task(
            set_running(harness.app.state, UUID(ws["id"]), UUID(sess["id"]), waiting=False)
        )
        assert (await session_row(harness, sess["id"])).status == "running"
        (listed,) = (await client.get(base)).json()["data"]
        assert listed["status"] == "idle"
        await turn(harness, client, s, ws["id"], sess["id"])
        assert (await session_row(harness, sess["id"])).status == "idle"
