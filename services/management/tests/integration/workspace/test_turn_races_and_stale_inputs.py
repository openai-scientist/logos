"""What holds when the work of a Workspace overlaps: approvals and turns sent twice at once,
the evidence that lets a value change run in auto mode, a resume that fails, the claim after an
input is unpinned, stale marks given twice, and stale marks reaching another Study."""

import asyncio
import contextlib
from uuid import UUID

import pytest
from agents import RunState
from agents.testing import assistant_message, function_call
from logos_agent import tool

from management.core.errors import APIError
from management.workspace import objects, router
from management.workspace.models import AgentSession, Workspace, WorkspaceInput
from management.workspace.record import append_record, study_reads, study_writes
from management.workspace.skill_context import ensure_seeded
from management.workspace.turns import build_runtime, set_running, turns_of
from tests.helpers.harness import Harness
from tests.helpers.projects import PROJECTS, create_project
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
        runtime = build_runtime(harness.app.state, ws_row, row, row.created_by, model=s.model)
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
        assert "go on with what is yours to do next" in str(s.model.last_call.input)
        assert finished[-1].payload["status"] == "done"
    else:
        assert ran == []
        assert finished[-1].payload["status"] == "waiting_approval"


async def test_a_resume_that_fails_before_its_outcome_keeps_the_call_waiting(
    harness: Harness, monkeypatch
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
        waiting = (await session_row(harness, sess["id"])).run_state
        assert waiting is not None

        async def unreadable(*args, **kwargs):
            raise ValueError("the saved state cannot be read")

        monkeypatch.setattr(RunState, "from_string", staticmethod(unreadable))
        url = f"{s.base}/{ws['id']}/sessions/{sess['id']}/approvals"
        body = {"decisions": [{"call_id": "c1", "approve": True}]}
        failed = await client.post(url, json=body, headers=s.headers)
        assert failed.status_code == 202, failed.text
        await settle(harness)

        row = await session_row(harness, sess["id"])
        assert (row.status, row.run_state) == ("waiting_approval", waiting)
        last = (await records(harness, ws["id"]))[-1]
        assert last.kind == "turn.finished"
        assert (last.payload["status"], last.payload["error"]) == ("failed", "ValueError")
        assert last.payload["turn_id"] == row.turn_id
        assert s.ran == []

        # the call was not lost: approved again, it runs once
        monkeypatch.undo()
        again = await client.post(url, json=body, headers=s.headers)
        assert again.status_code == 202, again.text
        await settle(harness)

    assert s.ran == ["drop:age<0"]
    assert (await session_row(harness, sess["id"])).status == "idle"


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
            with contextlib.suppress(RuntimeError):
                await client.post(f"{base}/{sess['id']}/approvals", json=body, headers=s.headers)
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


async def test_an_unpinned_external_source_still_lowers_the_claim(harness: Harness):
    async with harness.client() as client:
        s = await study(
            harness,
            client,
            steps=[
                [function_call("outcome_rate", {"group": "a"}, call_id="o1")],
                [assistant_message("This is confirmed for certain.")],
            ],
        )
        ws = await workspace(client, s)
        pinned = await client.post(
            f"{s.base}/{ws['id']}/inputs",
            json={"external": {"source": "https://example.org/x.csv"}},
            headers=s.headers,
        )
        source = pinned.json()["data"]
        built = await make_object(
            harness, ws["id"], "finding", based_on=[objects.ref("external", source["object_id"], 1)]
        )
        unpinned = await client.delete(
            f"{s.base}/{ws['id']}/inputs/{source['id']}", headers=s.headers
        )
        assert unpinned.status_code == 200, unpinned.text
        async with study_writes(harness.app.state) as db:
            await append_record(
                db,
                UUID(ws["id"]),
                kind="seal.decided",
                payload={"summary": "Sealed."},
                actor_kind="user",
                actor_user_id=None,
            )
        sess = await agent_session(client, s, ws["id"])
        await turn(harness, client, s, ws["id"], sess["id"])

    rows = await records(harness, ws["id"])
    (made,) = [r for r in rows if r.object_id == built["id"] and r.kind == "object.committed"]
    assert made.labels == [objects.EXTERNAL]
    (done,) = [r for r in rows if r.kind == "message.done"]
    assert done.payload["claim"] == "exploratory"


async def test_an_external_label_written_before_the_core_spoke_english_still_counts(
    harness: Harness,
):
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s)
    async with study_writes(harness.app.state) as db:
        row = await db.get(Workspace, UUID(ws["id"]))
        await objects.create_object(
            db, row, object_kind="finding", data={"n": 1}, status="committed",
            actor_kind="agent", actor_user_id=None, labels=["nguồn ngoài, chưa kiểm"],
        )  # fmt: skip
    async with study_reads(harness.app.state) as db:
        assert await objects.labelled(db, UUID(ws["id"]), *objects.EXTERNAL_LABELS)
        assert not await objects.labelled(db, UUID(ws["id"]), "another label")


async def test_an_object_is_marked_stale_once_for_an_input_replaced_twice(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        a = await workspace(client, s, name="A")
        b = await workspace(client, s, kind="question", name="B")
        v1 = await make_object(harness, a["id"], "dataset_version")
        await client.post(
            f"{s.base}/{b['id']}/inputs",
            json={"object_id": v1["id"], "version": 1},
            headers=s.headers,
        )
        question = await make_object(harness, b["id"], "question", based_on=[v1])
        await make_object(harness, a["id"], "dataset_version", object_id=v1["id"])
        await make_object(harness, a["id"], "dataset_version", object_id=v1["id"])

    stale = [
        r for r in await records(harness, b["id"])
        if r.kind == "object.stale" and r.object_id == question["id"]
    ]  # fmt: skip
    assert len(stale) == 1


async def test_a_new_version_marks_no_input_of_another_study_stale(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        a = await workspace(client, s, name="A")
        dataset = await make_object(harness, a["id"], "dataset_version")
        other = await create_project(client, s.session)
        made = await client.post(
            f"{PROJECTS}/{other['id']}/workspaces",
            json={"kind": "question", "name": "Other"},
            headers=s.headers,
        )
        assert made.status_code == 201, made.text
        elsewhere = made.json()["data"]
        # an input of the other Study that carries the same object id
        async with study_writes(harness.app.state) as db:
            db.add(
                WorkspaceInput(
                    workspace_id=UUID(elsewhere["id"]),
                    object_id=dataset["id"],
                    version=1,
                    external=False,
                )
            )
        await make_object(harness, a["id"], "dataset_version", object_id=dataset["id"])

    kinds = [r.kind for r in await records(harness, elsewhere["id"])]
    assert kinds == ["workspace.created"]


async def test_two_workspaces_do_not_wait_for_each_other(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client, steps=[])
        first = UUID((await workspace(client, s))["id"])
        second = UUID((await workspace(client, s))["id"])

        async def write(workspace_id: UUID) -> None:
            async with study_writes(harness.app.state, workspace_id) as db:
                await append_record(
                    db,
                    workspace_id,
                    kind="note",
                    payload={},
                    actor_kind="user",
                    actor_user_id=None,
                )

        async with study_writes(harness.app.state, first):
            await asyncio.wait_for(write(second), timeout=5)
            waiting = asyncio.create_task(write(first))
            done, _ = await asyncio.wait({waiting}, timeout=0.2)
            assert not done  # one Workspace still writes one at a time
        await asyncio.wait_for(waiting, timeout=5)
