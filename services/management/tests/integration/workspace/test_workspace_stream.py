"""The live stream of a Workspace: history then new records by seq, live text, reconnecting
with Last-Event-ID, keep-alives, and who may open it."""

from agents.testing import assistant_message, function_call

from tests.helpers.harness import Harness
from tests.helpers.identity import login
from tests.integration.workspace.helpers import (
    agent_session,
    open_stream,
    records,
    settle,
    study,
    turn,
    workspace,
)


async def test_the_stream_sends_history_then_live_records_and_text(harness: Harness):
    async with harness.client() as client:
        s = await study(
            harness,
            client,
            steps=[
                [function_call("summarize", {"column": "age"}, call_id="c1")],
                [assistant_message("There are 120 rows.")],
            ],
        )
        ws = await workspace(client, s)
        sess = await agent_session(client, s, ws["id"])
        path = f"{s.base}/{ws['id']}/events"
        async with open_stream(harness, client, path) as (started, stream):
            assert started["status"] == 200
            assert await stream.frame() == "retry: 3000"
            assert (await stream.record())[0] == 1  # workspace.created, from the table
            sent = await client.post(
                f"{s.base}/{ws['id']}/sessions/{sess['id']}/turns",
                json={"text": "count"},
                headers=s.headers,
            )
            assert sent.status_code == 202
            frames, seqs = [], []
            while True:
                frame = await stream.frame()
                frames.append(frame.split("\n", 1)[0])
                if frame.startswith("event: record"):
                    seqs.append(int(frame.split("\nid: ", 1)[1].split("\n", 1)[0]))
                    if '"turn.finished"' in frame:
                        break
            await settle(harness)

    assert seqs == list(range(2, 2 + len(seqs)))  # no gap, no repeat
    assert "event: delta" in frames
    first_delta = frames.index("event: delta")
    # the Run the turn opened, then the turn and tool events and the tool's exposure, came first
    assert frames[:first_delta].count("event: record") == 5


async def test_reconnecting_with_last_event_id_neither_repeats_nor_skips(harness: Harness):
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
        last = len(await records(harness, ws["id"]))
        path = f"{s.base}/{ws['id']}/events"
        async with open_stream(harness, client, path, {"Last-Event-ID": "3"}) as (_, stream):
            assert await stream.frame() == "retry: 3000"
            got = [(await stream.record())[0] for _ in range(last - 3)]
            # a record written while connected comes next, once
            s.model.extend([[assistant_message("again")]])
            await client.post(
                f"{s.base}/{ws['id']}/sessions/{sess['id']}/turns",
                json={"text": "again"},
                headers=s.headers,
            )
            got.append((await stream.record())[0])
            await settle(harness)

    assert got == list(range(4, last + 2))


async def test_someone_outside_the_project_gets_no_stream(harness: Harness):
    async with harness.client() as client, harness.client() as outsider:
        s = await study(harness, client)
        ws = await workspace(client, s)
        await login(harness, outsider, uid="outsider", email="outsider@example.com")
        response = await outsider.get(f"{s.base}/{ws['id']}/events")
        listed = await outsider.get(s.base)
    assert response.status_code == 404
    assert listed.status_code == 404


async def test_the_stream_ends_when_the_member_is_removed(harness: Harness, monkeypatch):
    from tests.helpers.projects import add_member, remove

    monkeypatch.setattr("management.workspace.router.KEEP_ALIVE_SECONDS", 0.1)
    async with harness.client() as client, harness.client() as member:
        s = await study(harness, client)
        ws = await workspace(client, s)
        await login(harness, member, uid="member", email="member@example.com")
        joined = await add_member(
            client, s.session, s.project["id"], "member@example.com", "researcher"
        )
        async with open_stream(harness, member, f"{s.base}/{ws['id']}/events") as (_, stream):
            assert await stream.frame() == "retry: 3000"
            await stream.record()
            assert await stream.frame() == ": keep-alive"
            removed = await remove(client, s.session, s.project["id"], joined["id"])
            assert removed.status_code == 200
            frame = await stream.frame()
            while frame.startswith(": keep-alive"):
                frame = await stream.frame()
            assert frame.startswith("event: session-ended")
            assert '"code":"NOT_FOUND"' in frame
