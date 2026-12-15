"""The live stream of a Workspace: history then new records by seq, live text, reconnecting
with Last-Event-ID, keep-alives, and who may open it."""

import importlib.util
from pathlib import Path

import sqlalchemy as sa
from agents.testing import assistant_message, function_call
from alembic.migration import MigrationContext
from alembic.operations import Operations

from management.workspace.models import AgentSession, StudyRecord, Workspace, WorkspaceInput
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
                [assistant_message("Có 120 dòng.")],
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
                json={"text": "đếm"},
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
                json={"text": "lại"},
                headers=s.headers,
            )
            got.append((await stream.record())[0])
            await settle(harness)

    assert got == list(range(4, last + 2))


async def test_a_quiet_stream_sends_keep_alives(harness: Harness, monkeypatch):
    monkeypatch.setattr("management.workspace.router.KEEP_ALIVE_SECONDS", 0.1)
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s)
        async with open_stream(harness, client, f"{s.base}/{ws['id']}/events") as (_, stream):
            assert await stream.frame() == "retry: 3000"
            await stream.record()
            assert await stream.frame() == ": keep-alive"
            assert await stream.frame() == ": keep-alive"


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
            removed = await remove(client, s.session, s.project["id"], joined["id"])
            assert removed.status_code == 200
            frame = await stream.frame()
            while frame.startswith(": keep-alive"):
                frame = await stream.frame()
            assert frame.startswith("event: session-ended")
            assert '"code":"NOT_FOUND"' in frame


def test_the_migration_creates_the_tables_the_models_use_and_goes_back():
    versions = Path(__file__).resolve().parents[3] / "alembic" / "versions"
    loaded = []
    # the tables' own migration, the one that adds the event columns to the record, the one
    # that binds a design assistant session to its design, and the one that gives a Workspace
    # one mode
    for name in (
        "20261208_0107_workspaces_study_record",
        "20261210_0133_study_record_events",
        "20261212_0134_design_agent_sessions",
        "20261215_0139_one_mode_per_workspace",
    ):
        spec = importlib.util.spec_from_file_location(name, versions / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        loaded.append(module)
    engine = sa.create_engine("sqlite://")
    models = (Workspace, WorkspaceInput, AgentSession, StudyRecord)
    with engine.begin() as connection:
        connection.execute(sa.text("PRAGMA foreign_keys=OFF"))
        for parent in ("projects", "users"):
            connection.execute(sa.text(f"CREATE TABLE {parent} (id CHAR(32) PRIMARY KEY)"))
        connection.execute(sa.text(
            "CREATE TABLE config_versions (id CHAR(32) PRIMARY KEY, scope_type VARCHAR(20), "
            "scope_id VARCHAR(100), version INTEGER, \"values\" JSON, digest VARCHAR(64), "
            "created_at DATETIME)"
        ))  # fmt: skip
        with Operations.context(MigrationContext.configure(connection)):
            for migration in loaded:
                migration.upgrade()
        inspector = sa.inspect(connection)
        for model in models:
            table = model.__table__
            columns = {c["name"] for c in inspector.get_columns(table.name)}
            assert columns == {c.name for c in table.columns}, table.name
            indexes = {i["name"] for i in inspector.get_indexes(table.name)}
            assert indexes == {i.name for i in table.indexes}, table.name
        with Operations.context(MigrationContext.configure(connection)):
            for migration in reversed(loaded):
                migration.downgrade()
        assert not {m.__table__.name for m in models} & set(
            sa.inspect(connection).get_table_names()
        )
    engine.dispose()
