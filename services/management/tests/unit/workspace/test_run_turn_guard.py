from types import SimpleNamespace
from uuid import uuid4

import pytest
import pytest_asyncio
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from management.core.errors import APIError
from management.workspace.design import assistant
from management.workspace.models import AgentSession, StudyRecord, Workspace
from management.workspace.run_scope import requested_run
from management.workspace.turns import set_running


@pytest_asyncio.fixture
async def state():
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:", connect_args={"check_same_thread": False}
    )
    async with engine.begin() as conn:
        for table in (Workspace.__table__, AgentSession.__table__, StudyRecord.__table__):
            await conn.run_sync(table.create)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    app = SimpleNamespace(session_factory=factory)
    project, workspace, user, session = (uuid4() for _ in range(4))
    async with factory() as db:
        db.add(Workspace(id=workspace, project_id=project, kind="design", name="Test"))
        db.add(
            AgentSession(
                id=session,
                workspace_id=workspace,
                run_id="a",
                role="assistant",
                status="idle",
                created_by=user,
                design_id="design",
                turn_id="old",
                design_step="S1",
                design_base_seq=7,
            )
        )
        await db.commit()
    yield app, project, workspace, user, session
    await engine.dispose()


async def add_run(app, project, workspace, run, seq):
    async with app.session_factory() as db:
        db.add(
            StudyRecord(
                study_id=project,
                workspace_id=workspace,
                seq=seq,
                kind="run.started",
                object_kind="workspace.run",
                object_id=run,
                payload={"data": {"number": seq}},
                actor_kind="user",
                record_sha256="x" * 64,
            )
        )
        await db.commit()


async def snapshot(app, session):
    async with app.session_factory() as db:
        row = await db.get(AgentSession, session)
        return (
            row.status,
            row.turn_id,
            row.design_step,
            row.design_base_seq,
            await db.scalar(select(func.count()).select_from(AgentSession)),
            await db.scalar(
                select(func.count())
                .select_from(StudyRecord)
                .execution_options(include_all_runs=True)
            ),
        )


@pytest.mark.parametrize("case", ["missing", "ambiguous", "stale"])
async def test_rejected_turn_and_design_session_do_not_mutate(state, case):
    app, project, workspace, user, session = state
    if case != "missing":
        await add_run(app, project, workspace, "a", 1)
    if case == "ambiguous":
        await add_run(app, project, workspace, "b", 2)
    token = requested_run.set((workspace, "stale") if case == "stale" else None)
    try:
        before = await snapshot(app, session)
        async with app.session_factory() as db:
            held = await db.get(Workspace, workspace)
        for action in (
            lambda: set_running(
                app,
                workspace,
                session,
                waiting=False,
                design_step="S2",
                design_base_seq=8,
                run_actor=user,
                run_title="ask",
            ),
            lambda: assistant.session_for(app, held, user, "another"),
        ):
            with pytest.raises(APIError) as exc:
                await action()
            assert exc.value.code == ("RUN_MISMATCH" if case == "stale" else "RUN_ID_REQUIRED")
            assert await snapshot(app, session) == before
    finally:
        requested_run.reset(token)


async def test_selected_run_can_start_and_updates_only_its_session(state):
    app, project, workspace, user, session = state
    await add_run(app, project, workspace, "a", 1)
    await add_run(app, project, workspace, "b", 2)
    token = requested_run.set((workspace, "a"))
    try:
        row = await set_running(
            app,
            workspace,
            session,
            waiting=False,
            design_step="S2",
            design_base_seq=8,
            run_actor=user,
            run_title="ask",
        )
        assert row.status == "running" and row.turn_id != "old"
        assert (row.design_step, row.design_base_seq) == ("S2", 8)
        assert (await snapshot(app, session))[-2:] == (1, 2)
    finally:
        requested_run.reset(token)


async def test_stopped_after_preflight_creates_no_design_session(state, monkeypatch):
    from management.workspace import turns

    app, project, workspace, user, session = state
    await add_run(app, project, workspace, "a", 1)
    async with app.session_factory() as db:
        held = await db.get(Workspace, workspace)

    async def stop(_app, db, _project):
        db.add(
            StudyRecord(
                study_id=project,
                workspace_id=workspace,
                seq=2,
                kind="run.finished",
                object_kind="workspace.run",
                object_id="a",
                payload={},
                actor_kind="user",
                record_sha256="x" * 64,
            )
        )
        await db.commit()

    monkeypatch.setattr(turns, "ensure_turn_allowed", stop)
    token = requested_run.set((workspace, "a"))
    try:
        with pytest.raises(APIError) as exc:
            await assistant.start(app, held, None, user, "ask", design_id="new")
        assert exc.value.code == "RUN_MISMATCH"
        assert (await snapshot(app, session))[-2:] == (1, 2)
    finally:
        requested_run.reset(token)


async def test_two_design_runs_start_with_independent_sessions(state, monkeypatch):
    import asyncio

    from management.workspace import turns

    app, project, workspace, user, existing = state
    await add_run(app, project, workspace, "a", 1)
    await add_run(app, project, workspace, "b", 2)
    async with app.session_factory() as db:
        held = await db.get(Workspace, workspace)

    async def noop(*args, **kwargs):
        return None

    monkeypatch.setattr(turns, "ensure_turn_allowed", noop)
    monkeypatch.setattr(turns, "make_runtime", noop)
    monkeypatch.setattr(assistant, "agent_model", noop)
    monkeypatch.setattr(
        turns,
        "turns_of",
        lambda _app: SimpleNamespace(busy=lambda _id: False, start=lambda *args, **kwargs: None),
    )

    async def launch(run):
        token = requested_run.set((workspace, run))
        try:
            return await assistant.start(
                app, held, None, user, "ask", design_id="design", step="S2", base_seq=8
            )
        finally:
            requested_run.reset(token)

    first, second = await asyncio.gather(launch("a"), launch("b"))
    assert first[1] == existing and second[1] != existing
    async with app.session_factory() as db:
        rows = (await db.scalars(select(AgentSession))).all()
        assert {(row.run_id, row.status, row.design_step) for row in rows} == {
            ("a", "running", "S2"),
            ("b", "running", "S2"),
        }
