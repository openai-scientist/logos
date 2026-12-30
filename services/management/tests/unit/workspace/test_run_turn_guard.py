from types import SimpleNamespace
from uuid import uuid4

import pytest
import pytest_asyncio
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from management.core.errors import APIError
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
async def test_a_rejected_turn_writes_nothing(state, case):
    app, project, workspace, user, session = state
    if case != "missing":
        await add_run(app, project, workspace, "a", 1)
    if case == "ambiguous":
        await add_run(app, project, workspace, "b", 2)
    token = requested_run.set((workspace, "stale") if case == "stale" else None)
    try:
        before = await snapshot(app, session)
        with pytest.raises(APIError) as exc:
            await set_running(
                app, workspace, session, waiting=False, run_actor=user, run_title="ask"
            )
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
            run_actor=user,
            run_title="ask",
        )
        assert row.status == "running" and row.turn_id != "old"
        assert (await snapshot(app, session))[-2:] == (1, 2)
    finally:
        requested_run.reset(token)
