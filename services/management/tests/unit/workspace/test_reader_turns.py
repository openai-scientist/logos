"""The turns of readers and critics on the record: beside the assistant's, never in its place."""

from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from management.db.base import Base
from management.workspace import continuity
from management.workspace.models import AgentSession, StudyRecord, Workspace
from management.workspace.record import append_record, study_reads, study_writes


@pytest.fixture
async def app():
    engine = create_async_engine(
        "sqlite+aiosqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )
    async with engine.begin() as db:
        await db.run_sync(Base.metadata.create_all)
    state = SimpleNamespace(session_factory=async_sessionmaker(engine, expire_on_commit=False))
    state.here = uuid4()
    async with state.session_factory() as db:
        db.add(Workspace(id=state.here, project_id=uuid4(), kind="question", name="W"))
        await db.commit()
    yield state
    await engine.dispose()


async def write(app, *events):
    async with study_writes(app, app.here) as db:
        for kind, role, turn, more in events:
            await append_record(
                db, app.here, kind=kind, actor_kind="agent", actor_user_id=None,
                payload={"turn_id": turn, "role": role, **more},
            )  # fmt: skip


async def test_a_restart_ends_the_turns_that_ran_under_a_call(app):
    async with app.session_factory() as db:
        db.add(AgentSession(workspace_id=app.here, role="critic", turn_id="own"))
        await db.commit()
    await write(
        app,
        ("turn.started", "assistant", "main", {}),
        ("turn.started", "reader", "open", {}),
        ("turn.started", "critic", "review", {}),
        ("turn.started", "critic", "own", {}),  # a session's: ended with its session
        ("turn.started", "reader", "over", {}),
        ("turn.finished", "reader", "over", {"status": "done"}),
    )
    for _ in range(2):  # the second start finds nothing to end
        await continuity._end_turns_under(app)
    async with study_reads(app, app.here) as db:
        ends = await db.scalars(
            select(StudyRecord.payload).where(StudyRecord.kind == "turn.finished")
        )
        cut = {p["turn_id"]: p["reason"] for p in ends if p["status"] == "interrupted"}
    assert cut == dict.fromkeys(("open", "review"), continuity.RESTARTED)
