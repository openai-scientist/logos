"""The turns of readers and critics on the record: beside the assistant's, never in its place."""

from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from management.db.base import Base
from management.workspace import continuity, runs, waiting
from management.workspace.models import AgentSession, StudyRecord, Workspace
from management.workspace.record import append_record, study_reads, study_writes
from management.workspace.turns import continuation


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


async def test_many_calls_of_the_readers_leave_the_assistants_turn_in_view(app):
    await write(
        app,
        ("turn.started", "assistant", "main", {"text": "find a question"}),
        ("tool.started", "assistant", "main", {"call_id": "c", "title": "Read each apart"}),
        *(("tool.started", "reader", "r", {"call_id": str(n)}) for n in range(610)),
        ("job.queued", None, None, {"job_id": "j"}),
    )
    async with study_reads(app, app.here) as db:
        rows = await waiting._rows(db, app.here)
    assert [r.kind for r in rows] == ["turn.started", "tool.started", "job.queued"]
    told = await continuation(app, app.here, "go on")
    assert "find a question" in told and "Read each apart" in told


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


def test_a_reader_is_told_the_conditions_the_assistant_is_told():
    run = SimpleNamespace(number=1, data={"title": "R", "conditions": ["no preprints"]})
    told = runs.conditions_text(run)
    assert "- no preprints" in told and told in runs.instructions_for(run)
    assert runs.conditions_text(None) is None
