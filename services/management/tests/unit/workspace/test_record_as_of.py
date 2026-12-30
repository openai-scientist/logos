from uuid import uuid4

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.pool import StaticPool

from management.workspace.models import StudyRecord
from management.workspace.record import as_of


async def test_a_record_is_read_as_it_was_when_it_was_handed_on():
    """The points an earlier Workspace answered are read of the version it handed on."""
    engine = create_async_engine(
        "sqlite+aiosqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )
    source, other, study = uuid4(), uuid4(), uuid4()
    async with engine.begin() as made:
        await made.run_sync(StudyRecord.__table__.create)
    async with AsyncSession(engine) as db:
        db.add_all(
            StudyRecord(study_id=study, workspace_id=w, seq=n, kind="x", refs=[], based_on=[],
                        labels={}, payload={}, actor_kind="user", record_sha256="0")
            for w in (source, other) for n in (1, 2, 3)
        )  # fmt: skip
        await db.flush()
        last = select(func.max(StudyRecord.seq)).where(StudyRecord.workspace_id == source)
        with as_of(db, source, 2):
            rows = list(await db.scalars(select(StudyRecord)))
            assert await db.scalar(last) == 2
        assert len(rows) == 5  # another Workspace is read whole
        assert await db.scalar(last) == 3
    await engine.dispose()
