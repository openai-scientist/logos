"""What a project delete and the retention days leave behind in the engines and the AI PI."""

from datetime import datetime
from uuid import UUID

from sqlalchemy import func, select, update

from management.audit.models import AuditEvent
from management.research.models import (
    OVERSIGHT_TARGET,
    PendingPurge,
    PiConsultation,
    ResearchRun,
    StageRun,
)
from management.research.purges import purge_pending
from tests.helpers.pi_env import pi_env
from tests.helpers.projects import PROJECTS


async def _purge_rows(harness) -> set[tuple[str, str]]:
    async with harness.factory() as db:
        rows = await db.execute(select(PendingPurge.engine_key, PendingPurge.engine_run_id))
        return set(rows)


async def _end_runs(harness, project_id: UUID, *, finished_at: datetime | None = None) -> None:
    async with harness.factory() as db:
        await db.execute(
            update(ResearchRun)
            .where(ResearchRun.project_id == project_id)
            .values(status="completed", pipeline_key=None, finished_at=finished_at)
        )
        await db.commit()


async def test_a_deleted_project_has_every_engine_run_and_consultation_deleted(tmp_path):
    async with pi_env(tmp_path, "auto") as env:
        await env.settle_charter()
        hypothesis = env.fakes["hypothesis"]
        (engine_run_id,) = hypothesis.states
        project_id = UUID(env.project["id"])
        consultation_ids = {r.consultation_id for r in env.pi.requests}
        assert consultation_ids
        await _end_runs(env.harness, project_id)

        deleted = await env.client.delete(f"{PROJECTS}/{env.project['id']}", headers=env.csrf())
        assert deleted.status_code == 200, deleted.text

        # The project is gone from the Platform; the services still hold their copies until swept.
        expected = {("hypothesis", engine_run_id)} | {
            (OVERSIGHT_TARGET, consultation_id) for consultation_id in consultation_ids
        }
        assert await _purge_rows(env.harness) == expected
        assert engine_run_id in hypothesis.states and env.pi.deleted == []
        async with env.harness.factory() as db:
            assert await db.scalar(select(func.count()).select_from(ResearchRun)) == 0
            assert await db.scalar(select(func.count()).select_from(StageRun)) == 0
            assert await db.scalar(select(func.count()).select_from(PiConsultation)) == 0
            event = await db.scalar(
                select(AuditEvent).where(AuditEvent.action == "project.deleted")
            )
            created = await db.scalar(
                select(AuditEvent).where(AuditEvent.action == "project.created")
            )
        assert event.project_id == project_id and event.details == {}
        assert created.project_id == project_id and created.details == {}

        await purge_pending(env.harness.app.state)
        assert hypothesis.deleted == [engine_run_id] and hypothesis.states == {}
        assert set(env.pi.deleted) == consultation_ids
        assert await _purge_rows(env.harness) == set()
