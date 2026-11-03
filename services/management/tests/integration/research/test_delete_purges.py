"""What a project delete and the retention days leave behind in the engines and the AI PI."""

from datetime import UTC, datetime, timedelta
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
from management.research.purges import purge_pending, queue_retention_purges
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


async def test_an_engine_that_is_down_keeps_its_purge_for_the_next_sweep(tmp_path):
    async with pi_env(tmp_path, "auto") as env:
        await env.settle_charter()
        hypothesis = env.fakes["hypothesis"]
        (engine_run_id,) = hypothesis.states
        await _end_runs(env.harness, UUID(env.project["id"]))
        deleted = await env.client.delete(f"{PROJECTS}/{env.project['id']}", headers=env.csrf())
        assert deleted.status_code == 200, deleted.text

        hypothesis.set_unreachable(True)
        await purge_pending(env.harness.app.state)
        assert await _purge_rows(env.harness) == {("hypothesis", engine_run_id)}
        assert env.pi.deleted  # the PI was reachable and finished its part
        assert engine_run_id in hypothesis.states

        hypothesis.set_unreachable(False)
        await purge_pending(env.harness.app.state)
        assert await _purge_rows(env.harness) == set()
        assert hypothesis.deleted == [engine_run_id]


async def test_a_service_that_does_not_know_the_run_counts_as_done(tmp_path):
    async with pi_env(tmp_path, "auto") as env:
        await env.settle_charter()
        hypothesis = env.fakes["hypothesis"]
        (engine_run_id,) = hypothesis.states
        await _end_runs(env.harness, UUID(env.project["id"]))
        del hypothesis.states[engine_run_id]  # the engine volume was lost
        await env.client.delete(f"{PROJECTS}/{env.project['id']}", headers=env.csrf())

        await purge_pending(env.harness.app.state)
        assert await _purge_rows(env.harness) == set()
        assert hypothesis.deleted == []


async def test_retention_purges_only_the_engine_runs_older_than_the_setting(tmp_path):
    async with pi_env(tmp_path, "auto") as env:
        await env.settle_charter()
        hypothesis = env.fakes["hypothesis"]
        (old_engine_run,) = hypothesis.states
        project_id = UUID(env.project["id"])
        now = datetime.now(UTC)
        await _end_runs(env.harness, project_id, finished_at=now - timedelta(days=91))
        async with env.harness.factory() as db:
            old = await db.scalar(select(StageRun).where(StageRun.engine_run_id == old_engine_run))
            run = await db.get(ResearchRun, old.research_run_id)
            newer = ResearchRun(
                project_id=project_id,
                created_by_user_id=run.created_by_user_id,
                research_case=run.research_case,
                token_budget=run.token_budget,
                status="completed",
                finished_at=now - timedelta(days=89),
            )
            unfinished = ResearchRun(
                project_id=project_id,
                created_by_user_id=run.created_by_user_id,
                research_case=run.research_case,
                token_budget=run.token_budget,
                status="stopped",
                finished_at=None,
            )
            db.add_all([newer, unfinished])
            await db.flush()
            for kept_run, engine_run in ((newer, "run-newer"), (unfinished, "run-unfinished")):
                db.add(
                    StageRun(
                        research_run_id=kept_run.id,
                        stage_key="hypothesis",
                        engine_key="hypothesis",
                        engine_run_id=engine_run,
                        status="COMPLETED",
                    )
                )
            await db.commit()

        assert await queue_retention_purges(env.harness.app.state) == 1
        assert await _purge_rows(env.harness) == {("hypothesis", old_engine_run)}
        assert await queue_retention_purges(env.harness.app.state) == 0  # queued once

        await purge_pending(env.harness.app.state)
        assert hypothesis.deleted == [old_engine_run] and hypothesis.states == {}
        async with env.harness.factory() as db:
            rows = {
                row.engine_run_id: row.engine_purged_at
                for row in await db.scalars(select(StageRun))
            }
        # The Platform record stays; only the stage run that was sent to the engine is marked.
        assert rows["run-newer"] is None and rows["run-unfinished"] is None
        assert rows[old_engine_run] is not None
        assert await queue_retention_purges(env.harness.app.state) == 0

        await env.harness.set_platform(engine_run_retention_days=30)
        assert await queue_retention_purges(env.harness.app.state) == 1
        assert await _purge_rows(env.harness) == {("hypothesis", "run-newer")}
