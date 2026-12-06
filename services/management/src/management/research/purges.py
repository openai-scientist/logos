"""Deleting what the engines and the AI PI store for a run.

A deleted project writes one ``pending_purges`` row for each stage run and consultation (see
``projects/removal.py``). Retention writes the same rows for the stage runs of a research run that
ended long ago. The sweep works the rows: it asks the service to delete, and drops the row once
the service says the run is gone or does not know it. A service that cannot be reached keeps the
row for the next sweep.
"""

import logging
from datetime import UTC, datetime, timedelta

from sqlalchemy import delete, or_, select

from management.identity.models import AuthSession
from management.projects.legal_holds import held_project_ids
from management.projects.models import Notification
from management.research import gateway
from management.research.engines.client import EngineRejected
from management.research.models import (
    OVERSIGHT_TARGET,
    EngineCommand,
    PendingPurge,
    ResearchRun,
    StageRun,
    active_run_filter,
)
from management.research.pi.client import PIRejected
from management.research.platform_settings import load_platform_settings

logger = logging.getLogger(__name__)

#: Rows one sweep works, so a long list cannot hold the sweep.
BATCH = 50
NOT_FOUND = 404
SPENT_BATCH = 1000


async def queue_retention_purges(app_state) -> int:
    """Queue the stage runs of research runs that ended more than the retention days ago.

    The stage run keeps its record; ``engine_purged_at`` says its engine copy was asked to go, so
    a run is queued once. Returns how many were queued.
    """
    async with app_state.session_factory() as db:
        days = (await load_platform_settings(db)).engine_run_retention_days
        cutoff = datetime.now(UTC) - timedelta(days=days)
        held_projects = await held_project_ids(db)
        stages = list(
            await db.scalars(
                select(StageRun)
                .join(ResearchRun, ResearchRun.id == StageRun.research_run_id)
                .where(
                    StageRun.engine_run_id.is_not(None),
                    StageRun.engine_purged_at.is_(None),
                    StageRun.status.not_in(("PENDING", "RUNNING")),
                    ResearchRun.finished_at.is_not(None),
                    ResearchRun.finished_at < cutoff,
                    ~active_run_filter(),
                    ResearchRun.project_id.not_in(held_projects),
                )
                .limit(BATCH)
            )
        )
        held = set(await db.execute(select(PendingPurge.engine_key, PendingPurge.engine_run_id)))
        for stage in stages:
            if (stage.engine_key, stage.engine_run_id) not in held:
                db.add(PendingPurge(engine_key=stage.engine_key, engine_run_id=stage.engine_run_id))
            stage.engine_purged_at = datetime.now(UTC)
        await db.commit()
    return len(stages)


async def prune_spent_rows(app_state) -> int:
    """Delete rows that only served while they were live: sessions that ended, engine commands
    that settled and notices that were read, `spent_row_retention_days` after that. At most
    `SPENT_BATCH` rows of each kind go per sweep."""
    cutoff = datetime.now(UTC) - timedelta(days=app_state.settings.spent_row_retention_days)
    spent = (
        (
            AuthSession.id,
            or_(AuthSession.revoked_at < cutoff, AuthSession.absolute_expires_at < cutoff),
        ),
        (EngineCommand.id, EngineCommand.settled_at < cutoff),
        (Notification.id, Notification.read_at < cutoff),
    )
    removed = 0
    async with app_state.session_factory() as db:
        for key, ended in spent:
            ids = select(key).where(ended).limit(SPENT_BATCH).scalar_subquery()
            removed += (await db.execute(delete(key.class_).where(key.in_(ids)))).rowcount or 0
        await db.commit()
    return removed


async def _purge(app_state, engine_key: str, target_id: str) -> None:
    """Ask the service to delete one run. Returns when it is gone; raises when it may not be."""
    try:
        if engine_key == OVERSIGHT_TARGET:
            client = app_state.pi_client
            if client is None:
                raise RuntimeError("the PI service is not configured")
            await client.delete(target_id)
        else:
            await gateway.delete_run(app_state, engine_key, target_id)
    except (EngineRejected, PIRejected) as exc:
        if exc.status_code != NOT_FOUND:
            raise


async def purge_pending(app_state) -> int:
    """Work the pending purges. Returns how many were done.

    A service that cannot be reached is asked once per pass, so its rows neither hold the sweep
    nor keep the rows of the other services from their turn.
    """
    async with app_state.session_factory() as db:
        rows = list(
            await db.execute(
                select(
                    PendingPurge.id, PendingPurge.engine_key, PendingPurge.engine_run_id
                ).order_by(PendingPurge.created_at, PendingPurge.id)
            )
        )
        # A hold placed after a purge was queued keeps that purge waiting until it is released.
        held_projects = await held_project_ids(db)
        held_runs = (
            set(
                await db.execute(
                    select(StageRun.engine_key, StageRun.engine_run_id)
                    .join(ResearchRun, ResearchRun.id == StageRun.research_run_id)
                    .where(ResearchRun.project_id.in_(held_projects))
                )
            )
            if held_projects
            else set()
        )
    rows = [row for row in rows if (row[1], row[2]) not in held_runs]
    done = []
    unreachable = set()
    for row_id, engine_key, target_id in rows:
        if len(done) >= BATCH:
            break
        if engine_key in unreachable:
            continue
        try:
            await _purge(app_state, engine_key, target_id)
        except Exception as exc:  # noqa: BLE001 - one service down must not stop the others
            if not isinstance(exc, EngineRejected | PIRejected):
                unreachable.add(engine_key)
            logger.warning(
                "purge of %s %s is kept for the next sweep: %s", engine_key, target_id, exc
            )
            continue
        done.append(row_id)
    if done:
        async with app_state.session_factory() as db:
            await db.execute(delete(PendingPurge).where(PendingPurge.id.in_(done)))
            await db.commit()
    return len(done)
