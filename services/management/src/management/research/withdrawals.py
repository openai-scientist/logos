"""Pause live runs when something they run on is withdrawn, read from the domain outbox.

A revoked model key (`CredentialRevoked`) or a revoked data-use grant (`DataUseChanged`,
state `revoked`) stops new stages and resumes at once; this reader also pauses the stages
already on an engine, which hold the key in memory and the dataset on disk. It reads the outbox
after its cursor, pauses first and moves the cursor after, so a crash in between repeats the
pause (a paused run is skipped) and never loses it.

A project archived with `inflight: stop` (`ProjectLifecycleChanged`) has its runs in progress
stopped here; a stop the engine cannot take now leaves the cursor before that event, so the
next pass tries again (a stopped run is skipped).
"""

import asyncio
import logging
from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import select

from management.db.outbox import DomainEventCursor, read_after
from management.research.models import CredentialVersion, ResearchRun, active_run_filter
from management.research.orchestrator import live_runs, pause_for_withdrawal, stop_research_run

logger = logging.getLogger(__name__)

CONSUMER = "run_withdrawals"
KEY_REVOKED = (
    "CREDENTIAL_UNAVAILABLE",
    "The model key this run used was revoked, so the run was paused. Resume it once an "
    "administrator has saved a new key.",
)
GRANT_REVOKED = (
    "DATA_USE_DENIED",
    "The data-use grant for this run's dataset was revoked, so the run was paused. Resume it "
    "once a Project Manager has approved a new grant.",
)
DATA_NO_LONGER_ALLOWED = (
    "DATA_USE_DENIED",
    "This run's dataset may no longer be used without a data-use grant in force (its "
    "classification was raised or its grant ended), so the run was paused. Resume it once a "
    "Project Manager has approved a grant.",
)


async def pause_runs_without_data_use(app_state) -> int:
    """Pause the live runs whose data may not be used now, whatever changed: a classification
    raised above what needs no grant, a grant that expired, an event this reader missed."""
    async with app_state.session_factory() as db:
        run_ids = await live_runs(db)
    if not run_ids:
        return 0
    return await pause_for_withdrawal(app_state, run_ids, *DATA_NO_LONGER_ALLOWED)


async def apply_withdrawals(app_state, limit: int = 100) -> int:
    """Handle the outbox events after this reader's cursor; returns how many runs it paused."""
    async with app_state.session_factory() as db:
        cursor = await db.get(DomainEventCursor, CONSUMER)
        after = cursor.last_seq if cursor else 0
        events = await read_after(db, after, limit)
        work = []
        for event in events:
            if event.type == "CredentialRevoked":
                if await _key_in_force(db, event.payload.get("role")):
                    continue  # a new key was saved since: nothing to stop
                work.append((event.seq, await live_runs(db), *KEY_REVOKED))
            elif event.type == "DataUseChanged" and event.payload.get("state") == "revoked":
                runs = await live_runs(
                    db, project_id=event.project_id, dataset_id=UUID(event.payload["dataset_id"])
                )
                work.append((event.seq, runs, *GRANT_REVOKED))
    if not events:
        return 0
    paused = 0
    done = events[-1].seq
    for event in events:
        if (
            event.type == "ProjectLifecycleChanged"
            and event.payload.get("state") == "archived"
            and event.payload.get("inflight") == "stop"
            and not await _stop_runs_of(app_state, event)
        ):
            done = event.seq - 1  # try this event again on the next pass
            work = [item for item in work if item[0] < event.seq]
            break
    for _, run_ids, code, message in work:
        if run_ids:
            paused += await pause_for_withdrawal(app_state, run_ids, code, message)
    if done <= after:
        return paused
    async with app_state.session_factory() as db:
        cursor = await db.get(DomainEventCursor, CONSUMER, with_for_update=True)
        if cursor is None:
            cursor = DomainEventCursor(consumer=CONSUMER, last_seq=0)
            db.add(cursor)
        cursor.last_seq = max(cursor.last_seq, done)
        cursor.updated_at = datetime.now(UTC)
        await db.commit()
    return paused


async def _stop_runs_of(app_state, event) -> bool:
    """Stop the archived project's runs still in progress; False when one could not be stopped."""
    async with app_state.session_factory() as db:
        run_ids = list(
            await db.scalars(
                select(ResearchRun.id).where(
                    ResearchRun.project_id == event.project_id, active_run_filter()
                )
            )
        )
    by = event.payload.get("by_user_id")
    stopped_all = True
    for run_id in run_ids:
        async with app_state.session_factory() as db:
            run = await db.get(ResearchRun, run_id, with_for_update=True)
            if run is None or run.status in ("stopped", "completed", "failed"):
                continue
            try:
                await stop_research_run(
                    db,
                    app_state,
                    run,
                    actor="system",
                    user_id=UUID(by) if by else None,
                    reason="The project was archived and its runs in progress were stopped.",
                )
                await db.commit()
            except Exception:  # noqa: BLE001 - kept for the next pass; the others still stop
                await db.rollback()
                logger.exception("Stopping run %s of an archived project failed", run_id)
                stopped_all = False
    return stopped_all


async def _key_in_force(db, role) -> bool:
    newest = await db.scalar(
        select(CredentialVersion.state)
        .where(CredentialVersion.role == role)
        .order_by(CredentialVersion.version.desc())
        .limit(1)
    )
    return newest == "active"


async def withdrawals_forever(app_state, interval: float = 5.0) -> None:
    while True:
        await asyncio.sleep(interval)
        try:
            while await _drain(app_state):
                pass
            await pause_runs_without_data_use(app_state)
        except Exception:  # noqa: BLE001 - the next pass tries again from the same cursor
            logger.exception("Pausing runs after a withdrawal failed")


async def _drain(app_state) -> bool:
    """One batch; True while there may be more events after it."""
    async with app_state.session_factory() as db:
        cursor = await db.get(DomainEventCursor, CONSUMER)
        before = cursor.last_seq if cursor else 0
    await apply_withdrawals(app_state)
    async with app_state.session_factory() as db:
        cursor = await db.get(DomainEventCursor, CONSUMER)
        return cursor is not None and cursor.last_seq > before
