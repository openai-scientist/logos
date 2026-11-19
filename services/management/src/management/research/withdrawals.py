"""Pause live runs when something they run on is withdrawn, read from the domain outbox.

A revoked model key (`CredentialRevoked`) or a revoked data-use grant (`DataUseChanged`,
state `revoked`) stops new stages and resumes at once; this reader also pauses the stages
already on an engine, which hold the key in memory and the dataset on disk. It reads the outbox
after its cursor, pauses first and moves the cursor after, so a crash in between repeats the
pause (a paused run is skipped) and never loses it.
"""

import asyncio
import logging
from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import select

from management.db.outbox import DomainEventCursor, read_after
from management.research.models import CredentialVersion
from management.research.orchestrator import live_runs, pause_for_withdrawal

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
                work.append((await live_runs(db), *KEY_REVOKED))
            elif event.type == "DataUseChanged" and event.payload.get("state") == "revoked":
                runs = await live_runs(
                    db, project_id=event.project_id, dataset_id=UUID(event.payload["dataset_id"])
                )
                work.append((runs, *GRANT_REVOKED))
    if not events:
        return 0
    paused = 0
    for run_ids, code, message in work:
        if run_ids:
            paused += await pause_for_withdrawal(app_state, run_ids, code, message)
    async with app_state.session_factory() as db:
        cursor = await db.get(DomainEventCursor, CONSUMER, with_for_update=True)
        if cursor is None:
            cursor = DomainEventCursor(consumer=CONSUMER, last_seq=0)
            db.add(cursor)
        cursor.last_seq = max(cursor.last_seq, events[-1].seq)
        cursor.updated_at = datetime.now(UTC)
        await db.commit()
    return paused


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
