"""Deletes rows that only served while they were live: sessions that ended and notices read."""

import asyncio
import logging
from datetime import UTC, datetime, timedelta

from sqlalchemy import delete, or_, select

from management.identity.models import AuthSession
from management.projects.models import Notification

logger = logging.getLogger(__name__)

#: Rows of each kind one pass deletes.
BATCH = 1000


async def prune_spent_rows(app_state) -> int:
    """Delete the rows that ended `spent_row_retention_days` ago; returns how many."""
    cutoff = datetime.now(UTC) - timedelta(days=app_state.settings.spent_row_retention_days)
    spent = (
        (
            AuthSession.id,
            or_(AuthSession.revoked_at < cutoff, AuthSession.absolute_expires_at < cutoff),
        ),
        (Notification.id, Notification.read_at < cutoff),
    )
    removed = 0
    async with app_state.session_factory() as db:
        for key, ended in spent:
            ids = select(key).where(ended).limit(BATCH).scalar_subquery()
            removed += (await db.execute(delete(key.class_).where(key.in_(ids)))).rowcount or 0
        await db.commit()
    return removed


async def prune_forever(app_state, interval: float = 60.0) -> None:
    while True:
        await asyncio.sleep(interval)
        try:
            await prune_spent_rows(app_state)
        except Exception:  # noqa: BLE001 - a failed pass must not stop the next one
            logger.exception("Pruning spent rows failed")
