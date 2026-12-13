"""The cloud worker: the one runner of the Platform, which computes the jobs of stored files.

It proves who it is with the Platform's runner service key; the Platform keeps when it last
called, so a queued job can say that nobody is online to run it."""

from datetime import UTC, datetime, timedelta

from fastapi import Request
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.core.security import service_key_matches
from management.runners.models import CloudWorkerSeen


def _aware(moment: datetime) -> datetime:
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)


CLOUD_WORKER = "cloud"


async def mark_cloud_worker_seen(db: AsyncSession) -> None:
    """Record that the cloud worker called the Platform now."""
    now = datetime.now(UTC)
    updated = await db.execute(
        update(CloudWorkerSeen).where(CloudWorkerSeen.name == CLOUD_WORKER).values(last_seen_at=now)
    )
    if updated.rowcount == 0:
        db.add(CloudWorkerSeen(name=CLOUD_WORKER, last_seen_at=now))
        try:
            await db.flush()
        except IntegrityError:  # another call recorded it first
            await db.rollback()


async def cloud_worker_online(db: AsyncSession, offline_after_seconds: int) -> bool:
    """True when the cloud worker called the Platform within `offline_after_seconds`."""
    seen = await db.scalar(
        select(CloudWorkerSeen.last_seen_at).where(CloudWorkerSeen.name == CLOUD_WORKER)
    )
    if seen is None:
        return False
    return _aware(seen) >= datetime.now(UTC) - timedelta(seconds=offline_after_seconds)


async def require_cloud_worker(request: Request) -> None:
    """Runner routes take the cloud worker's service key alone. The call marks the worker as
    seen, in its own short transaction: the claim call that follows can wait a long time."""
    state = request.app.state
    key = state.settings.runner_service_key
    if not service_key_matches(
        key.get_secret_value() if key else None, request.headers.get("X-Service-Key")
    ):
        raise APIError(401, "SERVICE_KEY_INVALID", "A valid runner service key is required")
    async with state.session_factory() as db:
        await mark_cloud_worker_seen(db)
        await db.commit()
