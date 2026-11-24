import secrets
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from uuid import UUID

from fastapi import Request
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.core.security import service_key_matches, token_digest
from management.runners.models import CloudWorkerSeen, Runner


@dataclass(frozen=True, slots=True)
class RunnerCaller:
    """Who called a runner route: a local runner, or the cloud worker (`runner_id` is None)."""

    runner_id: UUID | None
    project_id: UUID | None = None


def new_runner_token() -> str:
    return secrets.token_urlsafe(32)


def _aware(moment: datetime) -> datetime:
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)


def is_online(runner: Runner, offline_after_seconds: int, now: datetime | None = None) -> bool:
    """True when the runner is not revoked and called the Platform recently."""
    if runner.revoked_at is not None or runner.last_seen_at is None:
        return False
    now = now or datetime.now(UTC)
    return _aware(runner.last_seen_at) >= now - timedelta(seconds=offline_after_seconds)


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


async def get_runner(db: AsyncSession, project_id: UUID, runner_id: UUID) -> Runner:
    runner = await db.scalar(
        select(Runner).where(Runner.id == runner_id, Runner.project_id == project_id)
    )
    if runner is None:
        raise APIError(
            404,
            "RUNNER_NOT_FOUND",
            "This runner does not exist in the project. List the project's runners and "
            "choose one of them.",
        )
    return runner


def _bearer(request: Request) -> str | None:
    scheme, _, token = request.headers.get("Authorization", "").partition(" ")
    return token.strip() if scheme.lower() == "bearer" and token.strip() else None


async def require_runner_caller(request: Request) -> RunnerCaller:
    """Runner routes take the cloud worker's service key or a local runner's token.

    A call with a valid token marks the runner as seen, in its own short transaction: the
    claim call that follows can wait a long time.
    """
    state = request.app.state
    key = state.settings.runner_service_key
    if service_key_matches(
        key.get_secret_value() if key else None, request.headers.get("X-Service-Key")
    ):
        # In its own short transaction, as for a local runner: the claim that follows can wait.
        async with state.session_factory() as db:
            await mark_cloud_worker_seen(db)
            await db.commit()
        return RunnerCaller(None)
    token = _bearer(request)
    if token is not None:
        async with state.session_factory() as db:
            runner = await db.scalar(
                select(Runner).where(
                    Runner.token_digest == token_digest(token), Runner.revoked_at.is_(None)
                )
            )
            if runner is not None:
                await db.execute(
                    update(Runner)
                    .where(Runner.id == runner.id)
                    .values(last_seen_at=datetime.now(UTC))
                )
                await db.commit()
                return RunnerCaller(runner.id, runner.project_id)
    raise APIError(
        401,
        "SERVICE_KEY_INVALID",
        "A valid service key or an active runner token is required",
    )


async def require_local_runner(request: Request) -> RunnerCaller:
    caller = await require_runner_caller(request)
    if caller.runner_id is None:
        raise APIError(
            403,
            "RUNNER_TOKEN_REQUIRED",
            "Only a local runner can register a dataset. Send the runner token, not the "
            "service key.",
        )
    return caller
