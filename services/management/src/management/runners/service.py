import secrets
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from uuid import UUID

from fastapi import Request
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.core.security import service_key_matches, token_digest
from management.datasets.models import DatasetVersion
from management.node_auth.service import ACCESS_PREFIX, connected_runners, device_for_access_token
from management.runners.models import Runner


@dataclass(frozen=True, slots=True)
class RunnerCaller:
    """Who called a runner route: a local runner by its token, a signed-in Local Node device
    (`device_id`, acting through its approved project connections `runner_ids`), or the cloud
    worker (all None)."""

    runner_id: UUID | None
    project_id: UUID | None = None
    device_id: UUID | None = None
    runner_ids: tuple[UUID, ...] = ()

    @property
    def local(self) -> bool:
        return self.runner_id is not None or self.device_id is not None

    def owners(self) -> list[UUID] | None:
        """The runners whose jobs this caller may take; None for the cloud worker."""
        if self.device_id is not None:
            return list(self.runner_ids)
        return None if self.runner_id is None else [self.runner_id]


def new_runner_token() -> str:
    return secrets.token_urlsafe(32)


async def local_dataset_params(db: AsyncSession, version: DatasetVersion) -> dict[str, object]:
    """Return capabilities for a local dataset, if its runner is still available."""
    if version.storage != "local":
        return {}
    runner = await db.get(Runner, version.runner_id) if version.runner_id is not None else None
    return {
        "runner_capabilities": runner.capabilities if runner else None,
        "signed_local_node": bool(runner and runner.public_key),
    }


def _aware(moment: datetime) -> datetime:
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)


def is_online(runner: Runner, offline_after_seconds: int, now: datetime | None = None) -> bool:
    """True when the runner is not revoked and called the Platform recently."""
    if runner.revoked_at is not None or runner.last_seen_at is None:
        return False
    now = now or datetime.now(UTC)
    return _aware(runner.last_seen_at) >= now - timedelta(seconds=offline_after_seconds)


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
            if token.startswith(ACCESS_PREFIX):
                device = await device_for_access_token(db, token)
                runners = await connected_runners(db, device.id)
                now = datetime.now(UTC)
                device.last_seen_at = now
                await db.execute(
                    update(Runner)
                    .where(Runner.device_id == device.id, Runner.revoked_at.is_(None))
                    .values(last_seen_at=now)
                )
                await db.commit()
                return RunnerCaller(
                    None, None, device_id=device.id, runner_ids=tuple(r.id for r in runners)
                )
            revoked = await db.scalar(
                select(Runner.id).where(
                    Runner.token_digest == token_digest(token), Runner.revoked_at.is_not(None)
                )
            )
            if revoked is not None:
                raise APIError(
                    401,
                    "RUNNER_REVOKED",
                    "This runner was revoked in the project. Pair the Local Node again to "
                    "take new jobs.",
                )
    raise APIError(
        401,
        "SERVICE_KEY_INVALID",
        "A valid service key or an active runner token is required",
    )


async def require_local_runner(request: Request) -> RunnerCaller:
    caller = await require_runner_caller(request)
    if not caller.local:
        raise APIError(
            403,
            "RUNNER_TOKEN_REQUIRED",
            "Only a local runner can register a dataset. Send the runner token, not the "
            "service key.",
        )
    return caller
