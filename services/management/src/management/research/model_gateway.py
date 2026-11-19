"""Leases for the model gateway: what an engine holds instead of a provider key.

A run request names the gateway as each role's ``base_url`` and a lease token as its ``api_key``.
The gateway (``router/model_gateway.py``) finds the lease by the token's hash and checks the run
again on every call, so nothing an engine keeps can outlive a pause, a revoked key, a withdrawn
data-use grant or the end of its stage.
"""

import hashlib
import secrets
from datetime import UTC, datetime, timedelta

from logos_contract import Models
from pydantic import SecretStr
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.datasets.governance import versions_allowed
from management.research.cost_ledger import record_stage_usage
from management.research.model_profiles import role_config
from management.research.models import (
    FINISHED_RUN_STATUSES,
    ModelLease,
    ResearchRun,
    StageRun,
)
from management.research.stage_runs import pause_running_stage_over_budget, recompute_run_tokens

GATEWAY_PATH = "/model-gateway"
ROLES = ("stage", "review", "vision")
#: A stage in one of these states makes no more model calls.
CLOSED_STAGES = frozenset({"ACCEPTED", "FAILED", "STOPPED", "SUPERSEDED"})


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def gateway_base(settings) -> str:
    base = (settings.engine_callback_base_url or settings.public_base_url).rstrip("/")
    return f"{base}{settings.api_prefix}{GATEWAY_PATH}"


async def lease_models(db: AsyncSession, settings, stage: StageRun, run, models: Models) -> Models:
    """The run request's models with the gateway and a fresh lease token in place of each key.

    The provider, model and extra stay, so what the engine records and checks is unchanged."""
    if not settings.model_gateway_enabled:
        return models
    expires = datetime.now(UTC) + timedelta(seconds=settings.model_gateway_lease_ttl_seconds)
    leased = {}
    for role in ROLES:
        config = getattr(models, role, None)
        if config is None:
            continue
        token = secrets.token_urlsafe(32)
        db.add(
            ModelLease(
                token_sha256=token_hash(token),
                stage_run_id=stage.id,
                research_run_id=run.id,
                project_id=run.project_id,
                role=role,
                expires_at=expires,
            )
        )
        leased[role] = config.model_copy(
            update={"base_url": f"{gateway_base(settings)}/{role}", "api_key": SecretStr(token)}
        )
    await db.flush()
    return models.model_copy(update=leased)


class LeaseRefused(Exception):
    def __init__(self, status: int, code: str, message: str, *, revoke: bool = False):
        super().__init__(message)
        self.status, self.code, self.message, self.revoke = status, code, message, revoke


def _aware(value: datetime) -> datetime:
    return value if value.tzinfo else value.replace(tzinfo=UTC)


async def admit_call(db: AsyncSession, app_state, token: str, role: str):
    """The lease and the role's real model config for one call, or ``LeaseRefused``."""
    lease = await db.scalar(
        select(ModelLease).where(ModelLease.token_sha256 == token_hash(token)).with_for_update()
    )
    now = datetime.now(UTC)
    if lease is None or lease.role != role:
        raise LeaseRefused(401, "invalid_api_key", "This model lease is not known")
    if lease.revoked_at is not None or _aware(lease.expires_at) <= now:
        raise LeaseRefused(401, "invalid_api_key", "This model lease has ended")
    stage = await db.get(StageRun, lease.stage_run_id)
    run = await db.get(ResearchRun, lease.research_run_id)
    if stage is None or run is None or stage.status in CLOSED_STAGES:
        raise LeaseRefused(403, "stage_closed", "The stage of this lease has ended", revoke=True)
    if run.status in FINISHED_RUN_STATUSES or run.status in ("paused", "stopped"):
        raise LeaseRefused(403, "run_not_active", f"The run is {run.status}")
    used = (run.dataset_version_id, run.validation_dataset_version_id)
    if not await versions_allowed(db, run.project_id, used):
        raise LeaseRefused(403, "data_use_denied", "The run's data has no data-use grant in force")
    try:
        config = await role_config(db, app_state.secret_box, role)
    except Exception as exc:  # noqa: BLE001 - any refusal of the key ends this call closed
        raise LeaseRefused(403, "credential_unavailable", "The model key is not available") from exc
    ttl = timedelta(seconds=app_state.settings.model_gateway_lease_ttl_seconds)
    lease.expires_at, lease.last_used_at = now + ttl, now
    return lease, config


async def book_call(db: AsyncSession, lease_id, usage: dict | None):
    """Count one answered call on its lease and book the stage's tokens from the gateway's own
    counts. Returns the stage to pause when the run went past its budget, else None."""
    lease = await db.get(ModelLease, lease_id)
    if lease is None:
        return None
    # Lock as the engine callbacks do: the run, then the stage, then the lease.
    run = await db.get(ResearchRun, lease.research_run_id, with_for_update=True)
    stage = await db.get(StageRun, lease.stage_run_id, with_for_update=True)
    lease = await db.get(ModelLease, lease_id, with_for_update=True, populate_existing=True)
    lease.calls += 1
    if not isinstance(usage, dict):
        return None
    lease.input_tokens += max(int(usage.get("prompt_tokens") or 0), 0)
    lease.output_tokens += max(int(usage.get("completion_tokens") or 0), 0)
    await db.flush()
    rows = await db.execute(
        select(
            ModelLease.role, func.sum(ModelLease.input_tokens), func.sum(ModelLease.output_tokens)
        )
        .where(ModelLease.stage_run_id == stage.id)
        .group_by(ModelLease.role)
    )
    totals = {role: (int(i or 0), int(o or 0)) for role, i, o in rows.all()}
    stage.tokens_used = max(stage.tokens_used, sum(i + o for i, o in totals.values()))
    await recompute_run_tokens(db, run)
    await record_stage_usage(
        db, run, stage, source_seq=0, usage=totals, tag=f"gateway:{lease.id}:{lease.calls}"
    )
    if stage.status == "RUNNING":
        return await pause_running_stage_over_budget(db, run)
    return None
