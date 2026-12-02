"""Leases for the model gateway: what an engine holds instead of a provider key.

A run request names the gateway as each role's ``base_url`` and a lease token as its ``api_key``.
The gateway (``router/model_gateway.py``) finds the lease by the token's hash and checks the run
again on every call, so nothing an engine keeps can outlive a pause, a revoked key, a withdrawn
data-use grant or the end of its stage.
"""

import hashlib
import json
import secrets
from datetime import UTC, datetime, timedelta

import httpx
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
    PiConsultation,
    ResearchRun,
    StageRun,
)
from management.research.stage_runs import pause_running_stage_over_budget, recompute_run_tokens

GATEWAY_PATH = "/model-gateway"
ROLES = ("stage", "review", "vision")
#: The role of a researcher's question about the exploration rows. It is served by the stage
#: model, on the lease of the run's newest stage run, and works after that stage has closed.
EXPLORE_ROLE = "explore"
#: A stage in one of these states makes no more model calls.
CLOSED_STAGES = frozenset({"ACCEPTED", "FAILED", "STOPPED", "SUPERSEDED"})
#: The PI calls a model only while its consultation waits for its answer.
PI_THINKING = frozenset({"queued", "sent"})


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def gateway_base(settings) -> str:
    base = (settings.engine_callback_base_url or settings.public_base_url).rstrip("/")
    return f"{base}{settings.api_prefix}{GATEWAY_PATH}"


async def lease_models(db: AsyncSession, settings, stage: StageRun, run, models: Models) -> Models:
    """The run request's models with the gateway and a fresh lease token in place of each key.

    The provider, model and extra stay, so what the engine records and checks is unchanged."""
    return await _lease(db, settings, run, models, ROLES, stage_run_id=stage.id)


async def lease_exploration(db: AsyncSession, settings, run, stage: StageRun) -> str:
    """A fresh lease token for one exploration question of ``run``. Its tokens are booked to
    ``stage``, so they count in the run's budget as an engine's calls do."""
    token = secrets.token_urlsafe(32)
    db.add(
        ModelLease(
            token_sha256=token_hash(token),
            stage_run_id=stage.id,
            research_run_id=run.id,
            project_id=run.project_id,
            role=EXPLORE_ROLE,
            expires_at=datetime.now(UTC)
            + timedelta(seconds=settings.model_gateway_lease_ttl_seconds),
        )
    )
    await db.flush()
    return token


async def revoke_lease(db: AsyncSession, token: str, reason: str) -> None:
    lease = await db.scalar(select(ModelLease).where(ModelLease.token_sha256 == token_hash(token)))
    if lease is not None and lease.revoked_at is None:
        lease.revoked_at, lease.revoked_reason = datetime.now(UTC), reason


async def lease_pi_models(db: AsyncSession, settings, consultation, run, models):
    """The PI's models (``lead`` is the review model) with a lease of one consultation."""
    return await _lease(
        db, settings, run, models, ("lead",), consultation_id=consultation.id, as_role="review"
    )


def _with_effort(settings, models, roles):
    """The roles' configs carry the Platform's reasoning effort in ``extra``; a profile's own
    value stays."""
    effort = settings.model_reasoning_effort
    if effort is None:
        return models
    changed = {}
    for field in roles:
        config = getattr(models, field, None)
        if config is not None:
            changed[field] = config.model_copy(
                update={"extra": {"reasoning_effort": effort} | config.extra}
            )
    return models.model_copy(update=changed)


async def _lease(db, settings, run, models, roles, *, as_role=None, **owner):
    models = _with_effort(settings, models, roles)
    if not settings.model_gateway_enabled:
        return models
    expires = datetime.now(UTC) + timedelta(seconds=settings.model_gateway_lease_ttl_seconds)
    leased = {}
    for field in roles:
        role = as_role or field
        config = getattr(models, field, None)
        if config is None:
            continue
        token = secrets.token_urlsafe(32)
        db.add(
            ModelLease(
                token_sha256=token_hash(token),
                **owner,
                research_run_id=run.id,
                project_id=run.project_id,
                role=role,
                expires_at=expires,
            )
        )
        leased[field] = config.model_copy(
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


def _inflight(app_state) -> dict[str, set]:
    found = getattr(app_state, "model_gateway_inflight", None)
    if found is None:
        found = app_state.model_gateway_inflight = {}
    return found


def track_call(app_state, key: str, task) -> None:
    _inflight(app_state).setdefault(key, set()).add(task)


def untrack_call(app_state, key: str, task) -> None:
    calls = _inflight(app_state).get(key)
    if calls is not None:
        calls.discard(task)
        if not calls:
            _inflight(app_state).pop(key, None)


def cancel_calls(app_state, engine_run_id: str | None) -> int:
    """Cancel the provider calls in flight for an engine run that is pausing or ending. In this
    process only: each management worker cancels the calls it carries."""
    tasks = _inflight(app_state).pop(engine_run_id, set()) if engine_run_id else set()
    for task in tasks:
        task.cancel()
    return len(tasks)


async def admit_call(db: AsyncSession, app_state, token: str, role: str):
    """The lease, the role's real model config and the key its call is tracked under (the stage's
    engine run, or the consultation), or ``LeaseRefused``."""
    lease = await db.scalar(
        select(ModelLease).where(ModelLease.token_sha256 == token_hash(token)).with_for_update()
    )
    now = datetime.now(UTC)
    if lease is None or lease.role != role:
        raise LeaseRefused(401, "invalid_api_key", "This model lease is not known")
    if lease.revoked_at is not None or _aware(lease.expires_at) <= now:
        raise LeaseRefused(401, "invalid_api_key", "This model lease has ended")
    run = await db.get(ResearchRun, lease.research_run_id)
    if lease.consultation_id is not None:
        # The PI also answers on a finished run (the close consultation): its consultation rules.
        consultation = await db.get(PiConsultation, lease.consultation_id)
        if run is None or consultation is None or consultation.status not in PI_THINKING:
            raise LeaseRefused(
                403, "consultation_closed", "The consultation of this lease has ended", revoke=True
            )
        if run.status == "stopped":
            raise LeaseRefused(403, "run_not_active", "The run is stopped")
        tracked = f"pi:{consultation.id}"
    else:
        stage = await db.get(StageRun, lease.stage_run_id)
        closed = stage is None or stage.status in CLOSED_STAGES
        if stage is None or run is None or (closed and role != EXPLORE_ROLE):
            raise LeaseRefused(
                403, "stage_closed", "The stage of this lease has ended", revoke=True
            )
        if run.status in FINISHED_RUN_STATUSES or run.status in ("paused", "stopped"):
            raise LeaseRefused(403, "run_not_active", f"The run is {run.status}")
        tracked = f"explore:{lease.id}" if role == EXPLORE_ROLE else None
        tracked = tracked or stage.engine_run_id or f"stage:{stage.id}"
    used = (run.dataset_version_id, run.validation_dataset_version_id)
    if not await versions_allowed(db, run.project_id, used):
        raise LeaseRefused(403, "data_use_denied", "The run's data has no data-use grant in force")
    try:
        profile = "stage" if role == EXPLORE_ROLE else role
        config = await role_config(db, app_state.secret_box, profile)
    except Exception as exc:  # noqa: BLE001 - any refusal of the key ends this call closed
        raise LeaseRefused(403, "credential_unavailable", "The model key is not available") from exc
    ttl = timedelta(seconds=app_state.settings.model_gateway_lease_ttl_seconds)
    lease.expires_at, lease.last_used_at = now + ttl, now
    return lease, config, tracked


async def book_call(db: AsyncSession, lease_id, usage: dict | None):
    """Count one answered call on its lease and book the stage's tokens from the gateway's own
    counts. Returns the stage to pause when the run went past its budget, else None."""
    lease = await db.get(ModelLease, lease_id)
    if lease is None:
        return None
    if lease.stage_run_id is None:
        # A PI lease: counted here, charged from the PI's own report of the consultation.
        lease = await db.get(ModelLease, lease_id, with_for_update=True, populate_existing=True)
        lease.calls += 1
        if isinstance(usage, dict):
            lease.input_tokens += max(int(usage.get("prompt_tokens") or 0), 0)
            lease.output_tokens += max(int(usage.get("completion_tokens") or 0), 0)
        await db.flush()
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


def response_usage(response: httpx.Response) -> dict | None:
    """``usage`` of a JSON answer, or of the last ``data:`` chunk of a streamed one."""
    text = response.text
    if "text/event-stream" in response.headers.get("content-type", ""):
        for line in reversed(text.splitlines()):
            if line.startswith("data:") and line[5:].strip() not in ("", "[DONE]"):
                try:
                    found = json.loads(line[5:]).get("usage")
                except ValueError:
                    continue
                if found:
                    return found
        return None
    try:
        body = json.loads(text)
    except ValueError:
        return None
    return body.get("usage") if isinstance(body, dict) else None


def provider_client(app_state, settings) -> httpx.AsyncClient:
    """One client for every provider call, so its connections are pooled instead of a new TLS
    handshake per call. A transport set on the app (a test's provider) gets its own client."""
    transport = getattr(app_state, "model_gateway_transport", None)
    cached = getattr(app_state, "model_gateway_client", None)
    if cached is None or cached[0] is not transport:
        client = httpx.AsyncClient(
            timeout=settings.model_gateway_timeout_seconds, transport=transport
        )
        cached = app_state.model_gateway_client = (transport, client)
    return cached[1]
