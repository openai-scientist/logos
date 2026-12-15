"""Leases for the model gateway: what an engine holds instead of a provider key.

A run request names the gateway as each role's ``base_url`` and a lease token as its ``api_key``.
The gateway (``router/model_gateway.py``) finds the lease by the token's hash and checks the run
again on every call, so nothing an engine keeps can outlive a pause, a revoked key, a withdrawn
data-use grant or the end of its stage. A Workspace's lease (``workspace/model_lease.py``) is
checked against its Workspace and the data it pins instead, and is served by the Workspace's own
model.
"""

import json
import secrets
from datetime import UTC, datetime, timedelta
from uuid import UUID

import httpx
from logos_agent import ConfigError, Role
from logos_contract import ModelConfig, Models
from pydantic import SecretStr
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.configuration.agent_models import config_of
from management.configuration.resolve import effective
from management.datasets.governance import versions_allowed

# GATEWAY_PATH and revoke_lease are imported from here by the router and the explorations.
from management.infra.model_leases import (  # noqa: F401
    GATEWAY_PATH,
    gateway_base,
    revoke_lease,
    token_hash,
)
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
from management.workspace.models import StudyRecord, Workspace, WorkspaceInput

ROLES = ("stage", "review", "vision")
#: The role of a researcher's question about the exploration rows. It is served by the stage
#: model, on the lease of the run's newest stage run, and works after that stage has closed.
EXPLORE_ROLE = "explore"
#: A stage in one of these states makes no more model calls.
CLOSED_STAGES = frozenset({"ACCEPTED", "FAILED", "STOPPED", "SUPERSEDED"})
#: The PI calls a model only while its consultation waits for its answer.
PI_THINKING = frozenset({"queued", "sent"})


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


async def _pinned_versions(db: AsyncSession, workspace: Workspace) -> list:
    """The dataset versions the objects ``workspace`` still pins name (a data handoff names the
    version it hands on)."""
    pins = await db.execute(
        select(WorkspaceInput.object_id, WorkspaceInput.version).where(
            WorkspaceInput.workspace_id == workspace.id, WorkspaceInput.unpinned_at.is_(None)
        )
    )
    found = []
    for object_id, version in pins.all():
        payload = await db.scalar(
            select(StudyRecord.payload)
            .where(
                StudyRecord.study_id == workspace.project_id,
                StudyRecord.object_id == object_id,
                StudyRecord.version == version,
            )
            .order_by(StudyRecord.created_at.asc(), StudyRecord.seq.asc())
            .limit(1)
        )
        named = ((payload or {}).get("data") or {}).get("dataset_version_id")
        if not named:
            continue
        try:
            found.append(UUID(str(named)))
        except ValueError:
            continue  # names no dataset version
    return found


async def _workspace_model(db: AsyncSession, secret_box, workspace: Workspace) -> ModelConfig:
    """The model of the Workspace's agent, as a provider config."""
    values = (await effective(db, workspace.project_id, workspace.id)).values
    agent = await config_of(db, secret_box, Role.ASSISTANT, values)
    if agent is None:
        raise ConfigError("no model is configured")
    return ModelConfig(
        provider="openai_compatible",
        base_url=agent.base_url,
        model=agent.model,
        api_key=SecretStr(agent.api_key),
    )


async def _admit_workspace(db: AsyncSession, secret_box, lease: ModelLease) -> ModelConfig:
    if lease.role != EXPLORE_ROLE:
        raise LeaseRefused(401, "invalid_api_key", "This model lease is not known")
    workspace = await db.get(Workspace, lease.workspace_id)
    if workspace is None or workspace.project_id != lease.project_id:
        raise LeaseRefused(
            403, "workspace_closed", "The Workspace of this lease is gone", revoke=True
        )
    if not await versions_allowed(db, lease.project_id, await _pinned_versions(db, workspace)):
        raise LeaseRefused(
            403, "data_use_denied", "The Workspace's data has no data-use grant in force"
        )
    try:
        return await _workspace_model(db, secret_box, workspace)
    except ConfigError as exc:
        raise LeaseRefused(403, "credential_unavailable", "The model key is not available") from exc


async def admit_call(db: AsyncSession, app_state, token: str, role: str):
    """The lease, the role's real model config and the key its call is tracked under (the stage's
    engine run, the consultation, or the Workspace's lease), or ``LeaseRefused``."""
    lease = await db.scalar(
        select(ModelLease).where(ModelLease.token_sha256 == token_hash(token)).with_for_update()
    )
    now = datetime.now(UTC)
    if lease is None or lease.role != role:
        raise LeaseRefused(401, "invalid_api_key", "This model lease is not known")
    if lease.revoked_at is not None or _aware(lease.expires_at) <= now:
        raise LeaseRefused(401, "invalid_api_key", "This model lease has ended")
    ttl = timedelta(seconds=app_state.settings.model_gateway_lease_ttl_seconds)
    if lease.workspace_id is not None:
        config = await _admit_workspace(db, app_state.secret_box, lease)
        lease.expires_at, lease.last_used_at = now + ttl, now
        return lease, config, f"workspace:{lease.id}"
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
    lease.expires_at, lease.last_used_at = now + ttl, now
    return lease, config, tracked


async def book_call(db: AsyncSession, lease_id, usage: dict | None):
    """Count one answered call on its lease and book the stage's tokens from the gateway's own
    counts. Returns the stage to pause when the run went past its budget, else None."""
    lease = await db.get(ModelLease, lease_id)
    if lease is None:
        return None
    if lease.stage_run_id is None:
        # A PI lease: counted here, charged from the PI's own report of the consultation. A
        # Workspace's lease: counted here, on no run's budget.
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


STREAM_ASKED = {"stream": True, "stream_options": {"include_usage": True}}


def whole_answer(text: str) -> dict:
    """A streamed ``chat/completions`` answer put back together as the one JSON answer a call
    without ``stream`` gets: the text, the tool calls by index with their arguments joined, the
    reason it finished and the usage. A chunk that carries an ``error`` is that error."""
    head: dict = {}
    content: list[str] = []
    reasoning: list[str] = []
    calls: dict[int, dict] = {}
    finish = None
    usage = None
    for line in text.splitlines():
        data = line[5:].strip() if line.startswith("data:") else ""
        if data in ("", "[DONE]"):
            continue
        try:
            chunk = json.loads(data)
        except ValueError:
            continue
        if not isinstance(chunk, dict):
            continue
        if chunk.get("error"):
            return {"error": chunk["error"]}
        for key in ("id", "created", "model"):
            if chunk.get(key) is not None:
                head.setdefault(key, chunk[key])
        usage = chunk.get("usage") or usage
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            content.append(delta.get("content") or "")
            reasoning.append(delta.get("reasoning_content") or "")
            for part in delta.get("tool_calls") or []:
                call = calls.setdefault(
                    part.get("index", 0),
                    {"id": None, "type": "function", "function": {"name": "", "arguments": ""}},
                )
                call["id"] = part.get("id") or call["id"]
                call["type"] = part.get("type") or call["type"]
                function = part.get("function") or {}
                call["function"]["name"] = call["function"]["name"] or function.get("name") or ""
                call["function"]["arguments"] += function.get("arguments") or ""
            finish = choice.get("finish_reason") or finish
    message: dict = {"role": "assistant", "content": "".join(content) or None}
    if "".join(reasoning):
        message["reasoning_content"] = "".join(reasoning)
    if calls:
        message["tool_calls"] = [calls[i] for i in sorted(calls)]
    answer = {
        **head,
        "object": "chat.completion",
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
    }
    if usage is not None:
        answer["usage"] = usage
    return answer


async def post_to_provider(
    client: httpx.AsyncClient, url: str, body: dict, headers: dict, *, stream: bool
) -> httpx.Response:
    """The provider's answer to ``body``. With ``stream`` and a call that asked for the whole
    answer, the provider is asked to stream and its chunks are put back together, so the engine
    gets what it asked for. A provider that answers whole anyway, or with an error, is passed on
    as it answered."""
    if not stream or body.get("stream"):
        return await client.post(url, json=body, headers=headers)
    async with client.stream("POST", url, json=body | STREAM_ASKED, headers=headers) as sent:
        raw = await sent.aread()
        kept = {k: v for k, v in sent.headers.items() if k.lower() == "retry-after"}
        ctype = sent.headers.get("content-type", "")
        if not sent.is_success or "text/event-stream" not in ctype:
            as_sent = kept | ({"content-type": ctype} if ctype else {})
            return httpx.Response(sent.status_code, content=raw, headers=as_sent)
    answer = whole_answer(raw.decode("utf-8", errors="replace"))
    return httpx.Response(502 if "error" in answer else 200, json=answer, headers=kept)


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
