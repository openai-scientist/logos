"""The model gateway's side of a Workspace's lease (``workspace/model_lease.py``).

The gateway (``router/model_gateway.py``) finds the lease by the token's hash and checks its
Workspace and the data it pins again on every call, so a lease cannot outlive a withdrawn
data-use grant. The Workspace's own model serves the call.
"""

import json
from datetime import UTC, datetime, timedelta
from uuid import UUID

import httpx
from logos_contract import ModelConfig
from pydantic import SecretStr
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.configuration.agent_models import explore_config
from management.core.clock import as_utc
from management.datasets.governance import versions_allowed
from management.infra.model_leases import token_hash
from management.research.models import ModelLease
from management.workspace.model_lease import ROLE
from management.workspace.models import StudyRecord, Workspace, WorkspaceInput


class LeaseRefused(Exception):
    def __init__(self, status: int, code: str, message: str, *, revoke: bool = False):
        super().__init__(message)
        self.status, self.code, self.message, self.revoke = status, code, message, revoke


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


async def _workspace_model(db: AsyncSession, app_state) -> ModelConfig | None:
    """The model Explore's turns use, as a provider config (``explore_config``)."""
    config = await explore_config(db, getattr(app_state, "secret_box", None))
    if config is None:
        return None
    return ModelConfig(
        provider="openai_compatible",
        base_url=config.base_url,
        model=config.model,
        api_key=SecretStr(config.api_key),
    )


async def _admit_workspace(db: AsyncSession, app_state, lease: ModelLease) -> ModelConfig:
    if lease.role != ROLE:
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
    config = await _workspace_model(db, app_state)
    if config is None:
        raise LeaseRefused(403, "credential_unavailable", "The model key is not available")
    return config


async def admit_call(db: AsyncSession, app_state, token: str, role: str):
    """The lease and the Workspace's real model config, or ``LeaseRefused``."""
    lease = await db.scalar(
        select(ModelLease).where(ModelLease.token_sha256 == token_hash(token)).with_for_update()
    )
    now = datetime.now(UTC)
    if lease is None or lease.role != role:
        raise LeaseRefused(401, "invalid_api_key", "This model lease is not known")
    if lease.revoked_at is not None or as_utc(lease.expires_at) <= now:
        raise LeaseRefused(401, "invalid_api_key", "This model lease has ended")
    config = await _admit_workspace(db, app_state, lease)
    ttl = timedelta(seconds=app_state.settings.model_gateway_lease_ttl_seconds)
    lease.expires_at, lease.last_used_at = now + ttl, now
    return lease, config


async def book_call(db: AsyncSession, lease_id, usage: dict | None) -> None:
    """Count one call and its tokens on its lease."""
    lease = await db.get(ModelLease, lease_id, with_for_update=True, populate_existing=True)
    if lease is None:
        return
    lease.calls += 1
    if isinstance(usage, dict):
        lease.input_tokens += max(int(usage.get("prompt_tokens") or 0), 0)
        lease.output_tokens += max(int(usage.get("completion_tokens") or 0), 0)
    await db.flush()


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
