"""The model gateway: an OpenAI-compatible ``chat/completions`` that engines call with a lease.

The Platform checks the lease and the run, puts the provider key and the profile's model on the
call, forwards it and returns the provider's answer unchanged. Errors are shaped as the OpenAI
API shapes them, so the engine's client reads them as it reads a provider's.
"""

import asyncio
import json
import logging
from datetime import UTC, datetime

import httpx
from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse
from sqlalchemy import update

from management.research.model_gateway import (
    GATEWAY_PATH,
    ROLES,
    LeaseRefused,
    admit_call,
    book_call,
    token_hash,
    track_call,
    untrack_call,
)
from management.research.models import ModelLease
from management.research.orchestrator import engine_action_safely

logger = logging.getLogger("management.model_gateway")
router = APIRouter(prefix=GATEWAY_PATH, tags=["model gateway"], include_in_schema=False)
#: Provider answer headers passed back; the rest may name the provider account.
KEPT_HEADERS = ("content-type", "retry-after")


def _error(status: int, code: str, message: str) -> JSONResponse:
    kind = "invalid_request_error" if status < 500 else "api_error"
    return JSONResponse(
        status_code=status, content={"error": {"message": message, "type": kind, "code": code}}
    )


def _usage(response: httpx.Response) -> dict | None:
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


def _provider_client(app_state, settings) -> httpx.AsyncClient:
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


@router.post("/{role}/chat/completions")
async def chat_completions(role: str, request: Request) -> Response:
    app_state = request.app.state
    auth = request.headers.get("authorization", "")
    token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
    if role not in ROLES or not token:
        return _error(401, "invalid_api_key", "A model lease is required")
    try:
        body = json.loads(await request.body())
    except ValueError:
        return _error(400, "invalid_json", "The body is not JSON")
    if not isinstance(body, dict):
        return _error(400, "invalid_json", "The body is not a JSON object")

    async with app_state.session_factory() as db:
        try:
            lease, config, tracked = await admit_call(db, app_state, token, role)
        except LeaseRefused as refused:
            if refused.revoke:
                await _revoke(app_state, token, refused.code)
            return _error(refused.status, refused.code, refused.message)
        lease_id = lease.id
        await db.commit()

    if not config.base_url:
        return _error(503, "provider_not_configured", "The model profile names no provider URL")
    body["model"] = config.model  # the profile's model, whatever the engine named
    key = config.api_key.get_secret_value() if config.api_key else ""
    url = config.base_url.rstrip("/") + "/chat/completions"
    client = _provider_client(app_state, app_state.settings)
    try:
        call = asyncio.ensure_future(
            client.post(url, json=body, headers={"Authorization": f"Bearer {key}"})
        )
        track_call(app_state, tracked, call)
        try:
            upstream = await call
        except asyncio.CancelledError:
            if not call.cancelled():
                raise  # the request itself was cancelled
            async with app_state.session_factory() as db:
                await book_call(db, lease_id, None)
                await db.commit()
            return _error(409, "run_not_active", "The run was paused or stopped during the call")
        finally:
            untrack_call(app_state, tracked, call)
    except httpx.TimeoutException:
        return _error(504, "provider_timeout", "The model provider did not answer in time")
    except httpx.RequestError as exc:
        logger.warning("model provider unreachable: %s", type(exc).__name__)
        return _error(502, "provider_unreachable", "The model provider could not be reached")

    async with app_state.session_factory() as db:
        over = await book_call(db, lease_id, _usage(upstream) if upstream.is_success else None)
        await db.commit()
    if over is not None:  # past the budget: the engine pauses, as after a cost report
        await engine_action_safely(app_state, over.id, "pause")
    headers = {k: v for k, v in upstream.headers.items() if k.lower() in KEPT_HEADERS}
    return Response(content=upstream.content, status_code=upstream.status_code, headers=headers)


async def _revoke(app_state, token: str, reason: str) -> None:
    async with app_state.session_factory() as db:
        await db.execute(
            update(ModelLease)
            .where(ModelLease.token_sha256 == token_hash(token), ModelLease.revoked_at.is_(None))
            .values(revoked_at=datetime.now(UTC), revoked_reason=reason)
        )
        await db.commit()
