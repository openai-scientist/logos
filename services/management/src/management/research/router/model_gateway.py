"""The model gateway: an OpenAI-compatible ``chat/completions`` that a Workspace calls.

The Platform checks the lease and the Workspace, puts the provider key and the profile's model
on the call, forwards it and returns the provider's answer unchanged. Errors are shaped as the
OpenAI API shapes them, so the client reads them as it reads a provider's.
"""

import json
import logging
from datetime import UTC, datetime
from time import perf_counter
from urllib.parse import urlsplit

import httpx
from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse
from sqlalchemy import update

from management.core.telemetry import emit
from management.infra.model_leases import GATEWAY_PATH, token_hash
from management.research.model_gateway import (
    LeaseRefused,
    admit_call,
    book_call,
    post_to_provider,
    provider_client,
    response_usage,
)
from management.research.models import ModelLease
from management.workspace.model_lease import ROLE

logger = logging.getLogger("management.model_gateway")
router = APIRouter(prefix=GATEWAY_PATH, tags=["model gateway"], include_in_schema=False)
#: Provider answer headers passed back; the rest may name the provider account.
KEPT_HEADERS = ("content-type", "retry-after")


def _error(status: int, code: str, message: str) -> JSONResponse:
    kind = "invalid_request_error" if status < 500 else "api_error"
    return JSONResponse(
        status_code=status, content={"error": {"message": message, "type": kind, "code": code}}
    )


def _observe_provider(base_url: str, model: str, status: int, started: float) -> None:
    try:
        hostname = urlsplit(base_url).hostname
    except ValueError:
        hostname = None
    emit(
        "provider.request.completed" if 200 <= status < 300 else "provider.request.failed",
        provider_id=hostname,
        status_code=status,
        duration_ms=(perf_counter() - started) * 1000,
        attributes={"model": model},
    )


#: What a proxy in front of the provider answers when it cuts a call that sent no byte in time.
CUT_STATUSES = frozenset({504, 524})
#: The efforts at or below each bounded effort: a call that already asked for one is not asked
#: again.
_AT_MOST = {
    "minimal": {"minimal"},
    "low": {"minimal", "low"},
    "medium": {"minimal", "low", "medium"},
}


@router.post("/{role}/chat/completions")
async def chat_completions(role: str, request: Request) -> Response:
    app_state = request.app.state
    auth = request.headers.get("authorization", "")
    token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
    if role != ROLE or not token:
        return _error(401, "invalid_api_key", "A model lease is required")
    try:
        body = json.loads(await request.body())
    except ValueError:
        return _error(400, "invalid_json", "The body is not JSON")
    if not isinstance(body, dict):
        return _error(400, "invalid_json", "The body is not a JSON object")

    async with app_state.session_factory() as db:
        try:
            lease, config = await admit_call(db, app_state, token, role)
        except LeaseRefused as refused:
            if refused.revoke:
                await _revoke(app_state, token, refused.code)
            return _error(refused.status, refused.code, refused.message)
        lease_id = lease.id
        await db.commit()

    if not config.base_url:
        return _error(503, "provider_not_configured", "The model profile names no provider URL")
    body["model"] = config.model  # the profile's model, whatever the caller named
    key = config.api_key.get_secret_value() if config.api_key else ""
    url = config.base_url.rstrip("/") + "/chat/completions"
    client = provider_client(app_state, app_state.settings)
    started = perf_counter()

    async def ask(sent: dict) -> httpx.Response:
        return await post_to_provider(
            client,
            url,
            sent,
            {"Authorization": f"Bearer {key}"},
            stream=app_state.settings.model_gateway_stream_upstream,
        )

    try:
        upstream = await ask(body)
        effort = app_state.settings.model_gateway_effort_after_cut
        if (
            upstream.status_code in CUT_STATUSES
            and effort
            and body.get("reasoning_effort") not in _AT_MOST[effort]
        ):
            # the proxy cut a call that sent no byte while the model thought: ask once more
            # at a bounded effort, so the call ends inside the proxy's limit
            logger.warning(
                "model provider cut the call (%s after %.0f s); asking again at "
                "reasoning_effort=%s",
                upstream.status_code,
                perf_counter() - started,
                effort,
            )
            body = {**body, "reasoning_effort": effort}
            upstream = await ask(body)
    except httpx.TimeoutException:
        _observe_provider(config.base_url, config.model, 504, started)
        return _error(504, "provider_timeout", "The model provider did not answer in time")
    except httpx.RequestError as exc:
        _observe_provider(config.base_url, config.model, 502, started)
        logger.warning("model provider unreachable: %s", type(exc).__name__)
        return _error(502, "provider_unreachable", "The model provider could not be reached")

    _observe_provider(config.base_url, config.model, upstream.status_code, started)
    if not upstream.is_success:
        # A provider front that cuts a call no byte answered (524 after about 125 s) is told apart
        # from a refusal by its time and by whether the call asked for a bounded effort.
        logger.warning(
            "model provider answered %s after %.0f s (role=%s, reasoning_effort=%s)",
            upstream.status_code,
            perf_counter() - started,
            role,
            body.get("reasoning_effort") or "unset",
        )
    async with app_state.session_factory() as db:
        await book_call(db, lease_id, response_usage(upstream) if upstream.is_success else None)
        await db.commit()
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
