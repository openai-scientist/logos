import time
from datetime import datetime
from typing import Any, Literal
from urllib.parse import urlparse

import httpx
from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field, SecretStr
from sqlalchemy import select

from management.access.service import require_platform_admin
from management.audit.service import record_audit
from management.core.errors import APIError
from management.core.responses import ok
from management.core.sessions import Principal, require_active_csrf
from management.db.session import get_db
from management.research.model_profiles import _config, require_secret_box
from management.research.models import IntegrationSecret, ModelProfile

router = APIRouter(prefix="/admin", tags=["model configuration"])


class ModelProfileIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    provider: Literal["openai_compatible"]
    base_url: str | None = None
    model: str = Field(min_length=1, max_length=200)
    api_key: SecretStr | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class ModelProfileOut(BaseModel):
    provider: str
    base_url: str | None
    model: str
    extra: dict[str, Any]
    has_api_key: bool
    updated_at: datetime


def profile_out(row):
    if row is None:
        return None
    return ModelProfileOut(
        provider=row.provider,
        base_url=row.base_url,
        model=row.model,
        extra=row.extra,
        has_api_key=bool(row.api_key_encrypted),
        updated_at=row.updated_at,
    )


class ModelTestIn(BaseModel):
    """What the admin form holds; a field left out is taken from the saved profile."""

    model_config = ConfigDict(extra="forbid")
    base_url: str | None = Field(default=None, max_length=500)
    model: str | None = Field(default=None, max_length=200)
    api_key: SecretStr | None = None


class ModelTestOut(BaseModel):
    ok: bool
    latency_ms: int | None
    message: str


#: How long a test waits for the provider's answer.
PROBE_TIMEOUT_SEC = 30.0


def _provider_message(response: httpx.Response, key: str | None) -> str:
    """The provider's own error text, short, with the key masked if it is echoed."""
    try:
        error = response.json().get("error")
        text = error.get("message") if isinstance(error, dict) else error
    except (ValueError, AttributeError):
        text = None
    text = " ".join(str(text or "").split())[:200]
    return text.replace(key, "•••") if key else text


async def probe_model(base_url: str, model: str, key: str | None) -> ModelTestOut:
    """One small chat completion, as the engines send them; nothing is saved."""
    host = urlparse(base_url).netloc or base_url
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    body = {"model": model, "messages": [{"role": "user", "content": "Reply with the word OK."}]}
    started = time.monotonic()
    try:
        async with httpx.AsyncClient(timeout=PROBE_TIMEOUT_SEC) as client:
            response = await client.post(
                base_url.rstrip("/") + "/chat/completions", json=body, headers=headers
            )
    except httpx.TimeoutException:
        return ModelTestOut(
            ok=False, latency_ms=None, message=f"{host} did not answer within 30 seconds."
        )
    except httpx.HTTPError:
        return ModelTestOut(ok=False, latency_ms=None, message=f"Could not reach {host}.")
    latency = round((time.monotonic() - started) * 1000)
    status = response.status_code
    said = _provider_message(response, key)
    detail = f" The provider said: {said}" if said else ""
    if status in (401, 403):
        message = f"The provider refused the API key.{detail}"
    elif status == 404:
        message = f"No such model or endpoint. Check the base URL and the model name.{detail}"
    elif status == 429:
        message = f"The provider is rate limiting this key. Try again shortly.{detail}"
    elif status >= 400:
        message = f"The provider answered {status}.{detail}"
    else:
        try:
            answered = bool(response.json().get("choices"))
        except (ValueError, AttributeError):
            answered = False
        if answered:
            return ModelTestOut(ok=True, latency_ms=latency, message=f"{model} answered.")
        message = "The endpoint answered, but not as an OpenAI-compatible chat API."
    return ModelTestOut(ok=False, latency_ms=latency, message=message)


class IntegrationIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value: SecretStr = Field(min_length=1)


@router.get("/models")
async def get_models(principal: Principal = Depends(require_platform_admin), db=Depends(get_db)):
    profiles = {
        p.role: p
        for p in await db.scalars(select(ModelProfile).where(ModelProfile.scope == "global"))
    }
    return ok({role: profile_out(profiles.get(role)) for role in ("stage", "review")})


@router.put("/models/{role}", dependencies=[Depends(require_active_csrf)])
async def put_model(
    role: Literal["stage", "review"],
    body: ModelProfileIn,
    request: Request,
    principal: Principal = Depends(require_platform_admin),
    db=Depends(get_db),
):
    box = require_secret_box(request.app.state.secret_box)
    # Stage and review must differ.
    other_roles = {"stage": ("review",), "review": ("stage",)}
    others = await db.scalars(
        select(ModelProfile)
        .where(ModelProfile.role.in_(other_roles[role]), ModelProfile.scope == "global")
        .with_for_update()
    )
    clash = [o.role for o in others if (o.provider, o.model) == (body.provider, body.model)]
    if clash:
        raise APIError(
            422, "REVIEW_MODEL_SAME_AS_STAGE", "Review model must differ from stage model"
        )
    row = await db.scalar(
        select(ModelProfile)
        .where(ModelProfile.role == role, ModelProfile.scope == "global")
        .with_for_update()
    )
    if row is None:
        row = ModelProfile(role=role, scope="global")
        db.add(row)
    row.provider, row.base_url, row.model, row.extra = (
        body.provider,
        body.base_url,
        body.model,
        body.extra,
    )
    if body.api_key is not None and body.api_key.get_secret_value().strip():
        row.api_key_encrypted = box.seal({"api_key": body.api_key.get_secret_value()})
    row.updated_by_user_id = principal.user.id
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="model.updated",
        resource_type="model_profile",
        resource_id=role,
        request_id=getattr(request.state, "request_id", None),
        details={"role": role, "provider": body.provider, "model": body.model},
    )
    await db.flush()
    return ok(profile_out(row))


@router.post("/models/{role}/test", dependencies=[Depends(require_active_csrf)])
async def test_model(
    role: Literal["stage", "review"],
    request: Request,
    body: ModelTestIn | None = None,
    principal: Principal = Depends(require_platform_admin),
    db=Depends(get_db),
):
    """Send one small request with the form's values (the saved ones where a field is left out)."""
    body = body or ModelTestIn()
    saved = await db.scalar(
        select(ModelProfile).where(ModelProfile.role == role, ModelProfile.scope == "global")
    )
    base_url = (body.base_url or "").strip() or (saved.base_url if saved else None)
    model = (body.model or "").strip() or (saved.model if saved else None)
    if not base_url or not model:
        raise APIError(422, "MODEL_TEST_INCOMPLETE", "Enter the base URL and the model to test")
    if urlparse(base_url).scheme not in ("http", "https"):
        raise APIError(422, "VALIDATION_ERROR", "The base URL must start with http:// or https://")
    key = body.api_key.get_secret_value().strip() if body.api_key else ""
    if not key and saved is not None and saved.api_key_encrypted:
        key = _config(saved, request.app.state.secret_box).api_key.get_secret_value()
    return ok(await probe_model(base_url, model, key or None))


@router.get("/integrations")
async def get_integrations(
    principal: Principal = Depends(require_platform_admin), db=Depends(get_db)
):
    rows = await db.scalars(select(IntegrationSecret).order_by(IntegrationSecret.name))
    return ok(
        [{"name": row.name, "configured": True, "updated_at": row.updated_at} for row in rows]
    )


@router.put("/integrations/{name}", dependencies=[Depends(require_active_csrf)])
async def put_integration(
    name: str,
    body: IntegrationIn,
    request: Request,
    principal: Principal = Depends(require_platform_admin),
    db=Depends(get_db),
):
    box = require_secret_box(request.app.state.secret_box)
    row = await db.get(IntegrationSecret, name)
    if row is None:
        row = IntegrationSecret(name=name)
        db.add(row)
    row.value_encrypted = box.seal({"value": body.value.get_secret_value()})
    row.updated_by_user_id = principal.user.id
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="integration.updated",
        resource_type="integration",
        resource_id=name,
        request_id=getattr(request.state, "request_id", None),
    )
    await db.flush()
    return ok({"name": name, "configured": True, "updated_at": row.updated_at})


@router.delete("/integrations/{name}", dependencies=[Depends(require_active_csrf)])
async def delete_integration(
    name: str,
    request: Request,
    principal: Principal = Depends(require_platform_admin),
    db=Depends(get_db),
):
    require_secret_box(request.app.state.secret_box)
    row = await db.get(IntegrationSecret, name)
    if row is not None:
        await db.delete(row)
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="integration.deleted",
        resource_type="integration",
        resource_id=name,
        request_id=getattr(request.state, "request_id", None),
    )
    return ok({"name": name, "configured": False})
