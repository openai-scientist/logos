import time
from datetime import UTC, datetime
from typing import Any, Literal
from urllib.parse import urlparse

import httpx
from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field, SecretStr
from sqlalchemy import select

from management.access.service import require_platform_admin
from management.audit.service import record_audit
from management.configuration import store
from management.core.errors import APIError
from management.core.responses import ok
from management.core.sessions import Principal, ensure_recent_auth, require_active_csrf
from management.db.outbox import emit
from management.db.session import get_db
from management.papers import client as papers
from management.papers.service import reindex_for_model
from management.research.model_profiles import _config, credential, require_secret_box
from management.research.models import CredentialVersion, IntegrationSecret, ModelProfile

#: Roles an admin configures; "explore" is Explore's own connection.
Role = Literal["stage", "review", "explore"]

router = APIRouter(prefix="/admin", tags=["model configuration"])


Provider = Literal["huggingface", "openai", "gemini", "jina", "openai_compatible"]
#: A model id: Hugging Face's "organisation/name", or a provider's own name.
MODEL_ID = r"^[A-Za-z0-9][\w.:/-]{0,127}$"


class EmbeddingProbe(BaseModel):
    model_config = ConfigDict(extra="forbid")
    provider: Provider | None = None
    model: str | None = Field(default=None, pattern=MODEL_ID)
    #: The endpoint of an OpenAI-compatible provider.
    base_url: str | None = Field(default=None, max_length=500)
    #: A key to use instead of the provider's saved one; saved with the model on PUT.
    api_key: SecretStr | None = None


class EmbeddingUpdate(EmbeddingProbe):
    provider: Provider
    model: str = Field(pattern=MODEL_ID)
    version: int = Field(ge=0)


def _base_url(body: EmbeddingProbe) -> str | None:
    url = (body.base_url or "").strip().rstrip("/") or None
    if url and urlparse(url).scheme not in ("http", "https"):
        raise APIError(422, "VALIDATION_ERROR", "The base URL must start with http:// or https://")
    if body.provider == "openai_compatible" and not url:
        raise APIError(422, "VALIDATION_ERROR", "Enter the endpoint's base URL")
    return url if body.provider == "openai_compatible" else None


async def _embedding_test(request: Request, body: EmbeddingProbe) -> dict:
    """Embed a sample on the Papers service with this provider, model and key; it refuses a
    model that does not give 384 dimensions. 503 EMBEDDING_UNAVAILABLE with the reason."""
    payload = {
        "provider": body.provider,
        "model": body.model,
        "base_url": _base_url(body),
        "api_key": _key(body),
    }
    try:
        async with papers.client_for(request.app.state) as client:
            response = await client.post("/embedding/test", json=payload, timeout=60)
    except httpx.HTTPError as exc:
        raise APIError(
            503, "EMBEDDING_UNAVAILABLE", "The document service did not answer; check Papers."
        ) from exc
    if response.status_code >= 400:
        try:
            reason = response.json().get("detail")
        except ValueError:
            reason = None
        raise APIError(503, "EMBEDDING_UNAVAILABLE", str(reason or "Embedding test failed"))
    return response.json()


def _key(body: EmbeddingProbe) -> str | None:
    return (body.api_key.get_secret_value().strip() or None) if body.api_key else None


@router.get("/embedding")
async def get_embedding(
    request: Request,
    principal: Principal = Depends(require_platform_admin),
    db=Depends(get_db, scope="function"),
):
    chosen, version = await papers.embedding_preference(db)
    box = request.app.state.secret_box
    saved = {
        row.name: row
        for row in await db.scalars(
            select(IntegrationSecret).where(
                IntegrationSecret.name.in_([p.secret for p in papers.PROVIDERS.values()])
            )
        )
    }
    return ok(
        {
            **chosen,
            "default_provider": papers.DEFAULT_PROVIDER,
            "default_model": papers.DEFAULT_MODEL,
            "version": version,
            "dimensions": papers.DIMENSIONS,
            "providers": [
                {
                    "id": p.id,
                    "label": p.label,
                    "models": list(p.models),
                    "needs_key": p.needs_key,
                    "needs_base_url": p.needs_base_url,
                    "key_link": p.key_link,
                    "shared_key": p.shared_key,
                    "key_configured": papers.open_key(box, saved.get(p.secret)) is not None,
                    "key_unreadable": p.secret in saved
                    and papers.open_key(box, saved[p.secret]) is None,
                    "key_updated_at": saved[p.secret].updated_at if p.secret in saved else None,
                }
                for p in papers.PROVIDERS.values()
            ],
        }
    )


@router.post("/embedding/test", dependencies=[Depends(require_active_csrf)])
async def probe_embedding(
    request: Request,
    body: EmbeddingProbe,
    principal: Principal = Depends(require_platform_admin),
):
    return ok(await _embedding_test(request, body))


@router.put("/embedding", dependencies=[Depends(require_active_csrf)])
async def save_embedding(
    request: Request,
    body: EmbeddingUpdate,
    principal: Principal = Depends(require_platform_admin),
    db=Depends(get_db, scope="function"),
):
    """Test the provider and model (with the new key, if one is sent), keep the key as that
    provider's, publish the choice and queue every document indexed with another embedding."""
    ensure_recent_auth(request, principal)
    key = _key(body)
    box = require_secret_box(request.app.state.secret_box) if key else None
    result = await _embedding_test(request, body)
    provider = papers.PROVIDERS[body.provider]
    if key:
        row = await db.get(IntegrationSecret, provider.secret)
        if row is None:
            row = IntegrationSecret(name=provider.secret)
            db.add(row)
        row.value_encrypted = box.seal({"value": key})
        row.updated_by_user_id = principal.user.id
        record_audit(
            db,
            actor_user_id=principal.user.id,
            action="integration.updated",
            resource_type="integration",
            resource_id=provider.secret,
            request_id=getattr(request.state, "request_id", None),
        )
    saved = await store.publish(
        db,
        *papers.EMBEDDING_SCOPE,
        {"provider": body.provider, "model": body.model, "base_url": _base_url(body)},
        parent_version=body.version,
        user_id=principal.user.id,
    )
    reindexing = await reindex_for_model(db, body.provider, body.model)
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="model.updated",
        resource_type="model_profile",
        resource_id="embedding",
        request_id=getattr(request.state, "request_id", None),
        details={
            "role": "embedding",
            "provider": body.provider,
            "model": body.model,
            "version": saved.version,
            "reindexing": reindexing,
        },
    )
    return ok(
        {
            "provider": body.provider,
            "model": body.model,
            "version": saved.version,
            "latency_ms": result["latency_ms"],
            "reindexing": reindexing,
        }
    )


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
    credential_version: int | None = Field(
        description="The newest key version; null when no key was ever saved."
    )
    credential_state: Literal["active", "superseded", "revoked"] | None
    updated_at: datetime


class CredentialItem(BaseModel):
    """One key version, never its value."""

    version: int
    state: Literal["active", "superseded", "revoked"]
    created_by_user_id: str | None
    created_at: datetime
    superseded_at: datetime | None
    revoked_at: datetime | None
    revoked_by_user_id: str | None


def profile_out(row, version=None):
    if row is None:
        return None
    return ModelProfileOut(
        provider=row.provider,
        base_url=row.base_url,
        model=row.model,
        extra=row.extra,
        has_api_key=version is not None and version.state == "active",
        credential_version=version.version if version else None,
        credential_state=version.state if version else None,
        updated_at=row.updated_at,
    )


def credential_item(version: CredentialVersion) -> CredentialItem:
    return CredentialItem(
        version=version.version,
        state=version.state,
        created_by_user_id=str(version.created_by_user_id) if version.created_by_user_id else None,
        created_at=version.created_at,
        superseded_at=version.superseded_at,
        revoked_at=version.revoked_at,
        revoked_by_user_id=str(version.revoked_by_user_id) if version.revoked_by_user_id else None,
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
    """One small chat completion, as the agents send them; nothing is saved."""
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
async def get_models(
    principal: Principal = Depends(require_platform_admin), db=Depends(get_db, scope="function")
):
    profiles = {
        p.role: p
        for p in await db.scalars(select(ModelProfile).where(ModelProfile.scope == "global"))
    }
    return ok(
        {
            role: profile_out(profiles.get(role), await credential(db, role))
            for role in ("stage", "review", "explore")
        }
    )


@router.put("/models/{role}", dependencies=[Depends(require_active_csrf)])
async def put_model(
    role: Role,
    body: ModelProfileIn,
    request: Request,
    principal: Principal = Depends(require_platform_admin),
    db=Depends(get_db, scope="function"),
):
    ensure_recent_auth(request, principal)
    box = require_secret_box(request.app.state.secret_box)
    # Stage and review must differ.
    other_roles = {"stage": ("review",), "review": ("stage",), "explore": ()}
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
    current = await credential(db, role)
    rotated = body.api_key is not None and bool(body.api_key.get_secret_value().strip())
    if rotated:
        # A new key is a new version; the one before is no longer used.
        now = datetime.now(UTC)
        if current is not None and current.state == "active":
            current.state, current.superseded_at = "superseded", now
        current = CredentialVersion(
            role=role,
            version=(current.version if current else 0) + 1,
            ciphertext=box.seal({"api_key": body.api_key.get_secret_value()}),
            state="active",
            created_by_user_id=principal.user.id,
            created_at=now,
        )
        db.add(current)
    row.updated_by_user_id = principal.user.id
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="model.updated",
        resource_type="model_profile",
        resource_id=role,
        request_id=getattr(request.state, "request_id", None),
        details={
            "role": role,
            "provider": body.provider,
            "model": body.model,
            "credential_version": current.version if rotated else None,
        },
    )
    await db.flush()
    return ok(profile_out(row, current))


@router.get("/models/{role}/credentials")
async def list_credentials(
    role: Role,
    principal: Principal = Depends(require_platform_admin),
    db=Depends(get_db, scope="function"),
):
    """Every key version of the role, newest first, without any value."""
    versions = await db.scalars(
        select(CredentialVersion)
        .where(CredentialVersion.role == role)
        .order_by(CredentialVersion.version.desc())
    )
    return ok([credential_item(v) for v in versions])


@router.post("/models/{role}/credentials/revoke", dependencies=[Depends(require_active_csrf)])
async def revoke_credential(
    role: Role,
    request: Request,
    principal: Principal = Depends(require_platform_admin),
    db=Depends(get_db, scope="function"),
):
    """Revoke the key in force at once: its sealed value is wiped and no agent works in this
    role until a new key is saved."""
    ensure_recent_auth(request, principal)
    current = await db.scalar(
        select(CredentialVersion)
        .where(CredentialVersion.role == role)
        .order_by(CredentialVersion.version.desc())
        .limit(1)
        .with_for_update()
    )
    if current is None or current.state != "active":
        raise APIError(409, "INVALID_STATE", "There is no key in force to revoke")
    current.state, current.ciphertext = "revoked", None
    current.revoked_at, current.revoked_by_user_id = datetime.now(UTC), principal.user.id
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="model.credential_revoked",
        resource_type="model_profile",
        resource_id=role,
        request_id=getattr(request.state, "request_id", None),
        details={"role": role, "credential_version": current.version},
    )
    emit(db, "CredentialRevoked", "credential_version", current.id, role=role)
    await db.flush()
    return ok(credential_item(current))


@router.post("/models/{role}/test", dependencies=[Depends(require_active_csrf)])
async def test_model(
    role: Role,
    request: Request,
    body: ModelTestIn | None = None,
    principal: Principal = Depends(require_platform_admin),
    db=Depends(get_db, scope="function"),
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
    version = await credential(db, role)
    if not key and saved is not None and version is not None:
        key = _config(saved, request.app.state.secret_box, version).api_key.get_secret_value()
    return ok(await probe_model(base_url, model, key or None))


@router.get("/integrations")
async def get_integrations(
    request: Request,
    principal: Principal = Depends(require_platform_admin),
    db=Depends(get_db, scope="function"),
):
    rows = await db.scalars(
        select(IntegrationSecret)
        .where(~IntegrationSecret.name.in_(papers.EMBEDDING_ONLY_SECRETS))
        .order_by(IntegrationSecret.name)
    )
    return ok(
        [
            {
                "name": row.name,
                "configured": True,
                # Saved under another CONNECTION_SECRET_KEY: an admin has to save it again.
                "unreadable": papers.open_key(request.app.state.secret_box, row) is None,
                "updated_at": row.updated_at,
            }
            for row in rows
        ]
    )


@router.put("/integrations/{name}", dependencies=[Depends(require_active_csrf)])
async def put_integration(
    name: str,
    body: IntegrationIn,
    request: Request,
    principal: Principal = Depends(require_platform_admin),
    db=Depends(get_db, scope="function"),
):
    if name in papers.EMBEDDING_ONLY_SECRETS:
        raise APIError(404, "NOT_FOUND", "Set this key in the embedding settings")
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
    db=Depends(get_db, scope="function"),
):
    if name in papers.EMBEDDING_ONLY_SECRETS:
        raise APIError(404, "NOT_FOUND", "Set this key in the embedding settings")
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
