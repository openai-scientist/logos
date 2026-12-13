"""Internal paper service client; project authorization stays in management."""

from typing import Any
from uuid import UUID

import httpx

from management.configuration import store
from management.core.errors import APIError
from management.core.security import service_key_matches
from management.infra.secret_box import SecretBoxError
from management.research.model_profiles import PAPERS_ONLY_SECRET
from management.research.models import IntegrationSecret


def papers_enabled(settings: Any) -> bool:
    return bool(settings.papers_service_url and settings.papers_service_token)


def client_for(state: Any) -> httpx.AsyncClient:
    settings = state.settings
    if not papers_enabled(settings):
        raise APIError(503, "PAPERS_OFF", "Paper indexing is not configured")
    return httpx.AsyncClient(
        base_url=settings.papers_service_url.rstrip("/"),
        headers={"X-Papers-Token": settings.papers_service_token.get_secret_value()},
        timeout=settings.papers_timeout_seconds,
        transport=getattr(state, "papers_transport", None),
    )


EMBEDDING_SCOPE = ("platform", "document_embedding")
#: The admin's Gemini key for document embeddings, sealed among the integration secrets. It is
#: handed only to the Papers service, never to research runs.
GEMINI_SECRET = PAPERS_ONLY_SECRET


async def embedding_preference(db):
    current = await store.head(db, *EMBEDDING_SCOPE)
    return (current.values["provider"], current.version) if current else (None, 0)


async def gemini_key(db, box) -> str | None:
    """The admin's saved Gemini key, or None when none is saved or it cannot be opened."""
    row = await db.get(IntegrationSecret, GEMINI_SECRET, populate_existing=True)
    if row is None or box is None:
        return None
    try:
        return box.open(row.value_encrypted).get("value") or None
    except SecretBoxError:
        return None


def papers_token_matches(settings: Any, candidate: str | None) -> bool:
    token = settings.papers_service_token
    return service_key_matches(token.get_secret_value() if token else None, candidate)


async def submit(
    state: Any, project_id: UUID, file_row: Any, content: bytes, provider=None
) -> dict:
    async with client_for(state) as client:
        response = await client.post(
            "/index",
            data={
                "project_id": str(project_id),
                "file_id": str(file_row.id),
                "sha256": file_row.sha256,
                **({"provider": provider} if provider else {}),
            },
            files={"file": (file_row.original_filename, content, file_row.content_type)},
        )
        response.raise_for_status()
        return response.json()


async def status(state: Any, project_id: UUID, file_id: UUID) -> dict:
    async with client_for(state) as client:
        response = await client.get(f"/index/{file_id}", params={"project_id": str(project_id)})
        response.raise_for_status()
        return response.json()


async def delete(state: Any, project_id: UUID, file_id: UUID) -> None:
    async with client_for(state) as client:
        response = await client.delete(f"/files/{file_id}", params={"project_id": str(project_id)})
        response.raise_for_status()
