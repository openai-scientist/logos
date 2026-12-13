"""Internal paper service client; project authorization stays in management."""

from typing import Any
from uuid import UUID

import httpx

from management.configuration import store
from management.core.errors import APIError
from management.core.security import service_key_matches
from management.infra.secret_box import SecretBoxError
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
#: Documents are embedded on the Hugging Face Inference API with the platform's Hugging Face key
#: (the "huggingface" integration secret) and the model the admin chose here.
HF_SECRET = "huggingface"
DIMENSIONS = 384
DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
#: Models known to give 384 dimensions, offered as suggestions; any other 384-dimension
#: feature-extraction model on Hugging Face works too.
SUGGESTED_MODELS = (
    "BAAI/bge-small-en-v1.5",
    "sentence-transformers/all-MiniLM-L6-v2",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "intfloat/multilingual-e5-small",
)


async def embedding_preference(db):
    """The chosen model and the setting's version; (None, 0) before an admin chose one. An
    earlier "local"/"gemini" choice is no model."""
    current = await store.head(db, *EMBEDDING_SCOPE)
    return (current.values.get("model"), current.version) if current else (None, 0)


def pipeline_matches(pipeline: str | None, model: str) -> bool:
    """Whether a document's pipeline version (from the Papers service) used ``model``."""
    return bool(pipeline) and f"-hf:{model}-{DIMENSIONS}-" in pipeline


async def hf_token(db, box) -> str | None:
    """The platform's Hugging Face key, or None when none is saved or it cannot be opened."""
    row = await db.get(IntegrationSecret, HF_SECRET, populate_existing=True)
    if row is None or box is None:
        return None
    try:
        return box.open(row.value_encrypted).get("value") or None
    except SecretBoxError:
        return None


def papers_token_matches(settings: Any, candidate: str | None) -> bool:
    token = settings.papers_service_token
    return service_key_matches(token.get_secret_value() if token else None, candidate)


async def submit(state: Any, project_id: UUID, file_row: Any, content: bytes, model=None) -> dict:
    async with client_for(state) as client:
        response = await client.post(
            "/index",
            data={
                "project_id": str(project_id),
                "file_id": str(file_row.id),
                "sha256": file_row.sha256,
                **({"model": model} if model else {}),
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


def retrieval_error(exc: Exception, message: str) -> APIError:
    """What a failed search of the Papers service means for the person asking. A 409 is an index
    that needs reindexing or an embedding without its Hugging Face key, not an outage."""
    if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 409:
        try:
            detail = str(exc.response.json().get("detail") or "")
        except ValueError:
            detail = ""
        if "token" in detail.lower():
            return APIError(
                409,
                "EMBEDDING_NOT_CONFIGURED",
                "Document search needs a Hugging Face key with access to Inference Providers; "
                "an admin sets it in Models & Providers → Embedding model.",
            )
        return APIError(
            409,
            "PAPERS_REINDEX_REQUIRED",
            "These documents were indexed with an embedding model that is no longer used. "
            "An admin saves the Hugging Face embedding model in Models & Providers "
            "to reindex them.",
        )
    return APIError(502, "PAPERS_UNAVAILABLE", message)
