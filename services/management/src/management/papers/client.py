"""Internal paper service client; project authorization stays in management."""

from dataclasses import dataclass
from typing import Any
from uuid import UUID

import httpx
from sqlalchemy import select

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
DIMENSIONS = 384
DEFAULT_PROVIDER = "huggingface"
DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


@dataclass(frozen=True)
class EmbeddingProvider:
    id: str
    label: str
    #: Its tag in a Papers pipeline version.
    tag: str
    #: Where its key is kept among the integration secrets.
    secret: str
    #: Models known to give 384 dimensions, offered first; others are tested before saving.
    models: tuple[str, ...]
    needs_key: bool = True
    needs_base_url: bool = False
    #: Shown next to the key: where to get one, and whether others use it.
    key_link: str | None = None
    shared_key: bool = False


#: The providers documents can be embedded on. Hugging Face's key is the Platform's Hugging Face
#: integration key; the others are kept for embeddings only.
PROVIDERS: dict[str, EmbeddingProvider] = {
    p.id: p
    for p in (
        EmbeddingProvider(
            "huggingface",
            "Hugging Face",
            "hf",
            "huggingface",
            (
                "BAAI/bge-small-en-v1.5",
                "sentence-transformers/all-MiniLM-L6-v2",
                "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                "intfloat/multilingual-e5-small",
            ),
            key_link="https://huggingface.co/settings/tokens",
            shared_key=True,
        ),
        EmbeddingProvider(
            "openai",
            "OpenAI",
            "openai",
            "embedding_openai",
            ("text-embedding-3-small", "text-embedding-3-large"),
            key_link="https://platform.openai.com/api-keys",
        ),
        EmbeddingProvider(
            "gemini",
            "Google Gemini",
            "gemini",
            "embedding_gemini",
            ("gemini-embedding-001",),
            key_link="https://aistudio.google.com/apikey",
        ),
        EmbeddingProvider(
            "jina",
            "Jina AI",
            "jina",
            "embedding_jina",
            ("jina-embeddings-v3",),
            key_link="https://jina.ai/api-dashboard/key-manager",
        ),
        EmbeddingProvider(
            "openai_compatible",
            "OpenAI-compatible endpoint",
            "custom",
            "embedding_openai_compatible",
            (),
            needs_key=False,
            needs_base_url=True,
        ),
    )
}
#: Integration secrets that only the Papers service reads.
EMBEDDING_ONLY_SECRETS = frozenset(p.secret for p in PROVIDERS.values() if not p.shared_key)


async def embedding_preference(db) -> tuple[dict, int]:
    """The saved {"provider", "model", "base_url"} and the setting's version; the default
    provider and model before an admin chose one (or after a choice that named no model)."""
    current = await store.head(db, *EMBEDDING_SCOPE)
    values = dict(current.values) if current else {}
    provider = values.get("provider")
    if provider not in PROVIDERS or not values.get("model"):
        return {"provider": DEFAULT_PROVIDER, "model": None, "base_url": None}, (
            current.version if current else 0
        )
    return (
        {"provider": provider, "model": values["model"], "base_url": values.get("base_url")},
        current.version,
    )


def pipeline_matches(pipeline: str | None, provider: str, model: str) -> bool:
    """Whether a document's pipeline version (from the Papers service) used this embedding."""
    tag = PROVIDERS[provider].tag
    return bool(pipeline) and f"-{tag}:{model}-{DIMENSIONS}-" in pipeline


def open_key(box, row: IntegrationSecret | None) -> str | None:
    """The key in a saved row, or None when there is none or it cannot be opened (it was saved
    under another CONNECTION_SECRET_KEY)."""
    if row is None or box is None:
        return None
    try:
        return box.open(row.value_encrypted).get("value") or None
    except SecretBoxError:
        return None


async def provider_key(db, box, provider: str) -> str | None:
    """A provider's saved key, or None when none is saved or it cannot be opened."""
    row = await db.get(IntegrationSecret, PROVIDERS[provider].secret, populate_existing=True)
    return open_key(box, row)


async def unreadable_keys(db, box) -> list[str]:
    """The providers whose key is saved but cannot be opened: an admin has to save it again."""
    rows = {row.name: row for row in await db.scalars(select(IntegrationSecret))}
    return [
        name
        for name, provider in PROVIDERS.items()
        if provider.secret in rows and open_key(box, rows[provider.secret]) is None
    ]


def papers_token_matches(settings: Any, candidate: str | None) -> bool:
    token = settings.papers_service_token
    return service_key_matches(token.get_secret_value() if token else None, candidate)


async def submit(
    state: Any, project_id: UUID, file_row: Any, content: bytes, embedding=None
) -> dict:
    embedding = embedding or {}
    async with client_for(state) as client:
        response = await client.post(
            "/index",
            data={
                "project_id": str(project_id),
                "file_id": str(file_row.id),
                "sha256": file_row.sha256,
                **({"provider": embedding["provider"]} if embedding.get("model") else {}),
                **({"model": embedding["model"]} if embedding.get("model") else {}),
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
        if detail.lower().startswith("save a"):
            return APIError(
                409,
                "EMBEDDING_NOT_CONFIGURED",
                "Document search needs a key for the embedding provider; an admin sets it in "
                "Models & Providers → Embedding model.",
            )
        return APIError(
            409,
            "PAPERS_REINDEX_REQUIRED",
            "These documents were indexed with an embedding model that is no longer used. "
            "An admin saves the embedding model in Models & Providers to reindex them.",
        )
    return APIError(502, "PAPERS_UNAVAILABLE", message)
