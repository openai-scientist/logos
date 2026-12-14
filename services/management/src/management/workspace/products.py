"""Persisted provenance and verification for Workspace product manifests."""

from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from logos_data.product import ProductDraft, seal_product, sha256, verify_product
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.workspace import runs
from management.workspace.models import StudyRecord, Workspace


async def publication(
    db: AsyncSession,
    workspace: Workspace,
    draft: ProductDraft,
    *,
    kind: str,
    product_id: str,
    version: int,
    previous: dict | None,
    actor_user_id: UUID | None,
) -> dict[str, Any]:
    run = await runs.open_run(db, workspace.id)
    return seal_product(
        draft,
        product={"kind": kind, "id": product_id, "version": version, "previous": previous},
        producer={
            "study_id": str(workspace.project_id),
            "workspace_id": str(workspace.id),
            "run_id": run.id if run else None,
            "published_by": str(actor_user_id) if actor_user_id else None,
            "published_at": datetime.now(UTC).isoformat(),
        },
    )


def verified(row: StudyRecord) -> dict[str, Any] | None:
    """Legacy records have no manifest. A new record must match its bound contents."""
    manifest = row.payload.get("product")
    if manifest is None:
        return None
    if not verify_product(manifest) or manifest["result"].get("content_sha256") != sha256(
        row.payload.get("data")
    ):
        raise APIError(409, "PRODUCT_INTEGRITY", "The published product does not match its hash")
    return manifest
