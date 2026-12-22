"""The profile of a dataset version's tables: read it, and run its failed checks again."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, Response
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import require_project_access
from management.core.errors import APIError
from management.core.responses import ApiResponse, ok
from management.core.sessions import Principal, require_active_csrf, require_active_principal
from management.datasets import profile_views, profiling
from management.datasets.models import Dataset, DatasetVersion
from management.datasets.personal_columns import stored_overrides
from management.datasets.service import require_dataset_reader
from management.db.session import get_db
from management.projects.settings_service import effective_section

router = APIRouter(prefix="/projects/{project_id}/datasets", tags=["datasets"])

NO_STORE = {"Cache-Control": "no-store"}


async def _tables(
    db: AsyncSession, project_id: UUID, dataset_id: UUID, version_id: UUID
) -> list[DatasetVersion | profiling.CombinedTable]:
    """The tables a version is profiled as: the Intakes of an original file (one per sheet), the
    Intake itself, or the one table a package's files combine into."""
    dataset = await db.get(Dataset, dataset_id)
    version = await db.get(DatasetVersion, version_id)
    if (
        dataset is None
        or dataset.project_id != project_id
        or version is None
        or version.dataset_id != dataset_id
    ):
        raise APIError(404, "NOT_FOUND", "Dataset version was not found")
    if version.kind == "intake":
        return [version]
    if version.layout == "package":
        combined = profiling.combined_table(version)
        return [combined] if combined is not None else []
    if version.kind != "original":
        return []
    return list(
        await db.scalars(
            select(DatasetVersion)
            .where(
                DatasetVersion.kind == "intake",
                DatasetVersion.parent_version_id == version.id,
                DatasetVersion.output_sha256.is_not(None),
            )
            .order_by(DatasetVersion.created_at)
        )
    )


@router.get(
    "/{dataset_id}/versions/{version_id}/profile",
    response_model=ApiResponse[dict[str, Any]],
    summary="Read the profile of a dataset version",
    description=(
        "Each table of the version (one per sheet of a workbook; for a package, the table its "
        "files combine into) with the state of its upload "
        "checks and what is known so far: the statistics of each column, the columns that look "
        "personal, and the Data Workspace checks that need no role and no outcome. Checks run in "
        "the background after upload; poll until `status` is `ready` or `partial`. When the "
        "project masks personal data, a personal column shows counts but none of its values."
    ),
)
async def read_profile(
    project_id: UUID,
    dataset_id: UUID,
    version_id: UUID,
    response: Response,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    await require_dataset_reader(db, principal, project_id)
    tables = await _tables(db, project_id, dataset_id, version_id)
    data = await effective_section(db, project_id, "data")
    masking = bool(data["pii"] and data["mask"])
    decided = await stored_overrides(db, dataset_id)
    profiles = [
        profiling.table_profile(
            table,
            await profiling.current_checks(db, table.output_sha256),
            decided,
            masking=masking,
        )
        for table in tables
    ]
    await db.commit()
    response.headers.update(NO_STORE)
    statuses = {p["status"] for p in profiles}
    if not profiles:
        overall = "unavailable"
    elif statuses <= {"ready"}:
        overall = "ready"
    elif statuses <= {"ready", "partial"}:
        overall = "partial"
    else:
        overall = "profiling"
    return ok({"status": overall, "masking": masking, "tables": profiles})


@router.post(
    "/{dataset_id}/versions/{version_id}/profile/retry",
    response_model=ApiResponse[dict[str, Any]],
    summary="Run the failed profile checks of a dataset version again",
)
async def retry_profile(
    project_id: UUID,
    dataset_id: UUID,
    version_id: UUID,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    await require_project_access(db, principal, project_id, contribute=True)
    tables = await _tables(db, project_id, dataset_id, version_id)
    queued = 0
    for table in tables:
        for row in (await profiling.current_checks(db, table.output_sha256)).values():
            if row.status == "failed":
                row.status, row.error_kind, row.attempts = "queued", None, 0
                queued += 1
    await db.commit()
    return ok({"queued": queued})


class ProfileViews(BaseModel):
    columns: list[str] = Field(min_length=1, max_length=profile_views.MAX_COLUMNS)


@router.post(
    "/{dataset_id}/versions/{version_id}/profile/views",
    response_model=ApiResponse[dict[str, Any]],
    summary="Record the columns whose distribution the reader saw in the profile",
    description=(
        "Called when the profile shows what columns hold (their distribution or common values). "
        "A Data Workspace that later seals on one of these columns records that it was seen "
        "before the seal. Only the first view of each column by each reader is kept."
    ),
)
async def record_profile_views(
    project_id: UUID,
    dataset_id: UUID,
    version_id: UUID,
    body: ProfileViews,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    await require_dataset_reader(db, principal, project_id)
    tables = await _tables(db, project_id, dataset_id, version_id)
    recorded = 0
    for table in tables:
        recorded += await profile_views.record_views(db, table, principal.user.id, body.columns)
    await db.commit()
    return ok({"recorded": recorded})
