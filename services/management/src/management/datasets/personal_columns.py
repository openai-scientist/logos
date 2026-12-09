"""Which columns of a dataset hold personal data, as decided by a person.

The preview used to guess on the fly from the header and the cell contents. A decision stored
here wins for its column: `personal` hides every cell, `not personal` shows them. A column nobody
decided stays on the guess, so a new upload is still protected until somebody looks at it.
"""

from datetime import UTC, datetime
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import ensure_writable_project, require_project_access
from management.audit.service import record_audit
from management.core.errors import APIError
from management.core.responses import ApiResponse, ErrorResponse, ok
from management.core.sessions import Principal, require_active_csrf, require_active_principal
from management.datasets.models import (
    Dataset,
    DatasetColumnClassification,
    DatasetVersion,
    DatasetVersionResource,
)
from management.datasets.preview import guess_personal_column
from management.datasets.service import _get_dataset, require_dataset_reader
from management.db.session import get_db

router = APIRouter(
    prefix="/projects/{project_id}/datasets/{dataset_id}/personal-columns", tags=["datasets"]
)

MANAGER = "project_manager"
ERRORS = {
    403: {"model": ErrorResponse, "description": "Not a member who may read this data"},
    404: {"model": ErrorResponse, "description": "The dataset does not exist or is not yours"},
}


class PersonalColumn(BaseModel):
    column: str
    personal: bool
    source: Literal["detected", "confirmed"] = Field(
        description="`detected`: nobody decided, this is the guess from the header. "
        "`confirmed`: a person decided."
    )
    decided_by_user_id: str | None = None
    decided_at: datetime | None = None


class PersonalColumns(BaseModel):
    columns: list[PersonalColumn] = Field(
        description="The columns of the latest version, in file order."
    )
    can_edit: bool = Field(
        description="True for the member who uploaded the dataset and for a Project Manager."
    )


class PersonalColumnChange(BaseModel):
    column: str = Field(min_length=1, max_length=255)
    personal: bool


class PersonalColumnsUpdate(BaseModel):
    columns: list[PersonalColumnChange] = Field(min_length=1, max_length=500)


async def stored_overrides(db: AsyncSession, dataset_id: UUID) -> dict[str, bool]:
    """The decisions made for the dataset, by column name; empty when nobody decided."""
    rows = await db.execute(
        select(DatasetColumnClassification.column_name, DatasetColumnClassification.personal).where(
            DatasetColumnClassification.dataset_id == dataset_id
        )
    )
    return {name: personal for name, personal in rows.all()}


async def _latest_columns(db: AsyncSession, dataset_id: UUID) -> list[str]:
    version = await db.scalar(
        select(DatasetVersion)
        .where(DatasetVersion.dataset_id == dataset_id)
        .order_by(DatasetVersion.version_number.desc())
        .limit(1)
    )
    if version is None:
        return []
    if version.layout != "package":
        return list(version.column_names)
    resources = await db.scalars(
        select(DatasetVersionResource)
        .where(DatasetVersionResource.version_id == version.id)
        .order_by(DatasetVersionResource.position)
    )
    return list(
        dict.fromkeys(name for resource in resources for name in resource.column_names or [])
    )


async def _view(db: AsyncSession, dataset: Dataset, can_edit: bool) -> PersonalColumns:
    stored = {
        row.column_name: row
        for row in await db.scalars(
            select(DatasetColumnClassification).where(
                DatasetColumnClassification.dataset_id == dataset.id
            )
        )
    }
    columns = []
    for name in await _latest_columns(db, dataset.id):
        row = stored.get(name)
        columns.append(
            PersonalColumn(
                column=name,
                personal=row.personal if row else guess_personal_column(name),
                source="confirmed" if row else "detected",
                decided_by_user_id=str(row.decided_by_user_id)
                if row and row.decided_by_user_id
                else None,
                decided_at=row.decided_at if row else None,
            )
        )
    return PersonalColumns(columns=columns, can_edit=can_edit)


def _can_edit(dataset: Dataset, principal: Principal, membership) -> bool:
    is_manager = membership is not None and membership.role_code == MANAGER
    return dataset.created_by_user_id == principal.user.id or is_manager


@router.get(
    "",
    response_model=ApiResponse[PersonalColumns],
    summary="Which columns of a dataset hold personal data",
    description=(
        "Every column of the latest version with the decision in force: the stored one, or the "
        "guess from the header when nobody decided. Same access as a preview."
    ),
    responses=ERRORS,
)
async def read_personal_columns(
    project_id: UUID,
    dataset_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db),
) -> ApiResponse[PersonalColumns]:
    await require_dataset_reader(db, principal, project_id)
    _, membership = await require_project_access(db, principal, project_id)
    dataset = await _get_dataset(db, project_id, dataset_id)
    return ok(await _view(db, dataset, _can_edit(dataset, principal, membership)))


@router.put(
    "",
    response_model=ApiResponse[PersonalColumns],
    summary="Confirm or change which columns hold personal data",
    description=(
        "Only the member who uploaded the dataset or a Project Manager. Each column named is "
        "stored as a decision; columns not named keep what they had. Previews follow the "
        "stored decisions from then on."
    ),
    responses={
        **ERRORS,
        409: {"model": ErrorResponse, "description": "PROJECT_ARCHIVED"},
        422: {"model": ErrorResponse, "description": "UNKNOWN_COLUMN"},
    },
)
async def update_personal_columns(
    project_id: UUID,
    dataset_id: UUID,
    body: PersonalColumnsUpdate,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db),
) -> ApiResponse[PersonalColumns]:
    await require_dataset_reader(db, principal, project_id)
    project, membership = await require_project_access(db, principal, project_id)
    ensure_writable_project(project)
    dataset = await _get_dataset(db, project_id, dataset_id)
    if not _can_edit(dataset, principal, membership):
        raise APIError(
            403,
            "DATASET_STEWARD_ONLY",
            "Only the member who uploaded this dataset or a Project Manager can classify its "
            "columns.",
        )
    known = set(await _latest_columns(db, dataset.id))
    unknown = [change.column for change in body.columns if change.column not in known]
    if unknown:
        raise APIError(422, "UNKNOWN_COLUMN", f"The dataset has no column named {unknown[0]!r}")
    existing = {
        row.column_name: row
        for row in await db.scalars(
            select(DatasetColumnClassification).where(
                DatasetColumnClassification.dataset_id == dataset.id
            )
        )
    }
    now = datetime.now(UTC)
    changed = 0
    for change in body.columns:
        row = existing.get(change.column)
        if row is None:
            db.add(
                DatasetColumnClassification(
                    dataset_id=dataset.id,
                    column_name=change.column,
                    personal=change.personal,
                    decided_by_user_id=principal.user.id,
                    decided_at=now,
                )
            )
            changed += 1
        elif row.personal != change.personal:
            row.personal = change.personal
            row.decided_by_user_id = principal.user.id
            row.decided_at = now
            changed += 1
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="dataset.personal_columns_updated",
        resource_type="dataset",
        resource_id=dataset.id,
        project_id=project_id,
        request_id=getattr(request.state, "request_id", None),
        details={"columns": len(body.columns), "changed": changed},
    )
    await db.flush()
    return ok(await _view(db, dataset, True), "Personal data columns saved")
