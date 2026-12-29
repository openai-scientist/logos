"""Who may use a dataset: the approval state, set when data arrives and when a manager decides.

The project setting `data.approval` chooses. `none` (the default): everything added is
`approved` at once. `manager`: a dataset a Project Manager adds is approved at once; one a
Researcher adds waits as `pending` until a Project Manager approves it, and a new version from a
Researcher puts the dataset back to `pending`. Changing the setting touches no existing dataset.

Only an `approved` dataset may start a run (409 DATASET_NOT_APPROVED); the project can
still read, preview and download a pending one.
"""

from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.core.roles import ProjectRole
from management.datasets.models import Dataset
from management.notifications.service import notify_project_members
from management.projects.models import ProjectMembership
from management.projects.settings_service import effective_section

PENDING_KIND = "dataset_pending_approval"
DECISION_KINDS = {"approve": "dataset_approved", "reject": "dataset_rejected"}
DECISION_STATUS = {"approve": "approved", "reject": "rejected"}


async def is_active_manager(db: AsyncSession, project_id: UUID, user_id: UUID) -> bool:
    role = await db.scalar(
        select(ProjectMembership.role_code).where(
            ProjectMembership.project_id == project_id,
            ProjectMembership.user_id == user_id,
            ProjectMembership.status == "active",
        )
    )
    return role == ProjectRole.MANAGER


async def _ask_managers(db: AsyncSession, dataset: Dataset, uploader_id: UUID) -> None:
    await notify_project_members(
        db,
        dataset.project_id,
        PENDING_KIND,
        actor_user_id=uploader_id,
        roles=[ProjectRole.MANAGER],
        exclude_user_id=uploader_id,
        dataset_id=dataset.id,
    )


async def approval_required(db: AsyncSession, project_id: UUID) -> bool:
    """True when the project's `data.approval` setting is `manager` (the default is `none`)."""
    return (await effective_section(db, project_id, "data")).get("approval") == "manager"


async def settle_new_dataset(db: AsyncSession, dataset: Dataset, uploader_id: UUID) -> None:
    """With approval off, usable at once. With approval on, a Project Manager's own dataset is
    approved at once and anyone else's waits."""
    if not await approval_required(db, dataset.project_id):
        dataset.approval_status = "approved"
        dataset.approval_decided_by_user_id = None
        dataset.approval_decided_at = None
        dataset.approval_note = None
        return
    if await is_active_manager(db, dataset.project_id, uploader_id):
        dataset.approval_status = "approved"
        dataset.approval_decided_by_user_id = uploader_id
        dataset.approval_decided_at = datetime.now(UTC)
        dataset.approval_note = None
        return
    dataset.approval_status = "pending"
    dataset.approval_decided_by_user_id = None
    dataset.approval_decided_at = None
    dataset.approval_note = None
    await _ask_managers(db, dataset, uploader_id)


async def settle_new_version(db: AsyncSession, dataset_id: UUID, uploader_id: UUID) -> None:
    """The dataset changed now. A manager's new version leaves the status as it is; a
    Researcher's puts it back to pending (what was approved was the earlier version)."""
    dataset = await db.get(Dataset, dataset_id, with_for_update=True)
    if dataset is not None:
        dataset.updated_at = datetime.now(UTC)
    if (
        dataset is None
        or not await approval_required(db, dataset.project_id)
        or await is_active_manager(db, dataset.project_id, uploader_id)
    ):
        return
    was_pending = dataset.approval_status == "pending"
    dataset.approval_status = "pending"
    dataset.approval_decided_by_user_id = None
    dataset.approval_decided_at = None
    dataset.approval_note = None
    if not was_pending:
        await _ask_managers(db, dataset, uploader_id)


async def ensure_dataset_approved(db: AsyncSession, dataset_id: UUID) -> None:
    """409 DATASET_NOT_APPROVED unless a Project Manager has approved the dataset."""
    status = await db.scalar(select(Dataset.approval_status).where(Dataset.id == dataset_id))
    if status is not None and status != "approved":
        raise APIError(
            409,
            "DATASET_NOT_APPROVED",
            "Wait for a Project Manager to approve this dataset before using it in a run.",
        )
