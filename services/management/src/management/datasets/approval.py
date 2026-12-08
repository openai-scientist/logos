"""A Project Manager approves or rejects a dataset a Researcher added."""

from datetime import UTC, datetime
from uuid import UUID

from fastapi import APIRouter, Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import (
    ensure_writable_project,
    lock_project_scope,
    require_project_access,
)
from management.audit.service import record_audit
from management.core.responses import ApiResponse, ErrorResponse, ok
from management.core.sessions import Principal, require_active_csrf
from management.datasets.approval_state import DECISION_KINDS, DECISION_STATUS
from management.datasets.schemas import ApprovalDecision, DatasetItem
from management.datasets.service import _dataset_item, _get_dataset, _latest_versions, decider_names
from management.db.session import get_db
from management.notifications.service import notify_project_members

router = APIRouter(prefix="/projects/{project_id}/datasets", tags=["datasets"])


@router.post(
    "/{dataset_id}/approval",
    response_model=ApiResponse[DatasetItem],
    summary="Approve or reject a dataset",
    description=(
        "Project Manager only. An approved dataset may be used in a run by the whole project; "
        "a rejected or pending one may not (409 DATASET_NOT_APPROVED when a run asks for it). "
        "The decision can be changed later. The uploader is notified."
    ),
    responses={
        403: {"model": ErrorResponse, "description": "Project Manager role is required"},
        404: {"model": ErrorResponse, "description": "The project or dataset was not found"},
        409: {"model": ErrorResponse, "description": "The project is archived"},
    },
)
async def decide_dataset_approval(
    project_id: UUID,
    dataset_id: UUID,
    body: ApprovalDecision,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[DatasetItem]:
    await lock_project_scope(db, project_id)
    project, _ = await require_project_access(db, principal, project_id, manage=True, lock=True)
    ensure_writable_project(project)
    dataset = await _get_dataset(db, project_id, dataset_id)
    note = (body.note or "").strip() or None
    dataset.approval_status = DECISION_STATUS[body.decision]
    dataset.approval_decided_by_user_id = principal.user.id
    dataset.approval_decided_at = datetime.now(UTC)
    dataset.approval_note = note
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action=f"dataset.{DECISION_STATUS[body.decision]}",
        resource_type="dataset",
        resource_id=dataset.id,
        project_id=project_id,
        request_id=getattr(request.state, "request_id", None),
        details={"name": dataset.name, "note": note},
    )
    await notify_project_members(
        db,
        project_id,
        DECISION_KINDS[body.decision],
        actor_user_id=principal.user.id,
        only_user_id=dataset.created_by_user_id,
        exclude_user_id=principal.user.id,
        dataset_id=dataset.id,
        note=note,
    )
    await db.flush()
    latest = await _latest_versions(db, [dataset.id])
    return ok(
        _dataset_item(dataset, latest.get(dataset.id), await decider_names(db, [dataset])),
        "Dataset approved" if body.decision == "approve" else "Dataset rejected",
    )
