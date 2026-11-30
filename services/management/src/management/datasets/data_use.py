"""Data stewards and data-use requests.

The member who uploaded a dataset is its steward. Any member who may read the project's data can
ask to use a dataset, stating a purpose. The steward approves or rejects. When the steward is the
one asking, a Project Manager decides instead, so nobody approves their own request.

An approved request is a grant. The Platform records and exposes grants; it does not stop a run.
The run service reads them at admission through `GET .../use-grants` (see docs/data-use.md).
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
from management.core.roles import ProjectRole
from management.core.sessions import Principal, require_active_csrf, require_active_principal
from management.datasets.models import Dataset, DatasetUseRequest
from management.datasets.service import _get_dataset, require_dataset_reader
from management.db.session import get_db
from management.identity.models import User
from management.projects.models import ProjectMembership

router = APIRouter(prefix="/projects/{project_id}/datasets/{dataset_id}", tags=["data-use"])

Status = Literal["requested", "approved", "rejected", "cancelled"]
ERRORS = {
    403: {"model": ErrorResponse, "description": "Not a member who may read this data"},
    404: {"model": ErrorResponse, "description": "The dataset does not exist or is not yours"},
}


class Person(BaseModel):
    user_id: str
    display_name: str


class UseRequestItem(BaseModel):
    id: str
    project_id: str
    dataset_id: str
    requester: Person
    purpose: str
    status: Status
    steward: Person | None = Field(description="Who uploaded the dataset; null if they have left.")
    decided_by: Person | None
    decision_note: str | None
    created_at: datetime
    decided_at: datetime | None
    can_decide: bool = Field(description="True when the caller may approve or reject it now.")
    can_cancel: bool = Field(description="True for the requester while it is open.")


class UseGrantStatus(BaseModel):
    steward: Person | None
    is_steward: bool
    status: Literal["none", "requested", "approved", "rejected"] = Field(
        description="The caller's own standing: the latest of their requests, or `none`."
    )
    request: UseRequestItem | None = Field(description="The caller's latest request, if any.")
    pending_for_you: int = Field(description="Open requests the caller may decide on this dataset.")


class UseRequestCreate(BaseModel):
    purpose: str = Field(min_length=3, max_length=1000)


class UseDecision(BaseModel):
    note: str | None = Field(default=None, max_length=1000)


class UseGrant(BaseModel):
    user_id: str
    request_id: str
    purpose: str
    approved_by_user_id: str | None
    approved_at: datetime


async def _members(db: AsyncSession, project_id: UUID) -> dict[UUID, str]:
    """Active members of the project and their role."""
    rows = await db.execute(
        select(ProjectMembership.user_id, ProjectMembership.role_code).where(
            ProjectMembership.project_id == project_id, ProjectMembership.status == "active"
        )
    )
    return {user_id: role for user_id, role in rows.all()}


def approver_ids(dataset: Dataset, requester_id: UUID, members: dict[UUID, str]) -> set[UUID]:
    """Who may decide a request: the steward, or the Project Managers when the steward is the
    requester or has left the project. Never the requester."""
    steward = dataset.created_by_user_id
    if steward != requester_id and steward in members:
        return {steward}
    return {uid for uid, role in members.items() if role == ProjectRole.MANAGER} - {requester_id}


async def _people(db: AsyncSession, ids: set[UUID]) -> dict[UUID, Person]:
    if not ids:
        return {}
    rows = await db.execute(select(User.id, User.display_name, User.email).where(User.id.in_(ids)))
    return {
        uid: Person(user_id=str(uid), display_name=name or email) for uid, name, email in rows.all()
    }


async def _items(
    db: AsyncSession, rows: list[DatasetUseRequest], dataset: Dataset, principal: Principal
) -> list[UseRequestItem]:
    members = await _members(db, dataset.project_id)
    ids = {dataset.created_by_user_id}
    for row in rows:
        ids.add(row.requester_user_id)
        if row.decided_by_user_id:
            ids.add(row.decided_by_user_id)
    people = await _people(db, ids)
    steward = people.get(dataset.created_by_user_id)
    items = []
    for row in rows:
        open_ = row.status == "requested"
        approvers = approver_ids(dataset, row.requester_user_id, members) if open_ else set()
        items.append(
            UseRequestItem(
                id=str(row.id),
                project_id=str(row.project_id),
                dataset_id=str(row.dataset_id),
                requester=people.get(row.requester_user_id)
                or Person(user_id=str(row.requester_user_id), display_name="Deleted user"),
                purpose=row.purpose,
                status=row.status,
                steward=steward,
                decided_by=people.get(row.decided_by_user_id) if row.decided_by_user_id else None,
                decision_note=row.decision_note,
                created_at=row.created_at,
                decided_at=row.decided_at,
                can_decide=principal.user.id in approvers,
                can_cancel=open_ and row.requester_user_id == principal.user.id,
            )
        )
    return items


async def _requests(db: AsyncSession, dataset_id: UUID) -> list[DatasetUseRequest]:
    return list(
        await db.scalars(
            select(DatasetUseRequest)
            .where(DatasetUseRequest.dataset_id == dataset_id)
            .order_by(DatasetUseRequest.created_at.desc(), DatasetUseRequest.id.desc())
        )
    )


def _is_manager(membership) -> bool:
    return membership is not None and membership.role_code == ProjectRole.MANAGER


@router.get(
    "/use-requests",
    response_model=ApiResponse[list[UseRequestItem]],
    summary="Requests to use a dataset",
    description=(
        "Newest first. The steward and the Project Managers see every request; anyone else sees "
        "their own."
    ),
    responses=ERRORS,
)
async def list_use_requests(
    project_id: UUID,
    dataset_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db),
) -> ApiResponse[list[UseRequestItem]]:
    await require_dataset_reader(db, principal, project_id)
    _, membership = await require_project_access(db, principal, project_id)
    dataset = await _get_dataset(db, project_id, dataset_id)
    rows = await _requests(db, dataset.id)
    sees_all = _is_manager(membership) or dataset.created_by_user_id == principal.user.id
    if not sees_all:
        rows = [row for row in rows if row.requester_user_id == principal.user.id]
    return ok(await _items(db, rows, dataset, principal))


@router.get(
    "/use-grant",
    response_model=ApiResponse[UseGrantStatus],
    summary="The caller's standing for using a dataset",
    responses=ERRORS,
)
async def read_use_grant(
    project_id: UUID,
    dataset_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db),
) -> ApiResponse[UseGrantStatus]:
    await require_dataset_reader(db, principal, project_id)
    dataset = await _get_dataset(db, project_id, dataset_id)
    rows = await _requests(db, dataset.id)
    mine = [row for row in rows if row.requester_user_id == principal.user.id]
    items = await _items(db, mine[:1], dataset, principal)
    members = await _members(db, project_id)
    pending = sum(
        1
        for row in rows
        if row.status == "requested"
        and principal.user.id in approver_ids(dataset, row.requester_user_id, members)
    )
    people = await _people(db, {dataset.created_by_user_id})
    latest = mine[0].status if mine else "none"
    return ok(
        UseGrantStatus(
            steward=people.get(dataset.created_by_user_id),
            is_steward=dataset.created_by_user_id == principal.user.id,
            status="none" if latest == "cancelled" else latest,
            request=items[0] if items else None,
            pending_for_you=pending,
        )
    )


@router.post(
    "/use-requests",
    response_model=ApiResponse[UseRequestItem],
    status_code=201,
    summary="Ask to use a dataset",
    responses={
        **ERRORS,
        409: {"model": ErrorResponse, "description": "REQUEST_OPEN or ALREADY_GRANTED"},
    },
)
async def create_use_request(
    project_id: UUID,
    dataset_id: UUID,
    body: UseRequestCreate,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db),
) -> ApiResponse[UseRequestItem]:
    await require_dataset_reader(db, principal, project_id)
    project, _ = await require_project_access(db, principal, project_id)
    ensure_writable_project(project)
    dataset = await _get_dataset(db, project_id, dataset_id)
    mine = [
        row for row in await _requests(db, dataset.id) if row.requester_user_id == principal.user.id
    ]
    if any(row.status == "requested" for row in mine):
        raise APIError(
            409, "REQUEST_OPEN", "You already asked to use this dataset. Wait for the answer."
        )
    if any(row.status == "approved" for row in mine):
        raise APIError(409, "ALREADY_GRANTED", "You may already use this dataset.")
    row = DatasetUseRequest(
        project_id=project_id,
        dataset_id=dataset.id,
        requester_user_id=principal.user.id,
        steward_user_id=dataset.created_by_user_id,
        purpose=body.purpose.strip(),
        status="requested",
    )
    db.add(row)
    await db.flush()
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="dataset.use_requested",
        resource_type="dataset",
        resource_id=dataset.id,
        project_id=project_id,
        request_id=getattr(request.state, "request_id", None),
        details={"request_id": str(row.id)},
    )
    return ok((await _items(db, [row], dataset, principal))[0], "Request sent")


async def _open_request(db: AsyncSession, dataset: Dataset, request_id: UUID) -> DatasetUseRequest:
    row = await db.scalar(
        select(DatasetUseRequest)
        .where(DatasetUseRequest.id == request_id, DatasetUseRequest.dataset_id == dataset.id)
        .with_for_update()
    )
    if row is None:
        raise APIError(404, "NOT_FOUND", "Request was not found")
    return row


async def _decide(
    project_id: UUID,
    dataset_id: UUID,
    request_id: UUID,
    verdict: Literal["approved", "rejected"],
    body: UseDecision,
    request: Request,
    principal: Principal,
    db: AsyncSession,
) -> ApiResponse[UseRequestItem]:
    await require_dataset_reader(db, principal, project_id)
    project, _ = await require_project_access(db, principal, project_id)
    ensure_writable_project(project)
    dataset = await _get_dataset(db, project_id, dataset_id)
    row = await _open_request(db, dataset, request_id)
    if row.requester_user_id == principal.user.id:
        raise APIError(403, "SELF_APPROVAL", "Nobody decides their own request.")
    members = await _members(db, project_id)
    if principal.user.id not in approver_ids(dataset, row.requester_user_id, members):
        raise APIError(
            403,
            "NOT_AN_APPROVER",
            "Only the dataset's steward decides this request, or a Project Manager when the "
            "steward is the one asking.",
        )
    if row.status != "requested":
        raise APIError(409, "ALREADY_DECIDED", "This request was already answered.")
    row.status = verdict
    row.decided_by_user_id = principal.user.id
    row.decision_note = (body.note or "").strip() or None
    row.decided_at = datetime.now(UTC)
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="dataset.use_approved" if verdict == "approved" else "dataset.use_rejected",
        resource_type="dataset",
        resource_id=dataset.id,
        project_id=project_id,
        request_id=getattr(request.state, "request_id", None),
        details={"request_id": str(row.id), "requester_user_id": str(row.requester_user_id)},
    )
    await db.flush()
    return ok(
        (await _items(db, [row], dataset, principal))[0],
        "Request approved" if verdict == "approved" else "Request rejected",
    )


@router.post(
    "/use-requests/{request_id}/approve",
    response_model=ApiResponse[UseRequestItem],
    summary="Approve a request to use the dataset",
    responses={
        **ERRORS,
        409: {"model": ErrorResponse, "description": "ALREADY_DECIDED"},
    },
)
async def approve_use_request(
    project_id: UUID,
    dataset_id: UUID,
    request_id: UUID,
    request: Request,
    body: UseDecision | None = None,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db),
) -> ApiResponse[UseRequestItem]:
    return await _decide(
        project_id,
        dataset_id,
        request_id,
        "approved",
        body or UseDecision(),
        request,
        principal,
        db,
    )


@router.post(
    "/use-requests/{request_id}/reject",
    response_model=ApiResponse[UseRequestItem],
    summary="Reject a request to use the dataset",
    responses={
        **ERRORS,
        409: {"model": ErrorResponse, "description": "ALREADY_DECIDED"},
    },
)
async def reject_use_request(
    project_id: UUID,
    dataset_id: UUID,
    request_id: UUID,
    request: Request,
    body: UseDecision | None = None,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db),
) -> ApiResponse[UseRequestItem]:
    return await _decide(
        project_id,
        dataset_id,
        request_id,
        "rejected",
        body or UseDecision(),
        request,
        principal,
        db,
    )


@router.post(
    "/use-requests/{request_id}/cancel",
    response_model=ApiResponse[UseRequestItem],
    summary="Withdraw your own open request",
    responses={**ERRORS, 409: {"model": ErrorResponse, "description": "ALREADY_DECIDED"}},
)
async def cancel_use_request(
    project_id: UUID,
    dataset_id: UUID,
    request_id: UUID,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db),
) -> ApiResponse[UseRequestItem]:
    await require_dataset_reader(db, principal, project_id)
    await require_project_access(db, principal, project_id)
    dataset = await _get_dataset(db, project_id, dataset_id)
    row = await _open_request(db, dataset, request_id)
    if row.requester_user_id != principal.user.id:
        raise APIError(404, "NOT_FOUND", "Request was not found")
    if row.status != "requested":
        raise APIError(409, "ALREADY_DECIDED", "This request was already answered.")
    row.status = "cancelled"
    row.decided_at = datetime.now(UTC)
    await db.flush()
    return ok((await _items(db, [row], dataset, principal))[0], "Request withdrawn")


@router.get(
    "/use-grants",
    response_model=ApiResponse[list[UseGrant]],
    summary="The grants in force for a dataset",
    description=(
        "For the run service at admission: the approved requests, one per user. Pass `user_id` "
        "to ask about one person. The Platform does not enforce anything on this; the caller "
        "decides what a missing grant means."
    ),
    responses=ERRORS,
)
async def list_use_grants(
    project_id: UUID,
    dataset_id: UUID,
    user_id: UUID | None = None,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db),
) -> ApiResponse[list[UseGrant]]:
    await require_dataset_reader(db, principal, project_id)
    dataset = await _get_dataset(db, project_id, dataset_id)
    grants: dict[UUID, DatasetUseRequest] = {}
    for row in reversed(await _requests(db, dataset.id)):
        if row.status == "approved":
            grants[row.requester_user_id] = row
    wanted = [g for uid, g in grants.items() if user_id is None or uid == user_id]
    return ok(
        [
            UseGrant(
                user_id=str(g.requester_user_id),
                request_id=str(g.id),
                purpose=g.purpose,
                approved_by_user_id=str(g.decided_by_user_id) if g.decided_by_user_id else None,
                approved_at=g.decided_at or g.created_at,
            )
            for g in wanted
        ]
    )
