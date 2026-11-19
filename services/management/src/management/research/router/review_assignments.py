"""Independent review of a run: a Project Manager assigns one reviewer on the run's snapshot.

The assignment opens an `independent_review` request bound to the snapshot's digest; only the
assigned reviewer may vote on it, never the run's author or anyone who decided on the run, and
never after declaring a conflict of interest. A vote on another digest is refused as stale.
"""

from datetime import datetime
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.pdp import active_membership
from management.access.service import lock_project_scope, require_project_access
from management.audit.service import record_audit
from management.authority.models import ApprovalRequest
from management.authority.service import close_request, digest_of, request_approval
from management.core.errors import APIError
from management.core.responses import ApiResponse, ok
from management.core.roles import ProjectRole
from management.core.sessions import Principal, require_active_csrf, require_active_principal
from management.db.session import get_db
from management.research.models import (
    ConflictDeclaration,
    ReviewAssignment,
    StageDecision,
    StageRun,
)
from management.research.service import get_run

router = APIRouter(tags=["review"])
RUN = "/projects/{project_id}/runs/{run_id}/review-assignments"


class AssignIn(BaseModel):
    reviewer_user_id: UUID
    reason: str | None = Field(default=None, max_length=2000)


class ReasonIn(BaseModel):
    reason: str = Field(min_length=1, max_length=2000)


class AssignmentItem(BaseModel):
    id: str
    project_id: str
    run_id: str
    reviewer_user_id: str
    assigned_by_user_id: str
    state: str = Field(description="assigned, declined, withdrawn (a conflict), replaced, closed")
    subject_digest: str = Field(description="The digest of the snapshot the review is asked on.")
    snapshot: dict
    approval_request_id: str
    reason: str | None
    created_at: datetime
    closed_at: datetime | None


def _item(row: ReviewAssignment) -> AssignmentItem:
    return AssignmentItem(
        id=str(row.id),
        project_id=str(row.project_id),
        run_id=str(row.run_id),
        reviewer_user_id=str(row.reviewer_user_id),
        assigned_by_user_id=str(row.assigned_by_user_id),
        state=row.state,
        subject_digest=row.subject_digest,
        snapshot=row.snapshot,
        approval_request_id=str(row.approval_request_id),
        reason=row.reason,
        created_at=row.created_at,
        closed_at=row.closed_at,
    )


async def _snapshot(db: AsyncSession, run) -> dict:
    stages = await db.scalars(
        select(StageRun)
        .where(StageRun.research_run_id == run.id)
        .order_by(StageRun.iteration, StageRun.created_at, StageRun.id)
    )
    return {
        "run_id": str(run.id),
        "stages": [
            {
                "stage_run_id": str(s.id),
                "stage_key": s.stage_key,
                "status": s.status,
                "published_artifact_id": (s.config_snapshot or {}).get("published_artifact_id"),
            }
            for s in stages
        ],
    }


async def _responsible(db: AsyncSession, run) -> set[UUID]:
    """The run's author and everyone who decided anything on it."""
    deciders = await db.scalars(
        select(StageDecision.decided_by_user_id)
        .join(StageRun, StageRun.id == StageDecision.stage_run_id)
        .where(StageRun.research_run_id == run.id, StageDecision.decided_by_user_id.is_not(None))
    )
    return {run.created_by_user_id, *deciders}


async def _close(db, row: ReviewAssignment, state: str, reason: str | None, actor) -> None:
    row.state, row.reason, row.closed_at = state, reason, datetime.now().astimezone()
    request = await db.get(ApprovalRequest, row.approval_request_id, with_for_update=True)
    if request is not None:
        await close_request(db, request, state="withdrawn", reason=reason, actor_user_id=actor)


@router.post(RUN, response_model=ApiResponse[AssignmentItem], status_code=201)
async def assign_reviewer(
    project_id: UUID,
    run_id: UUID,
    body: AssignIn,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[AssignmentItem]:
    await lock_project_scope(db, project_id)
    await require_project_access(db, principal, project_id, manage=True, lock=True)
    run = await get_run(db, project_id, run_id, lock=True)
    if body.reviewer_user_id in await _responsible(db, run):
        raise APIError(
            403,
            "SELF_APPROVAL",
            "The run's author or someone who decided on it cannot review it independently.",
            reason="M05.SOD_VIOLATION",
        )
    membership = await active_membership(db, body.reviewer_user_id, project_id)
    if membership is None or membership.role_code != ProjectRole.REVIEWER:
        raise APIError(422, "VALIDATION_FAILED", "The reviewer must be a Reviewer of the project")
    conflict = await db.scalar(
        select(ConflictDeclaration.id).where(
            ConflictDeclaration.run_id == run.id,
            ConflictDeclaration.user_id == body.reviewer_user_id,
        )
    )
    if conflict is not None:
        raise APIError(
            403, "FORBIDDEN", "This reviewer declared a conflict of interest on the run."
        )
    for open_row in await db.scalars(
        select(ReviewAssignment).where(
            ReviewAssignment.run_id == run.id, ReviewAssignment.state == "assigned"
        )
    ):
        await _close(db, open_row, "replaced", body.reason, principal.user.id)
    snapshot = await _snapshot(db, run)
    digest = digest_of(snapshot)
    assignment_id = uuid4()
    approval = await request_approval(
        db,
        project_id=project_id,
        kind="independent_review",
        subject_type="research_run",
        subject_id=str(run.id),
        subject_digest=digest,
        requested_by_user_id=principal.user.id,
        idempotency_key=f"review:{assignment_id}",
        summary={"run_id": str(run.id), "reviewer_user_id": str(body.reviewer_user_id)},
        notify_user_id=body.reviewer_user_id,
    )
    row = ReviewAssignment(
        id=assignment_id,
        project_id=project_id,
        run_id=run.id,
        reviewer_user_id=body.reviewer_user_id,
        assigned_by_user_id=principal.user.id,
        subject_digest=digest,
        snapshot=snapshot,
        approval_request_id=approval.id,
        reason=body.reason,
    )
    db.add(row)
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="review.assigned",
        resource_type="review_assignment",
        resource_id=assignment_id,
        project_id=project_id,
        details={"run_id": str(run.id), "reviewer_user_id": str(body.reviewer_user_id)},
    )
    await db.flush()
    return ok(_item(row), "Reviewer assigned")


@router.get(RUN, response_model=ApiResponse[list[AssignmentItem]])
async def list_run_assignments(
    project_id: UUID,
    run_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[AssignmentItem]]:
    await require_project_access(db, principal, project_id)
    run = await get_run(db, project_id, run_id)
    rows = await db.scalars(
        select(ReviewAssignment)
        .where(ReviewAssignment.run_id == run.id)
        .order_by(ReviewAssignment.created_at)
    )
    return ok([_item(r) for r in rows])


@router.get("/review-assignments", response_model=ApiResponse[list[AssignmentItem]])
async def my_assignments(
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[AssignmentItem]]:
    """The snapshots you are asked to review, open ones first, in projects you still belong to."""
    rows = await db.scalars(
        select(ReviewAssignment)
        .where(ReviewAssignment.reviewer_user_id == principal.user.id)
        .order_by(ReviewAssignment.state != "assigned", ReviewAssignment.created_at)
    )
    kept = [r for r in rows if await active_membership(db, principal.user.id, r.project_id)]
    return ok([_item(r) for r in kept])


async def _own(db, principal, project_id, run_id, assignment_id) -> ReviewAssignment:
    await lock_project_scope(db, project_id)
    await require_project_access(db, principal, project_id, lock=True)
    row = await db.get(ReviewAssignment, assignment_id, with_for_update=True)
    if (
        row is None
        or row.run_id != run_id
        or row.project_id != project_id
        or row.reviewer_user_id != principal.user.id
    ):
        raise APIError(404, "NOT_FOUND", "Review assignment was not found")
    return row


@router.post(RUN + "/{assignment_id}/decline", response_model=ApiResponse[AssignmentItem])
async def decline_assignment(
    project_id: UUID,
    run_id: UUID,
    assignment_id: UUID,
    body: ReasonIn,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[AssignmentItem]:
    row = await _own(db, principal, project_id, run_id, assignment_id)
    if row.state != "assigned":
        raise APIError(409, "INVALID_STATE", f"This assignment is {row.state}")
    await _close(db, row, "declined", body.reason, principal.user.id)
    return ok(_item(row), "Assignment declined")


@router.post(RUN + "/{assignment_id}/conflict", response_model=ApiResponse[AssignmentItem])
async def declare_conflict(
    project_id: UUID,
    run_id: UUID,
    assignment_id: UUID,
    body: ReasonIn,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[AssignmentItem]:
    row = await _own(db, principal, project_id, run_id, assignment_id)
    db.add(
        ConflictDeclaration(
            project_id=project_id, run_id=row.run_id, user_id=principal.user.id, reason=body.reason
        )
    )
    if row.state == "assigned":
        await _close(db, row, "withdrawn", body.reason, principal.user.id)
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="review.conflict_declared",
        resource_type="review_assignment",
        resource_id=row.id,
        project_id=project_id,
        details={"run_id": str(row.run_id)},
    )
    return ok(_item(row), "Conflict declared")
