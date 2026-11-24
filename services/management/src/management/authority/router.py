from datetime import datetime
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.run_scope import assigned_runs
from management.access.service import require_project_access
from management.authority.models import (
    KINDS,
    OPEN_STATES,
    ApprovalRequest,
    ApprovalVote,
    AuthorityReceipt,
)
from management.authority.service import (
    close_request,
    eligible,
    lock_request,
    verify_receipt,
    vote,
)
from management.core.errors import APIError
from management.core.responses import ApiResponse, ErrorResponse, ok
from management.core.roles import ProjectRole
from management.core.sessions import (
    Principal,
    require_active_csrf,
    require_active_principal,
    require_recent_auth,
)
from management.db.session import get_db
from management.projects.models import Project, ProjectMembership
from management.research.models import ResearchRun

router = APIRouter(prefix="/projects/{project_id}", tags=["authority"])

AuthorityKind = Literal[KINDS]  # type: ignore[valid-type]
ERRORS = {
    403: {"model": ErrorResponse, "description": "SELF_APPROVAL or FORBIDDEN"},
    404: {"model": ErrorResponse, "description": "Not found, or not visible to you"},
    409: {"model": ErrorResponse, "description": "CONFLICT, RECEIPT_STALE or INVALID_STATE"},
}


class VoteItem(BaseModel):
    id: str
    voter_user_id: str
    outcome: str
    reason: str | None
    subject_digest: str
    created_at: datetime


class ApprovalItem(BaseModel):
    id: str
    kind: str
    subject_type: str
    subject_id: str
    subject_version: int | None
    subject_digest: str
    summary: dict
    requested_by_user_id: str
    approver_roles: list[str]
    required_votes: int
    policy_version: str
    state: str = Field(
        description="requested, in_review, changes_requested, approved, rejected, superseded "
        "or withdrawn"
    )
    close_reason: str | None
    version: int
    created_at: datetime
    closed_at: datetime | None
    receipt_id: str | None
    votes: list[VoteItem]


class ReceiptItem(BaseModel):
    id: str
    kind: str
    subject_type: str
    subject_id: str
    subject_version: int | None
    subject_digest: str
    outcome: str
    decided_by_user_id: str
    on_behalf_of_user_id: str | None
    approval_request_id: str | None
    decision_ref: str | None
    vote_ids: list[str]
    policy_version: str
    previous_receipt_id: str | None
    receipt_sha256: str
    created_at: datetime


class VoteIn(BaseModel):
    outcome: Literal["approve", "reject", "request_changes"]
    subject_digest: str = Field(min_length=64, max_length=64, description="The digest you saw.")
    version: int = Field(ge=1, description="The request version you saw.")
    reason: str | None = Field(default=None, max_length=2000)


class WithdrawIn(BaseModel):
    reason: str | None = Field(default=None, max_length=2000)


class VerifyIn(BaseModel):
    receipt_id: UUID
    kind: AuthorityKind
    subject_type: str = Field(max_length=40)
    subject_id: str = Field(max_length=64)
    subject_digest: str = Field(min_length=64, max_length=64)


class VerifyOut(BaseModel):
    match: bool
    mismatches: list[str] = Field(description="Fields that differ; empty when it matches.")


def _receipt_item(r: AuthorityReceipt) -> ReceiptItem:
    return ReceiptItem(
        id=str(r.id),
        kind=r.kind,
        subject_type=r.subject_type,
        subject_id=r.subject_id,
        subject_version=r.subject_version,
        subject_digest=r.subject_digest,
        outcome=r.outcome,
        decided_by_user_id=str(r.decided_by_user_id),
        on_behalf_of_user_id=str(r.on_behalf_of_user_id) if r.on_behalf_of_user_id else None,
        approval_request_id=str(r.approval_request_id) if r.approval_request_id else None,
        decision_ref=r.decision_ref,
        vote_ids=r.vote_ids,
        policy_version=r.policy_version,
        previous_receipt_id=str(r.previous_receipt_id) if r.previous_receipt_id else None,
        receipt_sha256=r.receipt_sha256,
        created_at=r.created_at,
    )


async def _approval_item(db: AsyncSession, request: ApprovalRequest) -> ApprovalItem:
    return (await _approval_items(db, [request]))[0]


async def _approval_items(db: AsyncSession, requests: list[ApprovalRequest]) -> list[ApprovalItem]:
    """The items of many requests with two queries in all: their votes and their receipts."""
    ids = [r.id for r in requests]
    votes_of: dict = {i: [] for i in ids}
    for v in await db.scalars(
        select(ApprovalVote)
        .where(ApprovalVote.request_id.in_(ids))
        .order_by(ApprovalVote.created_at, ApprovalVote.id)
    ):
        votes_of[v.request_id].append(v)
    receipt_of = dict(
        (
            await db.execute(
                select(AuthorityReceipt.approval_request_id, AuthorityReceipt.id).where(
                    AuthorityReceipt.approval_request_id.in_(ids)
                )
            )
        ).all()
    )
    return [_item(r, votes_of[r.id], receipt_of.get(r.id)) for r in requests]


def _item(request: ApprovalRequest, votes, receipt_id) -> ApprovalItem:
    return ApprovalItem(
        id=str(request.id),
        kind=request.kind,
        subject_type=request.subject_type,
        subject_id=request.subject_id,
        subject_version=request.subject_version,
        subject_digest=request.subject_digest,
        summary=request.summary,
        requested_by_user_id=str(request.requested_by_user_id),
        approver_roles=request.approver_roles,
        required_votes=request.required_votes,
        policy_version=request.policy_version,
        state=request.state,
        close_reason=request.close_reason,
        version=request.version,
        created_at=request.created_at,
        closed_at=request.closed_at,
        receipt_id=str(receipt_id) if receipt_id else None,
        votes=[
            VoteItem(
                id=str(v.id),
                voter_user_id=str(v.voter_user_id),
                outcome=v.outcome,
                reason=v.reason,
                subject_digest=v.subject_digest,
                created_at=v.created_at,
            )
            for v in votes
        ],
    )


@router.get(
    "/approvals",
    response_model=ApiResponse[list[ApprovalItem]],
    summary="List approval requests",
    description="Requests for authority in this project, newest first. Any member reads them.",
    responses=ERRORS,
)
async def list_approvals(
    project_id: UUID,
    state: Literal["open", "closed"] | None = None,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[ApprovalItem]]:
    _, membership = await require_project_access(db, principal, project_id)
    query = select(ApprovalRequest).where(ApprovalRequest.project_id == project_id)
    if membership.role_code == ProjectRole.REVIEWER:
        # A Reviewer sees the requests of the runs they were asked to review, nothing else.
        runs = [str(run_id) for run_id in await db.scalars(assigned_runs(principal.user.id))]
        query = query.where(
            ApprovalRequest.subject_type == "research_run", ApprovalRequest.subject_id.in_(runs)
        )
    if state == "open":
        query = query.where(ApprovalRequest.state.in_(OPEN_STATES))
    elif state == "closed":
        query = query.where(ApprovalRequest.state.not_in(OPEN_STATES))
    rows = list(await db.scalars(query.order_by(ApprovalRequest.created_at.desc()).limit(200)))
    return ok(await _approval_items(db, rows))


@router.post(
    "/approvals/{approval_id}/votes",
    response_model=ApiResponse[ApprovalItem],
    summary="Vote on an approval request",
    description=(
        "Approve, reject or ask for changes, on the digest and request version you saw. The "
        "requester cannot vote (403 SELF_APPROVAL); a vote on another digest is refused (409 "
        "RECEIPT_STALE). Enough approvals issue one authority receipt. A vote on a closed "
        "request returns the request as it ended."
    ),
    responses=ERRORS,
)
async def vote_on_approval(
    project_id: UUID,
    approval_id: UUID,
    body: VoteIn,
    request: Request,
    principal: Principal = Depends(require_recent_auth),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[ApprovalItem]:
    await require_project_access(db, principal, project_id)
    approval = await lock_request(db, project_id, approval_id)
    await vote(
        db,
        approval,
        voter_user_id=principal.user.id,
        subject_digest=body.subject_digest,
        outcome=body.outcome,
        reason=body.reason,
        request_version=body.version,
        request_id_header=getattr(request.state, "request_id", None),
    )
    await db.commit()
    return ok(await _approval_item(db, approval))


@router.post(
    "/approvals/{approval_id}/withdraw",
    response_model=ApiResponse[ApprovalItem],
    summary="Withdraw your approval request",
    responses=ERRORS,
)
async def withdraw_approval(
    project_id: UUID,
    approval_id: UUID,
    body: WithdrawIn,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[ApprovalItem]:
    await require_project_access(db, principal, project_id)
    approval = await lock_request(db, project_id, approval_id)
    if approval.requested_by_user_id != principal.user.id:
        raise APIError(403, "FORBIDDEN", "Only the person who asked can withdraw the request.")
    await close_request(
        db, approval, state="withdrawn", reason=body.reason, actor_user_id=principal.user.id
    )
    await db.commit()
    return ok(await _approval_item(db, approval))


@router.get(
    "/authority-receipts",
    response_model=ApiResponse[list[ReceiptItem]],
    summary="List authority receipts",
    description="Receipts in this project, newest first, optionally for one object.",
    responses=ERRORS,
)
async def list_receipts(
    project_id: UUID,
    subject_type: str | None = Query(default=None, max_length=40),
    subject_id: str | None = Query(default=None, max_length=64),
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[ReceiptItem]]:
    await require_project_access(db, principal, project_id)
    query = select(AuthorityReceipt).where(AuthorityReceipt.project_id == project_id)
    if subject_type is not None:
        query = query.where(AuthorityReceipt.subject_type == subject_type)
    if subject_id is not None:
        query = query.where(AuthorityReceipt.subject_id == subject_id)
    rows = await db.scalars(query.order_by(AuthorityReceipt.created_at.desc()).limit(200))
    return ok([_receipt_item(row) for row in rows])


@router.post(
    "/authority-receipts/verify",
    response_model=ApiResponse[VerifyOut],
    summary="Check a receipt against what is about to be applied",
    description="Matches when the receipt has this kind, object and digest.",
    responses=ERRORS,
)
async def verify_authority_receipt(
    project_id: UUID,
    body: VerifyIn,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[VerifyOut]:
    await require_project_access(db, principal, project_id)
    mismatches = await verify_receipt(
        db,
        project_id=project_id,
        receipt_id=body.receipt_id,
        kind=body.kind,
        subject_type=body.subject_type,
        subject_id=body.subject_id,
        subject_digest=body.subject_digest,
    )
    return ok(VerifyOut(match=not mismatches, mismatches=mismatches))


inbox_router = APIRouter(tags=["authority"])
#: Members who answer a run's gates.
ANSWERING_ROLES = frozenset({str(ProjectRole.MANAGER), str(ProjectRole.RESEARCHER)})


class InboxItem(BaseModel):
    kind: Literal["vote", "revise", "answer_gate"] = Field(
        description="vote: a request waits for your vote. revise: your request came back with "
        "changes asked. answer_gate: a run of the project waits for a researcher's answer."
    )
    project_id: str
    project_name: str
    run_id: str | None = None
    approval: ApprovalItem | None = None
    since: datetime


@inbox_router.get(
    "/inbox",
    response_model=ApiResponse[list[InboxItem]],
    summary="What waits for you to decide, across your projects",
    description=(
        "Worked out from the requests and runs as they are now, so an item leaves once it is "
        "decided, withdrawn, or you lose the role it needs. Reading a notice changes nothing "
        "here. Oldest first."
    ),
)
async def my_inbox(
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[InboxItem]]:
    me = principal.user.id
    memberships = (
        await db.execute(
            select(ProjectMembership.project_id, ProjectMembership.role_code, Project.name)
            .join(Project, Project.id == ProjectMembership.project_id)
            .where(ProjectMembership.user_id == me, ProjectMembership.status == "active")
        )
    ).all()
    role_of = {pid: str(role) for pid, role, _ in memberships}
    name_of = {pid: name for pid, _, name in memberships}
    items: list[InboxItem] = []
    if role_of:
        voted = select(ApprovalVote.request_id).where(ApprovalVote.voter_user_id == me)
        requests = await db.scalars(
            select(ApprovalRequest).where(
                ApprovalRequest.project_id.in_(list(role_of)),
                ApprovalRequest.state.in_(OPEN_STATES),
                ApprovalRequest.id.not_in(voted),
            )
        )
        mine: list[tuple[str, ApprovalRequest]] = []
        for request in requests:
            if request.requested_by_user_id == me:
                if request.state == "changes_requested":
                    mine.append(("revise", request))
            elif request.state != "changes_requested" and await eligible(db, request, me):
                mine.append(("vote", request))
        approvals = await _approval_items(db, [request for _, request in mine])
        items.extend(
            InboxItem(
                kind=kind,
                project_id=str(request.project_id),
                project_name=name_of[request.project_id],
                approval=approval,
                since=request.created_at,
            )
            for (kind, request), approval in zip(mine, approvals, strict=True)
        )
        answering = [pid for pid, role in role_of.items() if role in ANSWERING_ROLES]
        runs = await db.execute(
            select(ResearchRun.id, ResearchRun.project_id, ResearchRun.updated_at).where(
                ResearchRun.project_id.in_(answering), ResearchRun.status == "awaiting_review"
            )
        )
        for run_id, project_id, updated_at in runs:
            items.append(
                InboxItem(
                    kind="answer_gate",
                    project_id=str(project_id),
                    project_name=name_of[project_id],
                    run_id=str(run_id),
                    since=updated_at,
                )
            )
    items.sort(key=lambda item: item.since)
    return ok(items)
