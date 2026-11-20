"""Approval requests, votes and authority receipts: the one place a receipt is issued.

A module that needs authority asks `request_approval` and later checks `verify_receipt` before
it applies the change; a decision on a question records `record_decision`. Votes are checked
on the server: the voter is a person with an approving role in the project now, is not the
requester (separation of duties), and saw the digest the request is about.
"""

import hashlib
import json
from datetime import UTC, datetime
from uuid import UUID, uuid4

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.pdp import active_membership
from management.audit.service import record_audit
from management.authority.models import (
    OPEN_STATES,
    ApprovalPolicy,
    ApprovalRequest,
    ApprovalVote,
    AuthorityReceipt,
)
from management.core.errors import APIError
from management.core.roles import ProjectRole
from management.db.outbox import emit
from management.notifications.service import notify_project_members
from management.research.models import ConflictDeclaration, ReviewAssignment

#: The policy of a project whose settings never published one: the safest rule, one approver
#: who is not the requester, with the roles below.
POLICY_VERSION = "approval-1"
APPROVER_ROLES = {
    "scientific_commitment": [ProjectRole.MANAGER],
    "independent_review": [ProjectRole.REVIEWER],
    "resource": [ProjectRole.MANAGER],
    "data_use": [ProjectRole.MANAGER],
    "data_release": [ProjectRole.MANAGER],
    "governance_change": [ProjectRole.MANAGER],
}


def digest_of(value) -> str:
    """The sha256 of a value's canonical JSON: the digest an approval or answer is bound to."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode()).hexdigest()


RECEIPT_FIELDS = (
    "project_id",
    "kind",
    "subject_type",
    "subject_id",
    "subject_version",
    "subject_digest",
    "outcome",
    "decided_by_user_id",
    "on_behalf_of_user_id",
    "approval_request_id",
    "decision_ref",
    "vote_ids",
    "policy_version",
    "previous_receipt_id",
)


def _receipt_sha(receipt: AuthorityReceipt) -> str:
    return digest_of({key: getattr(receipt, key) for key in RECEIPT_FIELDS})


def _receipt(db: AsyncSession, **fields) -> AuthorityReceipt:
    fields.setdefault("policy_version", POLICY_VERSION)
    fields.setdefault("id", uuid4())
    receipt = AuthorityReceipt(**fields)
    receipt.receipt_sha256 = _receipt_sha(receipt)
    db.add(receipt)
    emit(
        db,
        "AuthorityReceiptIssued",
        "authority_receipt",
        receipt.id,
        project_id=receipt.project_id,
        kind=receipt.kind,
        subject_type=receipt.subject_type,
        subject_id=receipt.subject_id,
        outcome=receipt.outcome,
    )
    return receipt


async def request_approval(
    db: AsyncSession,
    *,
    project_id: UUID,
    kind: str,
    subject_type: str,
    subject_id: str,
    subject_digest: str,
    requested_by_user_id: UUID,
    idempotency_key: str,
    summary: dict | None = None,
    subject_version: int | None = None,
    required_votes: int = 1,
    notify_user_id: UUID | None = None,
) -> ApprovalRequest:
    """Open a request, or return the one already opened with this key. The request carries the
    version of the project's approval policy in force now."""
    existing = await db.scalar(
        select(ApprovalRequest).where(ApprovalRequest.idempotency_key == idempotency_key)
    )
    if existing is not None:
        # A key names one request: reused for another subject or digest it would hand back a
        # request that does not cover what is asked.
        if (existing.kind, existing.subject_type, existing.subject_id, existing.subject_digest) != (
            kind,
            subject_type,
            subject_id,
            subject_digest,
        ):
            raise APIError(409, "CONFLICT", "This request key was used for another subject")
        return existing
    policy = await policy_in_force(db, project_id)
    policy_version = policy.policy_version if policy else POLICY_VERSION
    request = ApprovalRequest(
        project_id=project_id,
        kind=kind,
        subject_type=subject_type,
        subject_id=subject_id,
        subject_version=subject_version,
        subject_digest=subject_digest,
        summary=summary or {},
        requested_by_user_id=requested_by_user_id,
        idempotency_key=idempotency_key,
        approver_roles=[str(role) for role in APPROVER_ROLES[kind]],
        required_votes=required_votes,
        policy_version=policy_version,
    )
    db.add(request)
    await db.flush()
    record_audit(
        db,
        actor_user_id=requested_by_user_id,
        action="approval.requested",
        resource_type="approval_request",
        resource_id=request.id,
        project_id=project_id,
        policy_version=policy_version,
        details={"kind": kind, "subject_type": subject_type, "subject_id": subject_id},
    )
    await notify_project_members(
        db,
        project_id,
        "approval_requested",
        actor_user_id=requested_by_user_id,
        roles=APPROVER_ROLES[kind],
        exclude_user_id=requested_by_user_id,
        only_user_id=notify_user_id,
    )
    return request


async def eligible(db: AsyncSession, request: ApprovalRequest, user_id: UUID) -> bool:
    """Whether the user may vote on the request now. An independent review is the assigned
    reviewer's alone, and never theirs once they declared a conflict on the run."""
    if user_id == request.requested_by_user_id:
        return False
    membership = await active_membership(db, user_id, request.project_id)
    if membership is None or membership.role_code not in request.approver_roles:
        return False
    if request.kind != "independent_review":
        return True
    run_id = await db.scalar(
        select(ReviewAssignment.run_id).where(
            ReviewAssignment.approval_request_id == request.id,
            ReviewAssignment.reviewer_user_id == user_id,
            ReviewAssignment.state == "assigned",
        )
    )
    if run_id is None:
        return False
    conflict = await db.scalar(
        select(ConflictDeclaration.id).where(
            ConflictDeclaration.run_id == run_id, ConflictDeclaration.user_id == user_id
        )
    )
    return conflict is None


async def lock_request(db: AsyncSession, project_id: UUID, request_id: UUID) -> ApprovalRequest:
    request = await db.scalar(
        select(ApprovalRequest)
        .where(ApprovalRequest.id == request_id, ApprovalRequest.project_id == project_id)
        .with_for_update()
        .execution_options(populate_existing=True)
    )
    if request is None:
        raise APIError(404, "NOT_FOUND", "Approval request was not found")
    return request


async def vote(
    db: AsyncSession,
    request: ApprovalRequest,
    *,
    voter_user_id: UUID,
    subject_digest: str,
    outcome: str,
    reason: str | None,
    request_version: int | None = None,
    request_id_header: str | None = None,
) -> ApprovalRequest:
    """Record a vote on a locked request and settle it when the votes are enough.

    A vote on a closed request returns the request as it ended (no error, no new vote)."""
    if request.state not in OPEN_STATES:
        return request
    if voter_user_id == request.requested_by_user_id:
        raise APIError(
            403,
            "SELF_APPROVAL",
            "You asked for this approval, so someone else has to approve it.",
            reason="M05.SOD_VIOLATION",
        )
    if not await eligible(db, request, voter_user_id):
        raise APIError(403, "FORBIDDEN", "Your project role cannot approve this request.")
    if request.state == "changes_requested":
        # The digest is fixed, so an approval now could not cover the asked change: the request
        # waits for its author to withdraw it and ask again on the revised object.
        raise APIError(
            409, "INVALID_STATE", "Changes were asked for: the author revises it and asks again."
        )
    if request_version is not None and request_version != request.version:
        raise APIError(409, "CONFLICT", "The request changed. Load it again, then vote.")
    if subject_digest != request.subject_digest:
        raise APIError(
            409,
            "RECEIPT_STALE",
            "What you reviewed is not the version this request is about. Review it again.",
        )
    if await db.scalar(
        select(ApprovalVote.id).where(
            ApprovalVote.request_id == request.id, ApprovalVote.voter_user_id == voter_user_id
        )
    ):
        raise APIError(409, "INVALID_STATE", "You have already voted on this request.")
    db.add(
        ApprovalVote(
            request_id=request.id,
            voter_user_id=voter_user_id,
            subject_digest=subject_digest,
            outcome=outcome,
            reason=reason,
        )
    )
    await db.flush()
    record_audit(
        db,
        actor_user_id=voter_user_id,
        action="approval.voted",
        resource_type="approval_request",
        resource_id=request.id,
        project_id=request.project_id,
        request_id=request_id_header,
        policy_version=request.policy_version,
        details={"outcome": outcome},
    )
    await _settle(db, request, request_id_header)
    return request


async def _settle(db: AsyncSession, request: ApprovalRequest, request_id_header) -> None:
    """Count the votes of people who may still approve (a vote of someone who lost the role is
    kept, not counted) and close the request when they decide it."""
    votes = list(
        await db.scalars(
            select(ApprovalVote)
            .where(ApprovalVote.request_id == request.id)
            .order_by(ApprovalVote.created_at, ApprovalVote.id)
        )
    )
    counted = [v for v in votes if await eligible(db, request, v.voter_user_id)]
    now = datetime.now(UTC)
    request.version += 1
    if any(v.outcome == "reject" for v in counted):
        request.state, request.closed_at = "rejected", now
    elif any(v.outcome == "request_changes" for v in counted):
        request.state = "changes_requested"
    elif sum(v.outcome == "approve" for v in counted) >= request.required_votes:
        request.state, request.closed_at = "approved", now
        approvers = [v for v in counted if v.outcome == "approve"]
        receipt = _receipt(
            db,
            project_id=request.project_id,
            kind=request.kind,
            subject_type=request.subject_type,
            subject_id=request.subject_id,
            subject_version=request.subject_version,
            subject_digest=request.subject_digest,
            outcome="approved",
            decided_by_user_id=approvers[-1].voter_user_id,
            approval_request_id=request.id,
            vote_ids=[str(v.id) for v in approvers],
            policy_version=request.policy_version,
        )
        await db.flush()
        record_audit(
            db,
            actor_user_id=receipt.decided_by_user_id,
            action="authority.receipt_issued",
            resource_type="authority_receipt",
            resource_id=receipt.id,
            project_id=request.project_id,
            request_id=request_id_header,
            policy_version=request.policy_version,
            details={"kind": request.kind, "approval_request_id": str(request.id)},
        )
    else:
        request.state = "in_review"
    if request.closed_at is not None and request.kind == "independent_review":
        await db.execute(
            update(ReviewAssignment)
            .where(
                ReviewAssignment.approval_request_id == request.id,
                ReviewAssignment.state == "assigned",
            )
            .values(state="closed", closed_at=now)
        )


async def close_request(
    db: AsyncSession, request: ApprovalRequest, *, state: str, reason: str | None, actor_user_id
) -> ApprovalRequest:
    """Withdraw a request, or mark it superseded when its object changed version."""
    if request.state not in OPEN_STATES:
        return request
    request.state, request.close_reason = state, reason
    request.closed_at, request.version = datetime.now(UTC), request.version + 1
    record_audit(
        db,
        actor_user_id=actor_user_id,
        action=f"approval.{state}",
        resource_type="approval_request",
        resource_id=request.id,
        project_id=request.project_id,
        policy_version=request.policy_version,
    )
    return request


async def record_decision(
    db: AsyncSession,
    *,
    project_id: UUID,
    decision_ref: str,
    subject_type: str,
    subject_id: str,
    subject_digest: str,
    decided_by_user_id: UUID,
    outcome: str = "answered",
) -> AuthorityReceipt:
    """The receipt of a person's answer to a question; the same question answered again keeps
    its first receipt."""
    existing = await db.scalar(
        select(AuthorityReceipt).where(AuthorityReceipt.decision_ref == decision_ref)
    )
    if existing is not None:
        return existing
    receipt = _receipt(
        db,
        project_id=project_id,
        kind="scientific_commitment",
        subject_type=subject_type,
        subject_id=subject_id,
        subject_digest=subject_digest,
        outcome=outcome,
        decided_by_user_id=decided_by_user_id,
        decision_ref=decision_ref,
        vote_ids=[],
    )
    await db.flush()
    return receipt


async def approved(db: AsyncSession, request_id: UUID) -> bool:
    """Whether an approval request was approved, as its receipt proves: a receipt of the request,
    bound to its kind, subject and digest, whose own hash still holds. The request's state alone
    proves nothing."""
    request = await db.get(ApprovalRequest, request_id)
    if request is None or request.state != "approved":
        return False
    receipt = await db.scalar(
        select(AuthorityReceipt)
        .where(
            AuthorityReceipt.approval_request_id == request.id,
            AuthorityReceipt.outcome == "approved",
        )
        .limit(1)
    )
    if receipt is None or receipt.receipt_sha256 != _receipt_sha(receipt):
        return False
    return not await verify_receipt(
        db,
        project_id=request.project_id,
        receipt_id=receipt.id,
        kind=request.kind,
        subject_type=request.subject_type,
        subject_id=request.subject_id,
        subject_digest=request.subject_digest,
    )


async def approved_many(db: AsyncSession, request_ids) -> set[UUID]:
    """`approved` for many requests in one query: the ids whose approval a receipt proves."""
    ids = {request_id for request_id in request_ids if request_id is not None}
    if not ids:
        return set()
    rows = await db.execute(
        select(ApprovalRequest, AuthorityReceipt)
        .join(AuthorityReceipt, AuthorityReceipt.approval_request_id == ApprovalRequest.id)
        .where(
            ApprovalRequest.id.in_(ids),
            ApprovalRequest.state == "approved",
            AuthorityReceipt.outcome == "approved",
        )
    )
    return {
        request.id
        for request, receipt in rows.all()
        if receipt.receipt_sha256 == _receipt_sha(receipt)
        and receipt.project_id == request.project_id
        and (receipt.kind, receipt.subject_type, receipt.subject_id, receipt.subject_digest)
        == (request.kind, request.subject_type, request.subject_id, request.subject_digest)
    }


async def verify_receipt(
    db: AsyncSession,
    *,
    project_id: UUID,
    receipt_id: UUID,
    kind: str,
    subject_type: str,
    subject_id: str,
    subject_digest: str,
) -> list[str]:
    """What does not match between a receipt and what a module is about to apply; empty when
    the receipt proves it."""
    receipt = await db.get(AuthorityReceipt, receipt_id)
    if receipt is None or receipt.project_id != project_id:
        return ["receipt_not_found"]
    wanted = {
        "kind": kind,
        "subject_type": subject_type,
        "subject_id": subject_id,
        "subject_digest": subject_digest,
    }
    return [key for key, value in wanted.items() if getattr(receipt, key) != value]


async def policy_in_force(db: AsyncSession, project_id: UUID) -> ApprovalPolicy | None:
    """The newest approval policy the project's settings pushed; None until one was pushed."""
    return await db.scalar(
        select(ApprovalPolicy)
        .where(ApprovalPolicy.project_id == project_id)
        .order_by(ApprovalPolicy.version.desc())
        .limit(1)
    )


async def apply_policy(
    db: AsyncSession,
    *,
    project_id: UUID,
    config_version_id: UUID,
    version: int,
    rules: dict,
    actor_user_id: UUID | None,
) -> ApprovalPolicy:
    """Take the approval policy a configuration version published. One copy per version: a
    second push of it returns the copy already held. A stricter policy applies to the requests
    still open in the project, which then carry its version; a looser one is not retroactive."""
    held = await db.scalar(
        select(ApprovalPolicy).where(ApprovalPolicy.config_version_id == config_version_id)
    )
    if held is not None:
        return held
    previous = await policy_in_force(db, project_id)
    stricter = bool(rules.get("review_before_lock")) and not (
        previous is not None and previous.rules.get("review_before_lock")
    )
    policy = ApprovalPolicy(
        config_version_id=config_version_id,
        project_id=project_id,
        version=version,
        policy_version=f"project-v{version}",
        rules=rules,
    )
    db.add(policy)
    await db.flush()
    applied = []
    if stricter:
        for request in await db.scalars(
            select(ApprovalRequest)
            .where(
                ApprovalRequest.project_id == project_id,
                ApprovalRequest.state.in_(OPEN_STATES),
            )
            .with_for_update()
        ):
            request.policy_version, request.version = policy.policy_version, request.version + 1
            applied.append(str(request.id))
    record_audit(
        db,
        actor_user_id=actor_user_id,
        action="approval.policy_applied",
        resource_type="approval_policy",
        resource_id=policy.id,
        project_id=project_id,
        policy_version=policy.policy_version,
        details={"rules": rules, "stricter": stricter, "open_requests": applied},
    )
    return policy


async def lock_needs_review(
    db: AsyncSession, project_id: UUID, run_id: UUID, since: datetime | None
) -> str | None:
    """The policy version that asks for an independent review before the plan of this run is
    locked, while no approved review of the run opened since the plan was finished (`since`)
    proves it; None when the lock may go ahead. A review of an earlier state does not count."""
    policy = await policy_in_force(db, project_id)
    if policy is None or not policy.rules.get("review_before_lock"):
        return None
    reviews = await db.scalars(
        select(ApprovalRequest.id).where(
            ApprovalRequest.project_id == project_id,
            ApprovalRequest.kind == "independent_review",
            ApprovalRequest.subject_type == "research_run",
            ApprovalRequest.subject_id == str(run_id),
            ApprovalRequest.state == "approved",
            *([ApprovalRequest.created_at >= since] if since else []),
        )
    )
    for request_id in reviews.all():
        if await approved(db, request_id):
            return None
    return policy.policy_version
