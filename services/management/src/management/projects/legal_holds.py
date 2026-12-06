"""Legal holds: while one is in force on a project, nothing of that project is deleted.

An operator places a hold. Lifting it is a `governance_change` request that a Project Manager
other than the one who asked approves; the hold stays in force until then.
"""

from datetime import UTC, datetime
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import get_project, require_platform_admin
from management.audit.service import record_audit
from management.authority.models import ApprovalRequest
from management.authority.service import approved, approved_many, digest_of, request_approval
from management.core.errors import APIError
from management.core.responses import ApiResponse, ok
from management.core.sessions import Principal, require_recent_auth
from management.db.session import get_db
from management.projects.models import LegalHold


async def lock_holds(db: AsyncSession) -> None:
    """Serialise placing a hold with a ledger purge, so a purge that read the holds in force
    cannot delete rows of a project held after that read."""
    if db.bind.dialect.name == "postgresql":
        await db.execute(text("SELECT pg_advisory_xact_lock(1808, 1)"))


async def hold_state(db: AsyncSession, hold: LegalHold) -> str:
    """`active`, `release_requested` (still in force) or `released`."""
    if hold.release_request_id is None:
        return "active"
    if await approved(db, hold.release_request_id):
        return "released"
    request = await db.get(ApprovalRequest, hold.release_request_id)
    if request is not None and request.state in ("requested", "in_review"):
        return "release_requested"
    return "active"


async def ensure_no_legal_hold(db: AsyncSession, project_id: UUID) -> None:
    """409 LEGAL_HOLD while any hold on the project is not released."""
    for hold in await db.scalars(select(LegalHold).where(LegalHold.project_id == project_id)):
        if await hold_state(db, hold) != "released":
            raise APIError(
                409,
                "LEGAL_HOLD",
                "A legal hold is in force on this project: nothing in it can be deleted.",
            )


async def held_project_ids(db: AsyncSession) -> set[UUID]:
    """Projects with a hold in force; nothing of theirs may be deleted or purged."""
    holds = (await db.execute(select(LegalHold.project_id, LegalHold.release_request_id))).all()
    released = await approved_many(db, [request_id for _, request_id in holds])
    return {project_id for project_id, request_id in holds if request_id not in released}


router = APIRouter(prefix="/admin/legal-holds", tags=["legal holds"])


class HoldIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_id: UUID
    reason: str = Field(min_length=1, max_length=2000)


class HoldItem(BaseModel):
    id: str
    project_id: str
    reason: str
    state: str = Field(description="active, release_requested or released.")
    placed_by_user_id: str
    placed_at: datetime
    release_request_id: str | None


async def _item(db: AsyncSession, hold: LegalHold) -> HoldItem:
    return HoldItem(
        id=str(hold.id),
        project_id=str(hold.project_id),
        reason=hold.reason,
        state=await hold_state(db, hold),
        placed_by_user_id=str(hold.placed_by_user_id),
        placed_at=hold.placed_at,
        release_request_id=str(hold.release_request_id) if hold.release_request_id else None,
    )


@router.get("", response_model=ApiResponse[list[HoldItem]])
async def list_holds(
    principal: Principal = Depends(require_platform_admin),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[HoldItem]]:
    holds = await db.scalars(select(LegalHold).order_by(LegalHold.placed_at.desc()))
    return ok([await _item(db, h) for h in holds])


@router.post(
    "",
    response_model=ApiResponse[HoldItem],
    status_code=201,
    dependencies=[Depends(require_recent_auth)],
)
async def place_hold(
    body: HoldIn,
    request: Request,
    principal: Principal = Depends(require_platform_admin),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[HoldItem]:
    await lock_holds(db)
    await get_project(db, body.project_id, lock=True)
    hold = LegalHold(
        project_id=body.project_id,
        reason=body.reason,
        placed_by_user_id=principal.user.id,
        placed_at=datetime.now(UTC),
    )
    db.add(hold)
    await db.flush()
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="legal_hold.placed",
        resource_type="legal_hold",
        resource_id=hold.id,
        project_id=body.project_id,
        request_id=getattr(request.state, "request_id", None),
        details={},
    )
    return ok(await _item(db, hold), "Legal hold placed")


@router.post(
    "/{hold_id}/release",
    response_model=ApiResponse[HoldItem],
    dependencies=[Depends(require_recent_auth)],
    summary="Ask to lift a hold: a Project Manager approves the governance_change request",
)
async def request_release(
    hold_id: UUID,
    request: Request,
    principal: Principal = Depends(require_platform_admin),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[HoldItem]:
    hold = await db.get(LegalHold, hold_id, with_for_update=True)
    if hold is None:
        raise APIError(404, "NOT_FOUND", "Legal hold was not found")
    if await hold_state(db, hold) != "active":
        raise APIError(409, "INVALID_STATE", "This hold is already released or being released")
    approval = await request_approval(
        db,
        project_id=hold.project_id,
        kind="governance_change",
        subject_type="legal_hold_release",
        subject_id=str(hold.id),
        subject_digest=digest_of({"legal_hold_id": str(hold.id), "release": True}),
        requested_by_user_id=principal.user.id,
        idempotency_key=f"legal_hold_release:{hold.id}:{uuid4()}",
        summary={"legal_hold_id": str(hold.id)},
    )
    hold.release_request_id = approval.id
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="legal_hold.release_requested",
        resource_type="legal_hold",
        resource_id=hold.id,
        project_id=hold.project_id,
        request_id=getattr(request.state, "request_id", None),
        details={"approval_request_id": str(approval.id)},
    )
    await db.flush()
    return ok(await _item(db, hold))
