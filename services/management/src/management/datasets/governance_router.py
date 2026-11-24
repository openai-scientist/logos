"""Dataset classification and data-use grants of a project."""

from datetime import UTC, datetime
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import lock_project_scope, require_project_access
from management.audit.service import record_audit
from management.authority.service import digest_of, request_approval
from management.core.errors import APIError
from management.core.responses import ApiResponse, ok
from management.core.sessions import (
    Principal,
    require_active_principal,
    require_recent_auth,
)
from management.datasets.governance import classification, grant_state, rank
from management.datasets.models import Dataset, DatasetClassification, DataUseGrant
from management.db.outbox import emit
from management.db.session import get_db

router = APIRouter(prefix="/projects/{project_id}", tags=["data governance"])


class ClassificationIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    level: str = Field(pattern="^(public|internal|confidential|restricted)$")
    reason: str | None = Field(default=None, max_length=2000)


class ClassificationOut(BaseModel):
    dataset_id: str
    level: str = Field(
        description="The level in force: public, internal, confidential, restricted."
    )
    pending_level: str | None = Field(
        description="A lowering waiting for its data_release approval."
    )
    pending_approval_request_id: str | None


class GrantIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: UUID
    purpose: str = Field(min_length=1, max_length=2000)
    expires_at: datetime


class GrantOut(BaseModel):
    id: str
    dataset_id: str
    purpose: str
    expires_at: datetime
    state: str = Field(description="requested, active, expired, revoked, rejected or withdrawn.")
    digest: str
    approval_request_id: str
    requested_by_user_id: str
    created_at: datetime
    revoked_at: datetime | None


async def _dataset(db: AsyncSession, project_id: UUID, dataset_id: UUID) -> Dataset:
    dataset = await db.get(Dataset, dataset_id)
    if dataset is None or dataset.project_id != project_id:
        raise APIError(404, "NOT_FOUND", "Dataset not found")
    return dataset


async def _classification_out(db: AsyncSession, dataset_id: UUID) -> ClassificationOut:
    level, pending = await classification(db, dataset_id)
    return ClassificationOut(
        dataset_id=str(dataset_id),
        level=level,
        pending_level=pending.level if pending else None,
        pending_approval_request_id=str(pending.approval_request_id) if pending else None,
    )


async def _grant_out(db: AsyncSession, grant: DataUseGrant) -> GrantOut:
    return GrantOut(
        id=str(grant.id),
        dataset_id=str(grant.dataset_id),
        purpose=grant.purpose,
        expires_at=grant.expires_at,
        state=await grant_state(db, grant),
        digest=grant.digest,
        approval_request_id=str(grant.approval_request_id),
        requested_by_user_id=str(grant.requested_by_user_id),
        created_at=grant.created_at,
        revoked_at=grant.revoked_at,
    )


@router.get("/datasets/{dataset_id}/classification", response_model=ApiResponse[ClassificationOut])
async def get_classification(
    project_id: UUID,
    dataset_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[ClassificationOut]:
    await require_project_access(db, principal, project_id)
    await _dataset(db, project_id, dataset_id)
    return ok(await _classification_out(db, dataset_id))


@router.post(
    "/datasets/{dataset_id}/classification",
    response_model=ApiResponse[ClassificationOut],
    summary="Raise a dataset's classification at once, or ask to lower it",
    description="A raise is in force at once. A lowering opens a data_release approval and is "
    "in force only once another member approves it.",
)
async def set_classification(
    project_id: UUID,
    dataset_id: UUID,
    body: ClassificationIn,
    principal: Principal = Depends(require_recent_auth),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[ClassificationOut]:
    await lock_project_scope(db, project_id)
    await require_project_access(db, principal, project_id, contribute=True, lock=True)
    await _dataset(db, project_id, dataset_id)
    current, _ = await classification(db, dataset_id)
    if body.level == current:
        raise APIError(409, "INVALID_STATE", f"The dataset is already {current}")
    approval_id = None
    if rank(body.level) < rank(current):
        row_id = uuid4()
        approval = await request_approval(
            db,
            project_id=project_id,
            kind="data_release",
            subject_type="dataset_classification",
            subject_id=str(row_id),
            subject_digest=digest_of({"dataset_id": str(dataset_id), "level": body.level}),
            requested_by_user_id=principal.user.id,
            idempotency_key=f"classification:{row_id}",
            summary={"dataset_id": str(dataset_id), "from": current, "to": body.level},
        )
        approval_id = approval.id
    else:
        row_id = uuid4()
    db.add(
        DatasetClassification(
            id=row_id,
            dataset_id=dataset_id,
            project_id=project_id,
            level=body.level,
            reason=body.reason,
            approval_request_id=approval_id,
            created_by_user_id=principal.user.id,
        )
    )
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="dataset.classification_raised"
        if approval_id is None
        else "dataset.classification_lowering_asked",
        resource_type="dataset",
        resource_id=dataset_id,
        project_id=project_id,
        details={"from": current, "to": body.level},
    )
    if approval_id is None:
        emit(
            db,
            "ClassificationRaised",
            "dataset",
            dataset_id,
            project_id=project_id,
            level=body.level,
            previous=current,
        )
    await db.flush()
    return ok(await _classification_out(db, dataset_id))


@router.post(
    "/data-use-grants",
    response_model=ApiResponse[GrantOut],
    status_code=201,
    summary="Ask to use a dataset for a purpose until a date",
    description="The grant is in force only once another member approves its data_use request.",
)
async def request_grant(
    project_id: UUID,
    body: GrantIn,
    principal: Principal = Depends(require_recent_auth),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[GrantOut]:
    await lock_project_scope(db, project_id)
    await require_project_access(db, principal, project_id, contribute=True, lock=True)
    await _dataset(db, project_id, body.dataset_id)
    expires = body.expires_at if body.expires_at.tzinfo else body.expires_at.replace(tzinfo=UTC)
    if expires <= datetime.now(UTC):
        raise APIError(422, "VALIDATION_FAILED", "Choose an expiry in the future")
    grant_id = uuid4()
    digest = digest_of(
        {
            "project_id": str(project_id),
            "dataset_id": str(body.dataset_id),
            "purpose": body.purpose,
            "expires_at": expires.isoformat(),
        }
    )
    approval = await request_approval(
        db,
        project_id=project_id,
        kind="data_use",
        subject_type="data_use_grant",
        subject_id=str(grant_id),
        subject_digest=digest,
        requested_by_user_id=principal.user.id,
        idempotency_key=f"data_use:{grant_id}",
        summary={"dataset_id": str(body.dataset_id), "purpose": body.purpose[:200]},
    )
    grant = DataUseGrant(
        id=grant_id,
        project_id=project_id,
        dataset_id=body.dataset_id,
        purpose=body.purpose,
        expires_at=expires,
        digest=digest,
        approval_request_id=approval.id,
        requested_by_user_id=principal.user.id,
    )
    db.add(grant)
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="data_use.requested",
        resource_type="data_use_grant",
        resource_id=grant_id,
        project_id=project_id,
        details={"dataset_id": str(body.dataset_id), "digest": digest},
    )
    emit(
        db,
        "DataUseChanged",
        "data_use_grant",
        grant_id,
        project_id=project_id,
        dataset_id=body.dataset_id,
        state="requested",
    )
    await db.flush()
    return ok(await _grant_out(db, grant), "Grant requested")


@router.get("/data-use-grants", response_model=ApiResponse[list[GrantOut]])
async def list_grants(
    project_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[GrantOut]]:
    await require_project_access(db, principal, project_id)
    grants = await db.scalars(
        select(DataUseGrant)
        .where(DataUseGrant.project_id == project_id)
        .order_by(DataUseGrant.created_at.desc())
    )
    return ok([await _grant_out(db, g) for g in grants])


@router.post(
    "/data-use-grants/{grant_id}/revoke",
    response_model=ApiResponse[GrantOut],
    summary="Revoke a grant: no new run may use the dataset under it",
)
async def revoke_grant(
    project_id: UUID,
    grant_id: UUID,
    principal: Principal = Depends(require_recent_auth),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[GrantOut]:
    await lock_project_scope(db, project_id)
    await require_project_access(db, principal, project_id, manage=True, lock=True)
    grant = await db.get(DataUseGrant, grant_id, with_for_update=True)
    if grant is None or grant.project_id != project_id:
        raise APIError(404, "NOT_FOUND", "Grant not found")
    if grant.revoked_at is None:
        grant.revoked_at, grant.revoked_by_user_id = datetime.now(UTC), principal.user.id
        record_audit(
            db,
            actor_user_id=principal.user.id,
            action="data_use.revoked",
            resource_type="data_use_grant",
            resource_id=grant.id,
            project_id=project_id,
            details={"dataset_id": str(grant.dataset_id)},
        )
        emit(
            db,
            "DataUseChanged",
            "data_use_grant",
            grant.id,
            project_id=project_id,
            dataset_id=grant.dataset_id,
            state="revoked",
        )
        await db.flush()
    return ok(await _grant_out(db, grant), "Grant revoked")
