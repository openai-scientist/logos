"""Release manifests of a run's research package, and the shares given out of them.

Nothing leaves a project except members of an approved manifest, to a signed-in person holding a
share grant; every download checks the grant, the approval and the package again.
"""

from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, Request
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.run_scope import assigned_runs, is_assigned
from management.access.service import lock_project_scope, require_project_access
from management.audit.service import record_audit
from management.authority.models import ApprovalRequest
from management.authority.service import approved, digest_of, request_approval
from management.core.errors import APIError
from management.core.responses import ApiResponse, ok
from management.core.roles import ProjectRole
from management.core.sessions import (
    Principal,
    require_active_principal,
    require_recent_auth,
)
from management.datasets.governance import versions_allowed
from management.db.outbox import emit
from management.db.session import get_db
from management.identity.models import User, UserStatus
from management.infra.file_store import FileStore, attachment_headers, get_file_store
from management.notifications.service import notify_user
from management.research.package_build import ensure_labelled, package_now
from management.research.platform_settings import load_platform_settings
from management.research.release.models import ReleaseManifest, ShareGrant
from management.research.service import get_run

router = APIRouter(tags=["releases"])
OPEN = ("requested", "in_review", "changes_requested")


class ManifestIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: UUID
    package_hash: str = Field(
        min_length=64, max_length=64, description="The `package_hash` of the package you read."
    )
    paths: list[str] = Field(min_length=1, max_length=200, description="Members that may leave.")
    purpose: str = Field(min_length=1, max_length=2000)


class ManifestItem(BaseModel):
    id: str
    run_id: str
    package_hash: str
    assets: list[dict[str, Any]]
    excluded: list[dict[str, Any]]
    purpose: str
    digest: str
    state: str = Field(
        description="`in_review` until the data_release approval closes, then `approved`, "
        "`rejected`, `withdrawn` or `superseded`."
    )
    approval_request_id: str
    created_by_user_id: str
    created_at: datetime


class GrantIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    recipient_user_id: UUID
    expires_at: datetime


class GrantItem(BaseModel):
    id: str
    manifest_id: str
    recipient_user_id: str
    state: str = Field(description="`active`, `revoked` or `expired`.")
    expires_at: datetime
    created_at: datetime
    revoked_at: datetime | None
    downloads: int
    last_download_at: datetime | None


def _state(request: ApprovalRequest) -> str:
    return "in_review" if request.state in OPEN else request.state


def _manifest_item(manifest: ReleaseManifest, request: ApprovalRequest) -> ManifestItem:
    return ManifestItem(
        id=str(manifest.id),
        run_id=str(manifest.run_id),
        package_hash=manifest.package_hash,
        assets=manifest.assets,
        excluded=manifest.excluded,
        purpose=manifest.purpose,
        digest=manifest.digest,
        state=_state(request),
        approval_request_id=str(manifest.approval_request_id),
        created_by_user_id=str(manifest.created_by_user_id),
        created_at=manifest.created_at,
    )


def _aware(moment: datetime) -> datetime:
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


def _grant_state(grant: ShareGrant, now: datetime) -> str:
    if grant.revoked_at is not None:
        return "revoked"
    return "expired" if _aware(grant.expires_at) <= now else "active"


def _grant_item(grant: ShareGrant) -> GrantItem:
    return GrantItem(
        id=str(grant.id),
        manifest_id=str(grant.manifest_id),
        recipient_user_id=str(grant.recipient_user_id),
        state=_grant_state(grant, datetime.now(UTC)),
        expires_at=grant.expires_at,
        created_at=grant.created_at,
        revoked_at=grant.revoked_at,
        downloads=grant.downloads,
        last_download_at=grant.last_download_at,
    )


async def _manifest(db: AsyncSession, project_id: UUID, manifest_id: UUID):
    manifest = await db.get(ReleaseManifest, manifest_id)
    if manifest is None or manifest.project_id != project_id:
        raise APIError(404, "NOT_FOUND", "Release manifest not found")
    return manifest, await db.get(ApprovalRequest, manifest.approval_request_id)


@router.post(
    "/projects/{project_id}/releases",
    response_model=ApiResponse[ManifestItem],
    status_code=201,
    summary="Propose which members of a run's package may leave the project",
)
async def create_manifest(
    project_id: UUID,
    body: ManifestIn,
    principal: Principal = Depends(require_recent_auth),
    db: AsyncSession = Depends(get_db, scope="function"),
    store: FileStore = Depends(get_file_store),
) -> ApiResponse[ManifestItem]:
    await require_project_access(db, principal, project_id, contribute=True)
    run = await get_run(db, project_id, body.run_id)
    objects, package, _, said = await package_now(db, store, run)
    if package["package_hash"] != body.package_hash:
        raise APIError(
            409,
            "RECEIPT_STALE",
            "The package changed since you read it. Read it again, then choose.",
            reason="M07.PACKAGE_CHANGED",
        )
    members = {m["path"]: m["sha256"] for m in package["files"]}
    unknown = sorted(set(body.paths) - set(members))
    if unknown:
        raise APIError(
            422, "VALIDATION_FAILED", f"Not members of the package: {', '.join(unknown)}"
        )
    ensure_labelled(objects, package, said)
    chosen = sorted(set(body.paths))
    assets = [{"path": p, "sha256": members[p]} for p in chosen]
    excluded = [{"path": p, "reason": "not chosen"} for p in sorted(set(members) - set(chosen))]
    manifest_id = uuid4()
    bound = {
        "run_id": str(run.id),
        "package_hash": body.package_hash,
        "assets": assets,
        "excluded": excluded,
        "purpose": body.purpose,
    }
    digest = digest_of(bound)
    await lock_project_scope(db, project_id)
    approval = await request_approval(
        db,
        project_id=project_id,
        kind="data_release",
        subject_type="release_manifest",
        subject_id=str(manifest_id),
        subject_digest=digest,
        requested_by_user_id=principal.user.id,
        idempotency_key=f"release:{manifest_id}",
        summary={"run_id": str(run.id), "assets": len(assets), "purpose": body.purpose[:200]},
    )
    manifest = ReleaseManifest(
        id=manifest_id,
        project_id=project_id,
        run_id=run.id,
        package_hash=body.package_hash,
        assets=assets,
        excluded=excluded,
        purpose=body.purpose,
        digest=digest,
        created_by_user_id=principal.user.id,
        approval_request_id=approval.id,
    )
    db.add(manifest)
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="release.manifest_created",
        resource_type="release_manifest",
        resource_id=manifest_id,
        project_id=project_id,
        details={"run_id": str(run.id), "assets": len(assets), "digest": digest},
    )
    await db.flush()
    return ok(_manifest_item(manifest, approval), "Release proposed")


@router.get(
    "/projects/{project_id}/releases",
    response_model=ApiResponse[list[ManifestItem]],
    summary="List the project's release manifests",
)
async def list_manifests(
    project_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[ManifestItem]]:
    _, membership = await require_project_access(db, principal, project_id)
    query = (
        select(ReleaseManifest, ApprovalRequest)
        .join(ApprovalRequest, ApprovalRequest.id == ReleaseManifest.approval_request_id)
        .where(ReleaseManifest.project_id == project_id)
        .order_by(ReleaseManifest.created_at.desc())
    )
    if membership is not None and membership.role_code == ProjectRole.REVIEWER:
        query = query.where(ReleaseManifest.run_id.in_(assigned_runs(principal.user.id)))
    rows = (await db.execute(query)).all()
    return ok([_manifest_item(m, r) for m, r in rows])


@router.post(
    "/projects/{project_id}/releases/{manifest_id}/grants",
    response_model=ApiResponse[GrantItem],
    status_code=201,
    summary="Share an approved manifest with one signed-in person until a date",
)
async def create_grant(
    project_id: UUID,
    manifest_id: UUID,
    body: GrantIn,
    principal: Principal = Depends(require_recent_auth),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[GrantItem]:
    project, _ = await require_project_access(db, principal, project_id, contribute=True)
    manifest, approval = await _manifest(db, project_id, manifest_id)
    if not await approved(db, approval.id):
        raise APIError(
            409,
            "RELEASE_BLOCKED",
            "This release is not approved, so it cannot be shared.",
            reason="M07.NOT_APPROVED",
        )
    now = datetime.now(UTC)
    longest = (await load_platform_settings(db)).release_share_max_days
    if not now < _aware(body.expires_at) <= now + timedelta(days=longest):
        raise APIError(422, "VALIDATION_FAILED", f"Choose an expiry in the next {longest} days")
    recipient = await db.get(User, body.recipient_user_id)
    # Nothing is shared outside the project's tenant; another tenant's account is not named.
    if (
        recipient is None
        or recipient.status != UserStatus.ACTIVE
        or recipient.tenant_id != project.tenant_id
    ):
        raise APIError(422, "VALIDATION_FAILED", "The recipient must have an active account")
    grant = ShareGrant(
        manifest_id=manifest.id,
        project_id=project_id,
        recipient_user_id=recipient.id,
        expires_at=body.expires_at,
        created_by_user_id=principal.user.id,
    )
    db.add(grant)
    await db.flush()
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="release.shared",
        resource_type="share_grant",
        resource_id=grant.id,
        project_id=project_id,
        details={"manifest_id": str(manifest.id), "recipient_user_id": str(recipient.id)},
    )
    emit(db, "ShareChanged", "share_grant", grant.id, project_id=project_id, state="active")
    notify_user(
        db, recipient.id, "release_shared", project_id=project_id, actor_user_id=principal.user.id
    )
    return ok(_grant_item(grant), "Shared")


@router.get(
    "/projects/{project_id}/releases/{manifest_id}/grants",
    response_model=ApiResponse[list[GrantItem]],
    summary="List the shares of a manifest",
)
async def list_grants(
    project_id: UUID,
    manifest_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[GrantItem]]:
    _, membership = await require_project_access(db, principal, project_id)
    manifest, _ = await _manifest(db, project_id, manifest_id)
    if (
        membership is not None
        and membership.role_code == ProjectRole.REVIEWER
        and not await is_assigned(db, manifest.run_id, principal.user.id)
    ):
        raise APIError(404, "NOT_FOUND", "Release manifest not found")
    grants = await db.scalars(
        select(ShareGrant)
        .where(ShareGrant.manifest_id == manifest.id)
        .order_by(ShareGrant.created_at)
    )
    return ok([_grant_item(g) for g in grants])


@router.post(
    "/projects/{project_id}/releases/{manifest_id}/grants/{grant_id}/revoke",
    response_model=ApiResponse[GrantItem],
    summary="Revoke a share; the next download is refused",
)
async def revoke_grant(
    project_id: UUID,
    manifest_id: UUID,
    grant_id: UUID,
    principal: Principal = Depends(require_recent_auth),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[GrantItem]:
    await require_project_access(db, principal, project_id, contribute=True)
    grant = await db.get(ShareGrant, grant_id, with_for_update=True)
    if grant is None or grant.manifest_id != manifest_id or grant.project_id != project_id:
        raise APIError(404, "NOT_FOUND", "Share not found")
    if grant.revoked_at is None:
        grant.revoked_at = datetime.now(UTC)
        grant.revoked_by_user_id = principal.user.id
        record_audit(
            db,
            actor_user_id=principal.user.id,
            action="release.share_revoked",
            resource_type="share_grant",
            resource_id=grant.id,
            project_id=project_id,
            details={"manifest_id": str(manifest_id)},
        )
        emit(db, "ShareChanged", "share_grant", grant.id, project_id=project_id, state="revoked")
        await db.flush()
    return ok(_grant_item(grant), "Share revoked")


@router.get(
    "/shares",
    response_model=ApiResponse[list[GrantItem]],
    summary="Shares given to you, with their state",
)
async def my_shares(
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[GrantItem]]:
    grants = await db.scalars(
        select(ShareGrant)
        .where(ShareGrant.recipient_user_id == principal.user.id)
        .order_by(ShareGrant.created_at.desc())
    )
    return ok([_grant_item(g) for g in grants])


@router.get(
    "/shares/{grant_id}/assets/{path:path}",
    summary="Download one member of a manifest shared with you",
    response_class=Response,
)
async def download(
    grant_id: UUID,
    path: str,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
    store: FileStore = Depends(get_file_store),
) -> Response:
    grant = await db.get(ShareGrant, grant_id)
    if grant is None or grant.recipient_user_id != principal.user.id:
        raise APIError(404, "NOT_FOUND", "Share not found")
    state = _grant_state(grant, datetime.now(UTC))
    if state != "active":
        raise APIError(
            403,
            "FORBIDDEN",
            f"This share is {state}.",
            reason="M07.SHARE_REVOKED" if state == "revoked" else "M07.SHARE_EXPIRED",
        )
    manifest = await db.get(ReleaseManifest, grant.manifest_id)
    if not await approved(db, manifest.approval_request_id):
        raise APIError(
            409, "RELEASE_BLOCKED", "This release is no longer approved.", reason="M07.NOT_APPROVED"
        )
    wanted = next((a for a in manifest.assets if a["path"] == path), None)
    if wanted is None:
        raise APIError(404, "NOT_FOUND", "Not part of this share")
    run = await get_run(db, manifest.project_id, manifest.run_id)
    used = (run.dataset_version_id, run.validation_dataset_version_id)
    if not await versions_allowed(db, manifest.project_id, used):
        raise APIError(
            409,
            "RELEASE_BLOCKED",
            "The data behind this release may no longer be used: its data-use grant ended.",
            reason="M04.NO_ACTIVE_GRANT",
        )
    grant_key = grant.id
    objects, package, blobs, said = await package_now(db, store, run)
    body = blobs.get(path)
    if package["package_hash"] != manifest.package_hash or body is None:
        raise APIError(
            409,
            "RELEASE_BLOCKED",
            "The package changed since this release was approved.",
            reason="M07.PACKAGE_REPLACED",
        )
    ensure_labelled(objects, package, said)
    # The package was read outside a transaction; check the grant again and count the download.
    grant = await db.get(ShareGrant, grant_key, with_for_update=True, populate_existing=True)
    if _grant_state(grant, datetime.now(UTC)) != "active":
        raise APIError(
            403, "FORBIDDEN", "This share is no longer active.", reason="M07.SHARE_REVOKED"
        )
    grant.downloads += 1
    grant.last_download_at = datetime.now(UTC)
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="release.downloaded",
        resource_type="share_grant",
        resource_id=grant.id,
        project_id=manifest.project_id,
        request_id=getattr(request.state, "request_id", None),
        details={"path": path, "sha256": wanted["sha256"]},
    )
    await db.flush()
    return Response(
        body,
        media_type="application/octet-stream",
        headers=attachment_headers(path.rsplit("/", 1)[-1]),
    )
