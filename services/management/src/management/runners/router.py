from datetime import UTC, datetime
from uuid import UUID

from fastapi import APIRouter, Depends, Request, Response
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import (
    ensure_writable_project,
    lock_project_scope,
    require_project_access,
)
from management.audit.service import record_audit
from management.core.errors import APIError
from management.core.responses import ApiResponse, ErrorResponse, ok
from management.core.security import token_digest
from management.core.sessions import Principal, require_active_csrf, require_active_principal
from management.datasets.models import DatasetVersion, _latest_versions
from management.db.session import get_db
from management.identity.models import User
from management.research.jobs.models import RunnerJob
from management.runners import releases
from management.runners.models import Runner, RunnerRelease
from management.runners.schemas import (
    RunnerCreate,
    RunnerCreated,
    RunnerItem,
    RunnerNodeItem,
    RunnerReleaseItem,
)
from management.runners.service import get_runner, is_online, new_runner_token

router = APIRouter(prefix="/projects/{project_id}/runners", tags=["runners"])

RUNNER_ERRORS = {
    403: {
        "model": ErrorResponse,
        "description": "Project Manager or Researcher role is required (ROLE_REQUIRED)",
    },
    404: {"model": ErrorResponse, "description": "The project or runner was not found"},
}


def _item(runner: Runner, offline_after_seconds: int) -> RunnerItem:
    return RunnerItem(
        id=str(runner.id),
        name=runner.name,
        created_at=runner.created_at,
        last_seen_at=runner.last_seen_at,
        online=is_online(runner, offline_after_seconds),
        revoked=runner.revoked_at is not None,
        capabilities=runner.capabilities,
    )


@router.post(
    "",
    response_model=ApiResponse[RunnerCreated],
    status_code=201,
    summary="Register a runner for the project",
    description=(
        "The `token` is shown once and never again. The runner sends it as "
        "`Authorization: Bearer <token>`. Project Manager or Researcher only."
    ),
    responses=RUNNER_ERRORS,
)
async def create_runner(
    project_id: UUID,
    body: RunnerCreate,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db),
) -> ApiResponse[RunnerCreated]:
    project, _ = await require_project_access(db, principal, project_id, contribute=True)
    ensure_writable_project(project)
    token = new_runner_token()
    runner = Runner(
        project_id=project_id,
        name=body.name,
        token_digest=token_digest(token),
        created_by_user_id=principal.user.id,
    )
    db.add(runner)
    await db.flush()
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="runner.created",
        resource_type="runner",
        resource_id=runner.id,
        project_id=project_id,
        request_id=getattr(request.state, "request_id", None),
        details={"name": runner.name},
    )
    return ok(
        RunnerCreated(
            id=str(runner.id), name=runner.name, token=token, created_at=runner.created_at
        ),
        "Runner registered",
    )


@router.get(
    "",
    response_model=ApiResponse[list[RunnerNodeItem]],
    summary="List the project's runners",
    description=(
        "Any project member. `online` is true when the runner called the Platform recently. "
        "`paired_node` marks a Local Node that signs its releases; "
        "`pending_reviews` counts results it holds for a person to review."
    ),
    responses=RUNNER_ERRORS,
)
async def list_runners(
    project_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db),
) -> ApiResponse[list[RunnerNodeItem]]:
    await require_project_access(db, principal, project_id)
    runners = list(
        await db.scalars(
            select(Runner)
            .where(Runner.project_id == project_id)
            .order_by(Runner.created_at, Runner.id)
        )
    )
    after = request.app.state.settings.runner_offline_after_seconds
    ids = [runner.id for runner in runners]
    counts = await releases.release_counts(db, ids)
    pending: dict = {}
    if ids:
        rows = await db.execute(
            select(DatasetVersion.runner_id, func.count())
            .join(RunnerJob, RunnerJob.dataset_version_id == DatasetVersion.id)
            .where(
                DatasetVersion.runner_id.in_(ids),
                RunnerJob.state == "running",
                RunnerJob.review_state == "pending",
            )
            .group_by(DatasetVersion.runner_id)
        )
        pending = dict(rows.all())
    owners = {
        user.id: user.email
        for user in await db.scalars(
            select(User).where(User.id.in_({r.created_by_user_id for r in runners}))
        )
    }
    return ok(
        [
            RunnerNodeItem(
                **_item(runner, after).model_dump(),
                paired_node=runner.public_key is not None,
                node_version=runner.node_version,
                release_count=counts.get(runner.id, 0),
                pending_reviews=pending.get(runner.id, 0),
                connection="signed_in"
                if runner.device_id is not None
                else ("pairing_code" if runner.public_key is not None else "token"),
                approval=runner.approval,
                owner_email=owners.get(runner.created_by_user_id),
            )
            for runner in runners
        ]
    )


@router.post(
    "/{runner_id}/approve",
    response_model=ApiResponse[RunnerItem],
    summary="Approve a Local Node a Researcher connected",
    description=(
        "Project Manager only. Until approved, the device takes no job and registers no dataset "
        "in this project."
    ),
    responses=RUNNER_ERRORS,
)
async def approve_runner(
    project_id: UUID,
    runner_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db),
) -> ApiResponse[RunnerItem]:
    project, _ = await require_project_access(db, principal, project_id, manage=True)
    ensure_writable_project(project)
    runner = await get_runner(db, project_id, runner_id)
    if runner.revoked_at is not None:
        raise APIError(409, "RUNNER_REVOKED", "A revoked Local Node cannot be approved")
    if runner.approval != "approved":
        runner.approval = "approved"
        record_audit(
            db,
            actor_user_id=principal.user.id,
            action="runner.approved",
            resource_type="runner",
            resource_id=runner.id,
            project_id=project_id,
            request_id=getattr(request.state, "request_id", None),
            details={"name": runner.name},
        )
    return ok(_item(runner, request.app.state.settings.runner_offline_after_seconds))


@router.get(
    "/{runner_id}/releases",
    response_model=ApiResponse[list[RunnerReleaseItem]],
    summary="List what a Local Node released",
    description=(
        "Any project member. Each release is an aggregate the Node signed; the list is "
        "append-only and matches the Node's own ledger, newest first."
    ),
    responses=RUNNER_ERRORS,
)
async def list_releases(
    project_id: UUID,
    runner_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db),
) -> ApiResponse[list[RunnerReleaseItem]]:
    await require_project_access(db, principal, project_id)
    runner = await get_runner(db, project_id, runner_id)
    rows = list(
        await db.execute(
            select(RunnerRelease, DatasetVersion)
            .join(DatasetVersion, DatasetVersion.id == RunnerRelease.dataset_version_id)
            .where(RunnerRelease.runner_id == runner.id)
            .order_by(RunnerRelease.sequence.desc())
            .limit(500)
        )
    )
    latest = await _latest_versions(db, list({version.dataset_id for _, version in rows}))
    return ok(
        [
            RunnerReleaseItem(
                release_id=row.release_id,
                sequence=row.sequence,
                entry_hash=row.entry_hash,
                previous_hash=row.previous_hash,
                job_id=str(row.job_id),
                dataset_version_id=str(row.dataset_version_id),
                snapshot_sha256=row.snapshot_sha256,
                result=row.result,
                received_at=row.received_at,
                chain_gap=row.chain_gap,
                stale=latest[version.dataset_id].id != version.id,
                superseded_by_version=(
                    latest[version.dataset_id].version_number
                    if latest[version.dataset_id].id != version.id
                    else None
                ),
            )
            for row, version in rows
        ]
    )


@router.delete(
    "/{runner_id}",
    status_code=204,
    summary="Revoke a runner",
    description=(
        "The token stops working at once. Datasets registered through the runner stay, but "
        "their runs wait until the runner is replaced. Project Manager or Researcher only."
    ),
    responses=RUNNER_ERRORS,
)
async def revoke_runner(
    project_id: UUID,
    runner_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db),
) -> Response:
    await lock_project_scope(db, project_id)
    project, _ = await require_project_access(db, principal, project_id, contribute=True, lock=True)
    ensure_writable_project(project)
    runner = await get_runner(db, project_id, runner_id)
    if runner.revoked_at is None:
        runner.revoked_at = datetime.now(UTC)
        record_audit(
            db,
            actor_user_id=principal.user.id,
            action="runner.revoked",
            resource_type="runner",
            resource_id=runner.id,
            project_id=project_id,
            request_id=getattr(request.state, "request_id", None),
            details={"name": runner.name},
        )
    return Response(status_code=204)
