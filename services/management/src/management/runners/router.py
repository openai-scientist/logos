from datetime import UTC, datetime
from uuid import UUID

from fastapi import APIRouter, Depends, Request, Response
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import (
    ensure_writable_project,
    lock_project_scope,
    require_project_access,
)
from management.audit.service import record_audit
from management.core.responses import ApiResponse, ErrorResponse, ok
from management.core.security import token_digest
from management.core.sessions import (
    Principal,
    ensure_recent_auth,
    require_active_csrf,
    require_active_principal,
)
from management.db.session import get_db
from management.runners.models import Runner
from management.runners.schemas import RunnerCreate, RunnerCreated, RunnerItem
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
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[RunnerCreated]:
    ensure_recent_auth(request, principal)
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
    response_model=ApiResponse[list[RunnerItem]],
    summary="List the project's runners",
    description=(
        "Any project member. `online` is true when the runner called the Platform recently."
    ),
    responses=RUNNER_ERRORS,
)
async def list_runners(
    project_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[RunnerItem]]:
    await require_project_access(db, principal, project_id)
    runners = await db.scalars(
        select(Runner).where(Runner.project_id == project_id).order_by(Runner.created_at, Runner.id)
    )
    after = request.app.state.settings.runner_offline_after_seconds
    return ok([_item(runner, after) for runner in runners])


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
    db: AsyncSession = Depends(get_db, scope="function"),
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
