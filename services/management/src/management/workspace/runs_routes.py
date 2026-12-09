"""The routes of a Workspace's Runs and of a project's history: start a Run, finish it, list
them, read one with its records, and every Run of the project (``/history``: ``/runs`` is the
research runs'). Reading needs the
project; starting and finishing need a member who contributes."""

from __future__ import annotations

from typing import Any, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import ensure_writable_project, require_project_access
from management.core.errors import APIError
from management.core.responses import ApiResponse, ok
from management.core.sessions import Principal, require_active_csrf, require_active_principal
from management.db.session import get_db
from management.workspace import runs
from management.workspace.models import Workspace
from management.workspace.record import study_writes

router = APIRouter(tags=["workspace runs"])


class RunStart(BaseModel):
    title: str = Field(min_length=1, max_length=120)
    purpose: str | None = Field(default=None, max_length=2000)


class RunFinish(BaseModel):
    status: Literal["completed", "failed", "stopped", "abandoned"]
    reason: str | None = Field(default=None, max_length=2000)


async def _workspace(db: AsyncSession, project_id: UUID, workspace_id: UUID) -> Workspace:
    row = await db.get(Workspace, workspace_id)
    if row is None or row.project_id != project_id:
        raise APIError(404, "NOT_FOUND", "Workspace was not found")
    return row


async def _contributes(db: AsyncSession, principal: Principal, project_id: UUID) -> None:
    project, _ = await require_project_access(db, principal, project_id, contribute=True)
    ensure_writable_project(project)


@router.get(
    "/{project_id}/workspaces/{workspace_id}/runs",
    response_model=ApiResponse[list[dict[str, Any]]],
    summary="The Runs of a Workspace, the latest first",
)
async def list_runs(
    project_id: UUID,
    workspace_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[dict[str, Any]]]:
    await require_project_access(db, principal, project_id)
    workspace = await _workspace(db, project_id, workspace_id)
    found = await runs.runs_of(db, workspace.id)
    return ok([r.item() for r in reversed(found)])


@router.post(
    "/{project_id}/workspaces/{workspace_id}/runs",
    status_code=201,
    response_model=ApiResponse[dict[str, Any]],
    summary="Start the next Run of a Workspace",
)
async def start_run(
    project_id: UUID,
    workspace_id: UUID,
    body: RunStart,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Refused (409 ``RUN_OPEN``) while another Run of the Workspace is open."""
    await _contributes(db, principal, project_id)
    await _workspace(db, project_id, workspace_id)
    async with study_writes(request.app.state, workspace_id) as writes:
        workspace = await _workspace(writes, project_id, workspace_id)
        made = await runs.start_run(
            writes, request.app.state, workspace, actor_user_id=principal.user.id,
            title=body.title, purpose=body.purpose,
        )  # fmt: skip
        item = made.item()
    return ok(item, "Run started")


@router.post(
    "/{project_id}/workspaces/{workspace_id}/runs/{run_id}/finish",
    response_model=ApiResponse[dict[str, Any]],
    summary="Finish the open Run",
)
async def finish_run(
    project_id: UUID,
    workspace_id: UUID,
    run_id: str,
    body: RunFinish,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Its outputs and metrics are frozen with it. Refused for a finished Run (409
    ``RUN_FINISHED``), while a turn runs or waits (409 ``RUN_BUSY``), and without a reason for a
    Run that does not end completed (422 ``REASON_REQUIRED``)."""
    await _contributes(db, principal, project_id)
    await _workspace(db, project_id, workspace_id)
    async with study_writes(request.app.state, workspace_id) as writes:
        workspace = await _workspace(writes, project_id, workspace_id)
        done = await runs.finish_run(
            writes, workspace, run_id, status=body.status, reason=body.reason,
            actor_user_id=principal.user.id,
        )  # fmt: skip
        item = done.item()
    return ok(item, "Run finished")


@router.get(
    "/{project_id}/workspaces/{workspace_id}/runs/{run_id}",
    response_model=ApiResponse[dict[str, Any]],
    summary="One Run with its records, page by page",
)
async def read_run(
    project_id: UUID,
    workspace_id: UUID,
    run_id: str,
    after: int = Query(0, ge=0),
    limit: int = Query(runs.PAGE, ge=1, le=runs.PAGE),
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """The Run (inputs, lineage, environment, outputs, metrics) and its records after ``after``;
    ``next_after`` names where the next page starts, or is None at the end."""
    await require_project_access(db, principal, project_id)
    workspace = await _workspace(db, project_id, workspace_id)
    return ok(await runs.detail(db, workspace, run_id, after=after, limit=limit))


@router.get(
    "/{project_id}/history",
    response_model=ApiResponse[list[dict[str, Any]]],
    summary="Every Run of every Workspace of the project, the latest first",
)
async def project_history(
    project_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[dict[str, Any]]]:
    await require_project_access(db, principal, project_id)
    return ok(await runs.project_history(db, project_id))
