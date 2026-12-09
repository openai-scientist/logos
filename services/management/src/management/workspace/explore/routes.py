"""The routes of an Explore Workspace: ask a question, list the cells, read one. Reading needs the
project; asking needs a member who contributes. A route on a Workspace of another kind answers
409 WRONG_WORKSPACE_KIND."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import ensure_writable_project, require_project_access
from management.core.errors import APIError
from management.core.responses import ApiResponse, ok
from management.core.sessions import Principal, require_active_csrf, require_active_principal
from management.db.session import get_db
from management.workspace.explore import service
from management.workspace.models import Workspace

router = APIRouter(
    prefix="/{project_id}/workspaces/{workspace_id}/explore", tags=["workspace explore"]
)


class CellAsk(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    input_id: UUID | None = None
    parent_cell_id: str | None = Field(default=None, max_length=64)


async def _explore_workspace(
    db: AsyncSession, principal: Principal, project_id: UUID, workspace_id: UUID, *, write: bool
) -> Workspace:
    project, _ = await require_project_access(db, principal, project_id, contribute=write)
    if write:
        ensure_writable_project(project)
    row = await db.get(Workspace, workspace_id)
    if row is None or row.project_id != project_id:
        raise APIError(404, "NOT_FOUND", "Workspace was not found")
    service.ensure_explore(row)
    return row


@router.post("/cells", response_model=ApiResponse[dict[str, Any]])
async def ask_cell(
    project_id: UUID,
    workspace_id: UUID,
    body: CellAsk,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Ask a question of the pinned version. A failure after the explorer was called is a cell
    with ``status: "error"`` and an ``error_key``, answered with 200."""
    workspace = await _explore_workspace(db, principal, project_id, workspace_id, write=True)
    row = await service.ask(
        db, request.app.state, workspace, principal.user.id, body.question,
        input_id=body.input_id, parent_cell_id=body.parent_cell_id,
    )  # fmt: skip
    (shown,) = await service.presented(db, project_id, [row])
    return ok(shown)


@router.get("/cells", response_model=ApiResponse[list[dict[str, Any]]])
async def list_cells(
    project_id: UUID,
    workspace_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[dict[str, Any]]]:
    """The Workspace's cells, newest first."""
    workspace = await _explore_workspace(db, principal, project_id, workspace_id, write=False)
    return ok(await service.presented(db, project_id, await service.cells(db, workspace)))


@router.get("/cells/{object_id}", response_model=ApiResponse[dict[str, Any]])
async def read_cell(
    project_id: UUID,
    workspace_id: UUID,
    object_id: str,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    workspace = await _explore_workspace(db, principal, project_id, workspace_id, write=False)
    row = await service.one_cell(db, workspace, object_id)
    (shown,) = await service.presented(db, project_id, [row])
    return ok(shown)
