"""The routes of the phases, the same for every kind of Workspace that has them."""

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
from management.workspace import phases
from management.workspace.models import Workspace
from management.workspace.record import Actor, RecordMoved

router = APIRouter(
    prefix="/{project_id}/workspaces/{workspace_id}/phases", tags=["workspace phases"]
)
Item = ApiResponse[dict[str, Any]]


class PhaseMove(BaseModel):
    to: str = Field(min_length=1, max_length=40)
    summary: str = Field(min_length=1, max_length=4000)
    reason: str | None = Field(default=None, max_length=4000)


async def _workspace(
    db: AsyncSession, principal: Principal, project_id: UUID, workspace_id: UUID, *, write: bool
) -> Workspace:
    project, _ = await require_project_access(db, principal, project_id, contribute=write)
    if write:
        ensure_writable_project(project)
    row = await db.get(Workspace, workspace_id)
    if row is None or row.project_id != project_id:
        raise APIError(404, "NOT_FOUND", "Workspace was not found")
    return row


def _actor(principal: Principal) -> Actor:
    return Actor("user", principal.user.id)


async def _served(call):
    try:
        return await call
    except phases.NoPhases as error:
        raise APIError(404, "NO_PHASES", str(error)) from error
    except RecordMoved as error:
        raise APIError(409, "RECORD_MOVED", str(error)) from error
    except ValueError as error:
        raise APIError(422, "PHASE_REFUSED", str(error)) from error


@router.get("", response_model=Item)
async def read_phases(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Item:
    """Every phase with what it is worth, its outputs, its exit conditions and its state; the
    current phase, the summaries of the moves and the limitations they carried."""
    workspace = await _workspace(db, principal, project_id, workspace_id, write=False)
    return ok(await _served(phases.progress(request.app.state, workspace, _actor(principal))))


@router.get("/preview", response_model=Item)
async def preview_move(
    project_id: UUID,
    workspace_id: UUID,
    to: str,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Item:
    """What moving to ``to`` would record, written nowhere: the phase left, the direction and
    the exit conditions not met (carried to the handoff when going forward)."""
    workspace = await _workspace(db, principal, project_id, workspace_id, write=False)
    return ok(await _served(phases.preview(request.app.state, workspace, _actor(principal), to)))


@router.post("", status_code=201, response_model=Item)
async def move_phase(
    project_id: UUID,
    workspace_id: UUID,
    body: PhaseMove,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Item:
    """Move the Workspace to another phase with a summary of the phase left; going back needs a
    reason. Refused (409) when its record moved on since this state was read."""
    workspace = await _workspace(db, principal, project_id, workspace_id, write=True)
    moved = phases.move(
        request.app.state, workspace, _actor(principal), body.to,
        by=str(principal.user.id), summary=body.summary, reason=body.reason,
    )  # fmt: skip
    return ok(await _served(moved))
