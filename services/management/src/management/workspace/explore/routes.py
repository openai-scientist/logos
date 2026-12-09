"""The routes of an Explore Workspace: ask a question, list the cells, read one, report a data
issue from a cell, list the open issues, move an input to the newer version and run the cells
again. Reading needs the project; the others need a member who contributes. A route on a Workspace
of another kind answers 409 WRONG_WORKSPACE_KIND."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, Request, Response
from pydantic import BaseModel, Field, model_validator
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import ensure_writable_project, require_project_access
from management.core.errors import APIError
from management.core.responses import ApiResponse, ok
from management.core.sessions import Principal, require_active_csrf, require_active_principal
from management.db.session import get_db
from management.workspace.explore import claims, issues, replay, service
from management.workspace.models import Workspace
from management.workspace.record import study_writes

router = APIRouter(
    prefix="/{project_id}/workspaces/{workspace_id}/explore", tags=["workspace explore"]
)


class ColumnValues(BaseModel):
    column: str = Field(min_length=1, max_length=200)
    values: list[Any] = Field(min_length=1, max_length=50)

    @model_validator(mode="after")
    def _plain(self):
        if any(isinstance(v, dict | list) for v in self.values):
            raise ValueError("values are plain numbers, strings, booleans or null")
        return self


class CellAsk(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    input_id: UUID | None = None
    parent_cell_id: str | None = Field(default=None, max_length=64)
    missing_values: list[ColumnValues] = Field(default_factory=list, max_length=20)
    keep_values: list[ColumnValues] = Field(default_factory=list, max_length=20)


class Opening(BaseModel):
    reason: str = Field(min_length=1, max_length=4000)


class Nomination(BaseModel):
    cell_ids: list[str] = Field(min_length=1, max_length=20)
    statement: str = Field(min_length=1, max_length=4000)
    target_workspace_id: UUID
    message: str = Field(min_length=1, max_length=2000)


class IssueReport(BaseModel):
    effect_index: int = Field(ge=0)
    message: str = Field(min_length=1, max_length=2000)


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
        missing_values=[v.model_dump() for v in body.missing_values],
        keep_values=[v.model_dump() for v in body.keep_values],
    )  # fmt: skip
    (shown,) = await service.presented(db, workspace, [row])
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
    return ok(await service.presented(db, workspace, await service.cells(db, workspace)))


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
    (shown,) = await service.presented(db, workspace, [row])
    return ok(shown)


@router.post(
    "/cells/{object_id}/issues", status_code=201, response_model=ApiResponse[dict[str, Any]]
)
async def report_issue(
    project_id: UUID,
    workspace_id: UUID,
    object_id: str,
    body: IssueReport,
    request: Request,
    response: Response,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Send the data Workspace a data issue from one effect of the cell, with its evidence; the
    same column and values while the first is open are counted on it (``sent: false``, 200)."""
    await _explore_workspace(db, principal, project_id, workspace_id, write=True)
    async with study_writes(request.app.state, workspace_id) as writes:
        workspace = await writes.get(Workspace, workspace_id)
        cell = await service.one_cell(writes, workspace, object_id)
        made = await issues.report(
            writes, workspace, principal.user.id, cell, body.effect_index, body.message
        )
    if not made.get("sent"):
        response.status_code = 200  # counted on the open issue: nothing new was made
    return ok(made)


@router.get("/issues", response_model=ApiResponse[list[dict[str, Any]]])
async def open_issues(
    project_id: UUID,
    workspace_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[dict[str, Any]]]:
    """The data issues this Workspace sent that are still open."""
    workspace = await _explore_workspace(db, principal, project_id, workspace_id, write=False)
    return ok(await issues.open_issues(db, workspace))


@router.post("/inputs/{input_id}/advance", response_model=ApiResponse[dict[str, Any]])
async def advance_input(
    project_id: UUID,
    workspace_id: UUID,
    input_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Pin the newest version the data Workspace handed on in place of this input and run each
    cell that read it again on the new table, without the model. Each cell gets a new version
    with its ``diff``."""
    workspace = await _explore_workspace(db, principal, project_id, workspace_id, write=True)
    moved = await replay.advance(db, request.app.state, workspace, principal.user.id, input_id)
    rows = moved.pop("rows")
    return ok({**moved, "cells": await service.presented(db, workspace, rows)})


@router.post(
    "/inputs/{input_id}/open-confirmation",
    status_code=201,
    response_model=ApiResponse[dict[str, Any]],
)
async def open_confirmation(
    project_id: UUID,
    workspace_id: UUID,
    input_id: UUID,
    body: Opening,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Read every row of a sealed input from now on, with a reason of at least 20 characters: it
    is recorded for good and every later cell and nomination on it says so."""
    await _explore_workspace(db, principal, project_id, workspace_id, write=True)
    async with study_writes(request.app.state, workspace_id) as writes:
        workspace = await writes.get(Workspace, workspace_id)
        opened = await claims.open_confirmation(
            writes, workspace, principal.user.id, input_id, body.reason
        )
    return ok(opened)


@router.post("/nominations", status_code=201, response_model=ApiResponse[dict[str, Any]])
async def nominate(
    project_id: UUID,
    workspace_id: UUID,
    body: Nomination,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Hand a finding and its cells to a question Workspace through a link a manager approves;
    it carries the looks taken, the FDR correction and the state of the confirmation part."""
    await _explore_workspace(db, principal, project_id, workspace_id, write=True)
    async with study_writes(request.app.state, workspace_id) as writes:
        workspace = await writes.get(Workspace, workspace_id)
        made = await claims.nominate(
            writes, request.app.state, workspace, principal.user.id, body.cell_ids,
            body.statement, body.target_workspace_id, body.message,
        )  # fmt: skip
    return ok(made)
