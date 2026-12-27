"""The Writing Workspace's routes: the paper's state, start, the outline the researcher accepts,
feedback on a section, and the paper as PDF, Markdown or LaTeX."""

from __future__ import annotations

import base64
from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import ensure_writable_project, require_project_access
from management.core.errors import APIError
from management.core.responses import ApiResponse, ok
from management.core.sessions import Principal, require_active_csrf, require_active_principal
from management.db.session import get_db
from management.workspace.models import Workspace
from management.workspace.record import study_reads
from management.workspace.writing import engine, service

router = APIRouter(
    prefix="/{project_id}/workspaces/{workspace_id}/writing", tags=["workspace writing"]
)


class OutlineIn(BaseModel):
    title: str | None = Field(default=None, max_length=300)
    warrants: dict[str, str] = Field(default_factory=dict)
    sections: dict[str, list[str]] = Field(default_factory=dict)


class FeedbackIn(BaseModel):
    section: str = Field(min_length=3, max_length=40)
    text: str = Field(min_length=5, max_length=4000)


async def _workspace(
    db: AsyncSession, principal: Principal, project_id: UUID, workspace_id: UUID, *, write: bool
) -> Workspace:
    project, _ = await require_project_access(db, principal, project_id, contribute=write)
    if write:
        ensure_writable_project(project)
    row = await db.get(Workspace, workspace_id)
    if row is None or row.project_id != project_id:
        raise APIError(404, "NOT_FOUND", "Workspace was not found")
    service.ensure_writing(row)
    await db.commit()
    return row


async def _view(request: Request, workspace: Workspace) -> dict[str, Any]:
    async with study_reads(request.app.state, workspace.id) as db:
        state = await service.state_of(db, workspace)
        package = await service.package_of(db, workspace)
    paper = state["paper"]
    if paper is not None:  # the PDF is fetched on its own route
        paper = {k: v for k, v in paper.items() if k not in ("pdf", "latex")}
        paper["has_pdf"] = bool(state["paper"].get("pdf"))
    return {
        **state,
        "paper": paper,
        "running": str(workspace.id) in engine.writing_jobs(request.app.state),
        "package": None
        if package is None
        else {
            "title": package["title"],
            "version": package["version"],
            "results": len(package["contents"].get("results") or []),
            "figures": len(package["figures"]),
        },
    }


@router.get("", response_model=ApiResponse[dict[str, Any]])
async def read_writing(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    workspace = await _workspace(db, principal, project_id, workspace_id, write=False)
    return ok(await _view(request, workspace))


@router.post("/start", status_code=202, response_model=ApiResponse[dict[str, Any]])
async def start_writing(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Read the pinned package and plan the paper; the outline then waits for the researcher."""
    workspace = await _workspace(db, principal, project_id, workspace_id, write=True)
    await engine.start(request.app.state, workspace, principal.user.id)
    return ok(await _view(request, workspace))


@router.post("/outline", status_code=202, response_model=ApiResponse[dict[str, Any]])
async def accept_outline(
    project_id: UUID,
    workspace_id: UUID,
    body: OutlineIn,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Accept the outline, with the researcher's edits; the paper is then written."""
    workspace = await _workspace(db, principal, project_id, workspace_id, write=True)
    await engine.accept(request.app.state, workspace, principal.user.id, body.model_dump())
    return ok(await _view(request, workspace))


@router.post("/feedback", status_code=202, response_model=ApiResponse[dict[str, Any]])
async def give_feedback(
    project_id: UUID,
    workspace_id: UUID,
    body: FeedbackIn,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Revise one section on the researcher's words, then humanize and check it again."""
    workspace = await _workspace(db, principal, project_id, workspace_id, write=True)
    await engine.feedback(request.app.state, workspace, principal.user.id, body.section,
                          body.text)  # fmt: skip
    return ok(await _view(request, workspace))


@router.get("/paper.{fmt}")
async def paper_file(
    project_id: UUID,
    workspace_id: UUID,
    fmt: str,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
):
    workspace = await _workspace(db, principal, project_id, workspace_id, write=False)
    async with study_reads(request.app.state, workspace.id) as reads:
        paper = (await service.state_of(reads, workspace))["paper"]
    if paper is None:
        raise APIError(404, "NO_PAPER", "There is no paper yet")
    if fmt == "pdf":
        if not paper.get("pdf"):
            raise APIError(409, "NO_PDF", "; ".join(paper.get("pdf_errors") or [])
                           or "The PDF did not compile")  # fmt: skip
        body, media = base64.b64decode(paper["pdf"]), "application/pdf"
    elif fmt == "md":
        body, media = paper["markdown"].encode("utf-8"), "text/markdown; charset=utf-8"
    elif fmt == "tex":
        body, media = paper["latex"].encode("utf-8"), "application/x-tex"
    else:
        raise APIError(404, "NOT_FOUND", "The paper comes as pdf, md or tex")
    return Response(
        content=body,
        media_type=media,
        headers={"Content-Disposition": f'attachment; filename="paper.{fmt}"'},
    )
