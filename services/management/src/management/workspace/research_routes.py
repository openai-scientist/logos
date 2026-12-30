"""The routes of the Research Package: the four Workspaces of a project read as one study."""

from __future__ import annotations

from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import require_project_access
from management.core.errors import APIError
from management.core.responses import ApiResponse, ok
from management.core.sessions import Principal, require_active_principal
from management.db.session import get_db
from management.infra.file_store import attachment_headers
from management.workspace import research, result_files, studies
from management.workspace.record import Actor

router = APIRouter(prefix="/{project_id}/research", tags=["research package"])
WAIT = 45
Study = Annotated[
    str | None, Query(max_length=64, description="A study's ``id``, as ``/research/studies`` lists")
]
Line = Annotated[
    str | None, Query(max_length=64, description="One of its ``lines``; the first when left out")
]


@router.get("/studies", response_model=ApiResponse[dict[str, Any]])
async def list_studies(
    project_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """The studies of the project, the newest first: each question with the Runs that answer it,
    joined by what each Run was started from. ``lines``: one per way the question was tested, the
    one to read first in front. ``unused_data``: data Runs no question was asked of yet."""
    await require_project_access(db, principal, project_id)
    return ok(await studies.studies_of(db, project_id))


@router.get("", response_model=ApiResponse[dict[str, Any]])
async def read_research(
    project_id: UUID,
    request: Request,
    study: Study = None,
    line: Line = None,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """The Research Package as it stands: the answer and how sure, the four stages, the three
    handovers from both sides, each column, hypothesis and limitation from where it was born, each
    number back to its source, what does not carry, an IMRaD draft and the effort. A stage not
    made yet is named in ``stages_missing``; ``working`` true: a stage is still making its
    results, read again in a moment. ``study``: of that study alone; without it, of the latest
    Run of every stage."""
    await require_project_access(db, principal, project_id)
    actor = Actor("user", principal.user.id)
    return ok(await research.gather(request.app.state, db, project_id, actor, WAIT, study, line))


@router.get("/files/{name}", response_class=Response)
async def read_research_file(
    project_id: UUID,
    name: str,
    request: Request,
    study: Study = None,
    line: Line = None,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Response:
    """One file of ``take_away``. Only the research package in ``research.zip`` holds rows of the
    data, and its delivery is audited. While a stage is still
    making its results the file is made from the others, and ``X-Stages-Working`` names the stages
    it lacks; only when no stage is made yet the answer is 202 with ``working`` true."""
    about = next((f for f in research.FILES if f["name"] == name), None)
    if about is None:
        raise APIError(404, "NOT_FOUND", "The Research Package has no such file")
    await require_project_access(db, principal, project_id)
    state, actor = request.app.state, Actor("user", principal.user.id)
    chosen, joined, made = await research.collect(state, db, project_id, actor, WAIT, study, line)
    page = research.build(chosen, joined, made)
    working = [k for k, m in made.items() if m.get("working")]
    if working and not page["stages_made"]:
        names = ", ".join(research.NAMES[k] for k in working)
        return JSONResponse(
            {
                "working": True,
                "stages_working": working,
                "message": f"{names}: the results are still being made, ask again soon",
            },
            status_code=202,
        )
    extra = (
        await research.stage_files(state, chosen, made, actor) if name == "research.zip" else None
    )
    if extra and not isinstance(extra["workspaces/execution/research-package.zip"], str):
        await result_files.delivered(db, principal, project_id, "project", project_id, name)
    content = await run_in_threadpool(research.file, page, made, name, extra)
    if content is None:
        raise APIError(404, "NOT_FOUND", "This file cannot be made yet")
    headers = {**attachment_headers(name), "Cache-Control": "private, no-store"}
    if working:
        headers["X-Stages-Working"] = ", ".join(working)
    return result_files.sent(content, about["media_type"], headers)
