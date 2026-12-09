"""The routes of Project Explore (see ``service``): the dataset versions of the library that can be
explored, and the sessions that hold them and the questions asked of them with Data Formulator. The
model's key and Data Formulator's dialog never leave. A person outside the project gets the same
refusal as on the other routes of the project."""

from __future__ import annotations

import asyncio
import re
import time
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import ensure_writable_project, require_project_access
from management.core.errors import APIError
from management.core.responses import ApiResponse, ok
from management.core.sessions import Principal, require_active_csrf, require_active_principal
from management.datasets.service import require_dataset_reader
from management.db.session import get_db
from management.explore import service
from management.explore.models import ProjectExploreSession
from management.workspace.data import formulator

_running: dict[tuple[UUID, UUID], asyncio.Task] = {}

router = APIRouter(prefix="/projects/{project_id}/explore", tags=["project explore"])


class SessionCreate(BaseModel):
    title: str | None = Field(default=None, max_length=200)
    dataset_version_ids: list[UUID] = Field(default_factory=list, max_length=service.MAX_VERSIONS)


class SessionUpdate(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=200)
    dataset_version_ids: list[UUID] | None = Field(default=None, max_length=service.MAX_VERSIONS)


class SessionAsk(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    parent_step_id: UUID | None = None
    request_id: UUID | None = None


async def _reader(db: AsyncSession, principal: Principal, project_id: UUID) -> None:
    """Whoever may preview the project's datasets; the rows of an answer are data."""
    await require_project_access(db, principal, project_id)
    await require_dataset_reader(db, principal, project_id)


async def _writer(db: AsyncSession, principal: Principal, project_id: UUID) -> None:
    project, _ = await require_project_access(db, principal, project_id, contribute=True)
    ensure_writable_project(project)
    await require_dataset_reader(db, principal, project_id)


@router.get("/sources", response_model=ApiResponse[list[dict[str, Any]]])
async def list_sources(
    project_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[dict[str, Any]]]:
    """The platform-stored dataset versions of the project (latest first within a dataset), whether
    each can be read now, and the data Workspaces that sealed it. Never a row."""
    await _reader(db, principal, project_id)
    return ok(await service.sources(db, request.app.state.file_store, project_id))


@router.get("/sessions", response_model=ApiResponse[list[dict[str, Any]]])
async def list_sessions(
    project_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[dict[str, Any]]]:
    """The project's analysis sessions, the most recently active first."""
    await _reader(db, principal, project_id)
    return ok(await service.sessions(db, project_id))


@router.post("/sessions", status_code=201, response_model=ApiResponse[dict[str, Any]])
async def create_session(
    project_id: UUID,
    body: SessionCreate,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """A session; it may start with no data and load it later (PATCH)."""
    await _writer(db, principal, project_id)
    session = await service.create_session(
        db, project_id, body.title, body.dataset_version_ids, principal.user.id
    )
    await db.commit()
    return ok((await service.session_items(db, [session]))[0])


@router.get("/sessions/{session_id}", response_model=ApiResponse[dict[str, Any]])
async def read_session(
    project_id: UUID,
    session_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    await _reader(db, principal, project_id)
    session = await service.session_of(db, project_id, session_id)
    return ok(
        {
            "session": (await service.session_items(db, [session]))[0],
            "steps": [service.step_item(s) for s in await service.steps(db, session.id)],
        }
    )


@router.get("/sessions/{session_id}/data", response_model=ApiResponse[list[dict[str, Any]]])
async def session_data(
    project_id: UUID,
    session_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[dict[str, Any]]]:
    await _reader(db, principal, project_id)
    session = await service.session_of(db, project_id, session_id)
    versions = await service.versions_of(
        db, project_id, [UUID(v) for v in session.dataset_version_ids], minimum=0
    )
    return ok(await service.session_data(request, db, project_id, versions, principal.user.id))


@router.post(
    "/sessions/{session_id}/ask/{request_id}/cancel",
    status_code=202,
    response_model=ApiResponse[dict[str, Any]],
)
async def cancel_ask(
    project_id: UUID,
    session_id: UUID,
    request_id: UUID,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    await _writer(db, principal, project_id)
    await service.session_of(db, project_id, session_id)
    task = _running.get((session_id, request_id))
    if task is None or task.done() or task.cancelling():
        raise APIError(404, "ASK_NOT_RUNNING", "Ask is not running")
    task.cancel()
    return ok({"cancelled": True})


@router.patch("/sessions/{session_id}", response_model=ApiResponse[dict[str, Any]])
async def update_session(
    project_id: UUID,
    session_id: UUID,
    body: SessionUpdate,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Rename a session or change its data; its steps keep the tables they
    read."""
    await _writer(db, principal, project_id)
    session = await service.session_of(db, project_id, session_id)
    if body.title is not None:
        title = body.title.strip()
        if not title:
            raise APIError(422, "VALIDATION_ERROR", "A title is required")
        session.title = title
    if body.dataset_version_ids is not None:
        await service.versions_of(db, project_id, body.dataset_version_ids, minimum=0)
        session.dataset_version_ids = [str(v) for v in body.dataset_version_ids]
    await db.commit()
    return ok((await service.session_items(db, [session]))[0])


@router.delete("/sessions/{session_id}", status_code=204)
async def delete_session(
    project_id: UUID,
    session_id: UUID,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Response:
    """Remove the session with its steps."""
    await _writer(db, principal, project_id)
    session = await service.session_of(db, project_id, session_id)
    await service.delete_session(db, session)
    await db.commit()
    return Response(status_code=204)


@router.post(
    "/sessions/{session_id}/ask", status_code=201, response_model=ApiResponse[dict[str, Any]]
)
async def ask_in_session(
    project_id: UUID,
    session_id: UUID,
    body: SessionAsk,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Ask Data Formulator about the session's data; with ``parent_step_id`` the question
    follows up on that step's answer. Each version is read under the seal's rules (a Look in the
    Workspace that sealed it). A failed or timed-out call is a stored step with status "error".
    404 NOT_FOUND, 409 DATASET_FILE_MISSING, PARENT_UNREADABLE, SEALED_IN_SEVERAL,
    PARENT_NOT_ANSWERED; 503 FORMULATOR_OFF."""
    started_at, clock = datetime.now(UTC), time.monotonic()
    await _writer(db, principal, project_id)
    session = await service.session_of(db, project_id, session_id)
    parent = None
    if body.parent_step_id is not None:
        parent = await service.parent_of(db, session, body.parent_step_id)
    if not session.dataset_version_ids:
        raise APIError(
            409, "SESSION_HAS_NO_DATA", "Load a dataset version into this session before asking."
        )
    versions = await service.versions_of(
        db, project_id, [UUID(v) for v in session.dataset_version_ids]
    )
    await db.commit()
    if not request.app.state.settings.explorer_url:
        raise APIError(503, "FORMULATOR_OFF", "Data Formulator is not available on this server.")
    key = (session_id, body.request_id) if body.request_id is not None else None
    task = asyncio.current_task()
    if key is not None and key in _running:
        raise APIError(409, "ASK_ALREADY_RUNNING", "Request is already running")
    if key is not None and task is not None:
        _running[key] = task
    try:
        model = await formulator.model(db, request.app.state)
        reads = await service.read_all(request, db, project_id, versions, principal.user.id)
        names = service.table_names([d for _v, d in versions])
        before = None if parent is None else (parent.dialog, parent.rows or [])
        answer = await formulator.ask(
            request.app.state,
            model,
            reads[0],
            body.question,
            before,
            extra_tables=list(zip(names[1:], reads[1:], strict=True)) or None,
            name=names[0],
        )
        tables = service.tables_of(versions, names, reads)
        step = service.keep(session, answer, body.question, parent, tables, principal.user.id)
        step.started_at = started_at
        step.duration_ms = int((time.monotonic() - clock) * 1000)
        if re.fullmatch(r"Session \d+", session.title) and not await service.steps(db, session.id):
            title = " ".join(body.question.split())
            if len(title) > 80:
                title = title[:81].rsplit(" ", 1)[0] or title[:80]
            if title:
                await db.execute(
                    update(ProjectExploreSession)
                    .where(
                        ProjectExploreSession.id == session.id,
                        ProjectExploreSession.title == session.title,
                    )
                    .values(title=title[:80])
                )
        db.add(step)
        # Once persistence begins, the ask is no longer cancellable.
        if key is not None and _running.get(key) is task:
            _running.pop(key, None)
        await db.commit()
        return ok(service.step_item(step))
    except asyncio.CancelledError:
        await db.rollback()
        raise APIError(409, "ASK_CANCELLED", "Ask was cancelled") from None
    finally:
        if key is not None and _running.get(key) is task:
            _running.pop(key, None)
