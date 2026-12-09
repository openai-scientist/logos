"""The routes of Project Explore (see ``service``): the dataset versions of the library that can be
explored, and the threads of questions asked of one to five of them with Data Formulator. The
model's key and Data Formulator's dialog never leave. A person outside the project gets the same
refusal as on the other routes of the project."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import ensure_writable_project, require_project_access
from management.core.errors import APIError
from management.core.responses import ApiResponse, ok
from management.core.sessions import Principal, require_active_csrf, require_active_principal
from management.datasets.service import require_dataset_reader
from management.db.session import get_db
from management.explore import service
from management.workspace.data import formulator

router = APIRouter(prefix="/projects/{project_id}/explore", tags=["project explore"])


class SessionCreate(BaseModel):
    title: str | None = Field(default=None, max_length=200)
    dataset_version_ids: list[UUID] = Field(default_factory=list, max_length=service.MAX_VERSIONS)


class SessionUpdate(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=200)
    dataset_version_ids: list[UUID] | None = Field(default=None, max_length=service.MAX_VERSIONS)


class ThreadCreate(BaseModel):
    title: str | None = Field(default=None, max_length=200)


class ThreadUpdate(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=200)


class ThreadAsk(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    parent_step_id: UUID | None = None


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
            "threads": await service.threads(db, project_id, session.id),
        }
    )


@router.patch("/sessions/{session_id}", response_model=ApiResponse[dict[str, Any]])
async def update_session(
    project_id: UUID,
    session_id: UUID,
    body: SessionUpdate,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Rename a session or change its data; threads stay, and their steps keep the tables they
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
    """Remove the session with its threads and steps."""
    await _writer(db, principal, project_id)
    session = await service.session_of(db, project_id, session_id)
    await service.delete_session(db, session)
    await db.commit()
    return Response(status_code=204)


@router.post(
    "/sessions/{session_id}/threads",
    status_code=201,
    response_model=ApiResponse[dict[str, Any]],
)
async def create_thread(
    project_id: UUID,
    session_id: UUID,
    body: ThreadCreate,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """A new thread in the session; its title defaults to ``Thread N``."""
    await _writer(db, principal, project_id)
    session = await service.session_of(db, project_id, session_id)
    thread = await service.create(db, session, body.title, principal.user.id)
    await db.commit()
    return ok(await service.item_of(db, thread))


@router.get("/threads", response_model=ApiResponse[list[dict[str, Any]]])
async def list_threads(
    project_id: UUID,
    session_id: UUID | None = None,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[dict[str, Any]]]:
    """The threads of the project, or of one session with ``session_id``."""
    await _reader(db, principal, project_id)
    return ok(await service.threads(db, project_id, session_id))


@router.get("/threads/{thread_id}", response_model=ApiResponse[dict[str, Any]])
async def read_thread(
    project_id: UUID,
    thread_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    await _reader(db, principal, project_id)
    thread = await service.thread_of(db, project_id, thread_id)
    return ok(
        {
            "thread": await service.item_of(db, thread),
            "steps": [service.step_item(s) for s in await service.steps(db, thread.id)],
        }
    )


@router.patch("/threads/{thread_id}", response_model=ApiResponse[dict[str, Any]])
async def update_thread(
    project_id: UUID,
    thread_id: UUID,
    body: ThreadUpdate,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Rename a thread; the data its questions read is the session's."""
    await _writer(db, principal, project_id)
    thread = await service.thread_of(db, project_id, thread_id)
    if body.title is not None:
        title = body.title.strip()
        if not title:
            raise APIError(422, "VALIDATION_ERROR", "A title is required")
        thread.title = title
    await db.commit()
    return ok(await service.item_of(db, thread))


@router.delete("/threads/{thread_id}", status_code=204)
async def delete_thread(
    project_id: UUID,
    thread_id: UUID,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Response:
    await _writer(db, principal, project_id)
    thread = await service.thread_of(db, project_id, thread_id)
    await service.delete_thread(db, thread)
    await db.commit()
    return Response(status_code=204)


@router.post(
    "/threads/{thread_id}/ask", status_code=201, response_model=ApiResponse[dict[str, Any]]
)
async def ask_in_thread(
    project_id: UUID,
    thread_id: UUID,
    body: ThreadAsk,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Ask Data Formulator about the thread's versions; with ``parent_step_id`` the question
    follows up on that step's answer. Each version is read under the seal's rules (a Look in the
    Workspace that sealed it). A failed or timed-out call is a stored step with status "error".
    404 NOT_FOUND, 409 DATASET_FILE_MISSING, PARENT_UNREADABLE, SEALED_IN_SEVERAL,
    PARENT_NOT_ANSWERED; 503 FORMULATOR_OFF."""
    await _writer(db, principal, project_id)
    thread = await service.thread_of(db, project_id, thread_id)
    parent = None
    if body.parent_step_id is not None:
        parent = await service.parent_of(db, thread, body.parent_step_id)
    session = await service.session_of(db, project_id, thread.session_id)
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
    step = service.keep(thread, answer, body.question, parent, tables, principal.user.id)
    db.add(step)
    await db.commit()
    return ok(service.step_item(step))
