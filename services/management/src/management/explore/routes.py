"""The routes of Project Explore (see ``service``): the dataset versions of the library that can be
explored, and the sessions that hold them and the questions asked of them with Data Formulator. The
model's key and Data Formulator's dialog never leave. A person outside the project gets the same
refusal as on the other routes of the project."""

from __future__ import annotations

import asyncio
import json
import logging
import time
import weakref
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import UUID, uuid4

import httpx
from fastapi import APIRouter, Depends, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import ensure_writable_project, require_project_access
from management.core.errors import APIError
from management.core.responses import ApiResponse, ok
from management.core.sessions import Principal, require_active_csrf, require_active_principal
from management.datasets.pseudonyms import told
from management.datasets.service import require_dataset_reader
from management.db.session import get_db
from management.explore import (
    ask_progress,
    data_checks,
    explanations,
    guard,
    intent,
    paper_answers,
    reference_documents,
    reports,
    service,
    suggested_questions,
    titles,
)
from management.explore.models import ProjectExploreSession, ProjectExploreStep
from management.papers.models import PaperEvidence, PaperProfile
from management.projects.models import ProjectFile
from management.workspace.data import formulator

_running: dict[tuple[UUID, UUID], asyncio.Task] = {}
_report_locks: weakref.WeakValueDictionary[UUID, asyncio.Lock] = weakref.WeakValueDictionary()
logger = logging.getLogger("management.explore.stream")

router = APIRouter(prefix="/projects/{project_id}/explore", tags=["project explore"])


class SessionCreate(BaseModel):
    title: str | None = Field(default=None, max_length=200)
    dataset_version_ids: list[UUID] = Field(default_factory=list, max_length=service.MAX_VERSIONS)
    dataset_resources: dict[str, list[str]] = Field(default_factory=dict)
    paper_file_ids: list[UUID] = Field(default_factory=list, max_length=100)


class SessionUpdate(BaseModel):
    title: str | None = Field(default=None, max_length=200)
    dataset_version_ids: list[UUID] | None = Field(default=None, max_length=service.MAX_VERSIONS)
    dataset_resources: dict[str, list[str]] | None = None
    paper_file_ids: list[UUID] | None = Field(default=None, max_length=100)


class ClarificationConfirmation(BaseModel):
    source_id: str
    metric_column: str
    confirmed: Literal[True]


class SessionAsk(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    parent_step_id: UUID | None = None
    request_id: UUID | None = None
    scope: Literal["auto", "data", "papers"] = "auto"
    clarification_confirmation: ClarificationConfirmation | None = None
    reference_document_ids: list[UUID] = Field(default_factory=list, max_length=24)


class SessionAnalyze(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    parent_step_id: UUID | None = None
    max_steps: int = Field(default=6, ge=1, le=8)
    request_id: UUID | None = None
    clarification_confirmation: ClarificationConfirmation | None = None
    reference_document_ids: list[UUID] = Field(default_factory=list, max_length=24)


class InsightBody(BaseModel):
    chart_id: str | None = None


async def _reader(db: AsyncSession, principal: Principal, project_id: UUID) -> None:
    """Whoever may preview the project's datasets; the rows of an answer are data."""
    await require_project_access(db, principal, project_id)
    await require_dataset_reader(db, principal, project_id)


async def _writer(db: AsyncSession, principal: Principal, project_id: UUID) -> None:
    project, _ = await require_project_access(db, principal, project_id, contribute=True)
    ensure_writable_project(project)
    await require_dataset_reader(db, principal, project_id)


async def _validate_resources(db, project_id, ids, selections):
    versions = await service.versions_of(db, project_id, [UUID(v) for v in ids], minimum=0)
    by_id = {str(version.id): version for version, _ in versions}
    for version_id, names in selections.items():
        version = by_id.get(version_id)
        if version is None or version.layout != "package":
            raise APIError(422, "INVALID_DATASET", "Select resources from selected packages only.")
        if len(names) != 1:
            raise APIError(409, "PACKAGE_MULTI_TABLE_UNSUPPORTED", "Select one table for now.")
        resources = await service.package_resources(db, version.id)
        if not any(r.name == names[0] and r.row_count is not None for r in resources):
            raise APIError(404, "NOT_FOUND", "The selected table was not found.")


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
    await paper_answers.sources(db, project_id, body.paper_file_ids)
    session.paper_file_ids = [str(v) for v in body.paper_file_ids]
    await _validate_resources(db, project_id, session.dataset_version_ids, body.dataset_resources)
    session.dataset_resources = body.dataset_resources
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
            "steps": await service.step_items_with_evidence(
                db, project_id, await service.steps(db, session.id)
            ),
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
    return ok(
        await service.session_data(
            request, db, project_id, versions, principal.user.id, session.dataset_resources
        )
    )


@router.get("/sessions/{session_id}/suggestions", response_model=ApiResponse[list[str]])
async def suggestions(
    project_id: UUID,
    session_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
):
    await _reader(db, principal, project_id)
    session = await service.session_of(db, project_id, session_id)
    versions = await service.versions_of(
        db, project_id, [UUID(value) for value in session.dataset_version_ids], minimum=0
    )
    chosen = await paper_answers.sources(
        db, project_id, [UUID(value) for value in session.paper_file_ids]
    )
    prompts = []
    held = await service.holdings(db, project_id)
    names = await service.dataset_names(db, session) if len(versions) > 1 else []
    for index, (version, _) in enumerate(versions):
        holding = held.get(str(version.id), service.Holding())
        columns = (
            []
            if holding.sealed
            else [name for name in (version.column_names or []) if name not in holding.outcomes]
        )
        # The name the screen shows, and only when there is more than one table to tell apart.
        where = f" in {names[index]}" if len(names) > 1 else ""
        prompts += suggested_questions.for_table(columns, where)
    for _, file in chosen:
        profile = await db.get(PaperProfile, file.id)
        topics = profile.profile.get("topics", []) if profile else []
        name = file.original_filename if len(chosen) > 1 else None
        prompts += suggested_questions.for_document(name, topics[0] if topics else None)
    return ok(prompts[:4])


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
    if body.dataset_version_ids is not None:
        await service.versions_of(db, project_id, body.dataset_version_ids, minimum=0)
        session.dataset_version_ids = [str(v) for v in body.dataset_version_ids]
    if body.dataset_version_ids is not None and body.dataset_resources is None:
        session.dataset_resources = {
            key: value
            for key, value in (session.dataset_resources or {}).items()
            if key in session.dataset_version_ids
        }
    if body.dataset_resources is not None:
        await _validate_resources(
            db, project_id, session.dataset_version_ids, body.dataset_resources
        )
        session.dataset_resources = body.dataset_resources
    if body.paper_file_ids is not None:
        await paper_answers.sources(db, project_id, body.paper_file_ids)
        session.paper_file_ids = [str(v) for v in body.paper_file_ids]
    if body.title is not None and body.title.strip():
        session.title = body.title.strip()
        session.title_source = "user"
    elif body.title is not None or (
        body.dataset_version_ids is not None and session.title_source in ("default", "data")
    ):
        await service.reset_title(db, session)
    await db.commit()
    return ok((await service.session_items(db, [session]))[0])


@router.post(
    "/sessions/{session_id}/title/regenerate",
    status_code=202,
    response_model=ApiResponse[dict[str, Any]],
)
async def regenerate_title(
    project_id: UUID,
    session_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
):
    await _writer(db, principal, project_id)
    session = await service.session_of(db, project_id, session_id)
    if session.title_source == "user":
        raise APIError(409, "TITLE_IS_USER", "Reset the user title before regenerating.")
    step = await db.scalar(
        select(ProjectExploreStep)
        .where(ProjectExploreStep.session_id == session.id, ProjectExploreStep.status == "ok")
        .order_by(ProjectExploreStep.created_at, ProjectExploreStep.id)
        .limit(1)
    )
    if step is None:
        raise APIError(409, "TITLE_NO_ANSWER", "An answered question is required.")
    titles.start(
        request.app.state,
        session,
        step.question,
        await service.dataset_names(db, session),
        principal.user.id,
    )
    return ok({"accepted": True})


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


@router.post("/intent", response_model=ApiResponse[dict[str, str]])
async def classify_project_intent(
    project_id: UUID,
    body: SessionAsk,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
):
    """Recognize explicit report commands without creating a draft session."""
    await _writer(db, principal, project_id)
    if body.scope == "auto":
        raise APIError(422, "SCOPE_REQUIRED", "Choose data or papers before classifying intent.")
    return ok(intent.classify(body.question, body.scope))


@router.post("/sessions/{session_id}/intent", response_model=ApiResponse[dict[str, str]])
async def classify_session_intent(
    project_id: UUID,
    session_id: UUID,
    body: SessionAsk,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
):
    """Recognize explicit report commands; this does not start a job or call a model."""
    await _writer(db, principal, project_id)
    await service.session_of(db, project_id, session_id)
    if body.scope == "auto":
        raise APIError(422, "SCOPE_REQUIRED", "Choose data or papers before classifying intent.")
    return ok(intent.classify(body.question, body.scope))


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
    paper_ids = [UUID(value) for value in session.paper_file_ids]
    if paper_ids:
        await paper_answers.sources(db, project_id, paper_ids)
    if session.dataset_version_ids and paper_ids:
        scope = body.scope
        if scope == "auto":
            ask_progress.emit("route", "Classifying the question for the selected sources")
            scope = await paper_answers.route(
                request.app.state,
                await formulator.model(db, request.app.state, project_id, principal.user.id),
                body.question,
            )
    elif paper_ids:
        scope = "papers"
    else:
        scope = "data"
    ask_progress.emit(
        "route", f"Selected {scope} source" if scope != "both" else "Both sources required"
    )
    if scope == "both":
        step = ProjectExploreStep(
            session_id=session.id,
            parent_step_id=parent.id if parent else None,
            question=body.question,
            status="unsupported",
            kind="paper_answer",
            message=(
                "This question needs both data and papers, which is not supported yet. "
                "Ask about one of them."
            ),
            part="none",
            rows_read=0,
            with_outcome=False,
            tables=[],
            created_by=principal.user.id,
            started_at=started_at,
            duration_ms=int((time.monotonic() - clock) * 1000),
        )
        db.add(step)
        ask_progress.before_commit(step)
        await db.commit()
        return ok(service.step_item(step))
    if scope == "papers":
        if body.reference_document_ids:
            raise APIError(422, "VALIDATION_ERROR", "Reference documents require data scope")
        key = (session_id, body.request_id) if body.request_id is not None else None
        task = asyncio.current_task()
        if key is not None and key in _running:
            raise APIError(409, "ASK_ALREADY_RUNNING", "Request is already running")
        if key is not None and task is not None:
            _running[key] = task
        try:
            payload = await paper_answers.answer(
                request.app.state,
                db,
                project_id,
                paper_ids,
                body.question,
                principal.user.id,
                parent,
            )
            step = ProjectExploreStep(
                session_id=session.id,
                parent_step_id=parent.id if parent else None,
                question=body.question,
                status="ok",
                kind="paper_answer",
                paper_answer=payload,
                part="none",
                rows_read=0,
                with_outcome=False,
                tables=[],
                created_by=principal.user.id,
                started_at=started_at,
                duration_ms=int((time.monotonic() - clock) * 1000),
            )
            db.add(step)
            ask_progress.before_commit(step)
            if key is not None and _running.get(key) is task:
                _running.pop(key, None)
            await db.commit()
            result = service.step_item(step)
            await titles.start_for_step(request.app.state, step.id)
            return ok(result)
        except asyncio.CancelledError:
            await db.rollback()
            raise APIError(409, "ASK_CANCELLED", "Ask was cancelled") from None
        finally:
            if key is not None and _running.get(key) is task:
                _running.pop(key, None)
    guard.require_rollout(request.app.state.settings, project_id)
    if parent is not None and parent.kind == "paper_answer":
        raise APIError(409, "PARENT_NOT_ANSWERED", "Data follow-up needs a data answer")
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
        references, reference_context, reference_provenance = await reference_documents.retrieve(
            request.app.state, db, project_id, body.reference_document_ids, body.question
        )
        reference_documents.check_parent(parent, references)
        model = await formulator.model(db, request.app.state, project_id, principal.user.id)
        selected_versions = versions
        versions, names, reads = await service.read_all(
            request,
            db,
            project_id,
            versions,
            principal.user.id,
            selections=session.dataset_resources,
        )
        actual_sources = list(
            {
                str(v.id): {"id": str(v.id), "label": d.name, "kind": "dataset"}
                for v, d in versions
            }.values()
        )
        ask_progress.emit("retrieve", "Opened the dataset", actual_sources)
        tables = await service.snapshot_tables(
            db, project_id, selected_versions, reads, session.dataset_resources
        )
        if parent is not None:
            service.require_same_sources(parent, tables, reads)
        question, constraints = guard.confirmation(parent, body, tables)
        frames = guard.data_tables(tables, reads)
        preflight = data_checks.preflight(question, frames, constraints)
        note, nothing = formulator.said_of(reads)
        if preflight.status == "blocked" or nothing:
            outcome = "clarification" if preflight.clarification else "insufficient_evidence"
            guard.store(tables, guard.metadata(preflight, tables, outcome=outcome))
            tables[0]["_explore"]["reference_documents"] = references
            tables[0]["_explore"]["reference_provenance"] = reference_provenance
            step = service.keep(
                session,
                {
                    "status": "error",
                    "message": None
                    if nothing
                    else preflight.clarification or "; ".join(preflight.reasons),
                },
                question,
                parent,
                tables,
                principal.user.id,
                note,
            )
            step.started_at = started_at
            step.duration_ms = int((time.monotonic() - clock) * 1000)
            db.add(step)
            ask_progress.before_commit(step)
            await db.commit()
            return ok(service.step_item(step))
        before = None if parent is None or constraints else (parent.dialog, parent.rows or [])
        engine_question = guard.engine_question(question, preflight.constraints, tables)
        if before is not None:
            engine_question = guard.follow_up(engine_question, parent.question)
        engine_question = told(engine_question, guard.personal(tables))
        engine_question = reference_documents.apply(engine_question, reference_context)
        ask_progress.emit("synthesize", "Running data analysis")
        answer = await formulator.ask(
            request.app.state,
            model,
            reads[0],
            engine_question,
            before,
            extra_tables=list(zip(names[1:], reads[1:], strict=True)) or None,
            name=names[0],
            on_text=ask_progress.draft if ask_progress.drafting() else None,
            on_code=ask_progress.code if ask_progress.drafting() else None,
        )
        if answer.get("status") == "ok" and answer.get("code"):
            ask_progress.emit("code", "Analysis returned executable code")
        elif answer.get("status") != "ok":
            ask_progress.emit("error", "Data analysis did not complete")
        guard.held_back(versions, reads, tables)
        if answer.get("status") == "ok":
            checked = guard.verify(question, frames, answer, preflight.constraints)
            if before is not None and checked.status != "blocked":
                data_checks.compare_with_previous(checked, before[1], guard.result_data(answer))
            outcome = "answered" if checked.status != "blocked" else "insufficient_evidence"
            if checked.status == "blocked":
                answer = {"status": "error", "message": "; ".join(checked.reasons)}
        else:
            checked, outcome = preflight, "execution_error"
        guard.store(
            tables,
            guard.metadata(checked, tables, outcome=outcome, df_version=answer.get("df_version")),
        )
        tables[0]["_explore"]["reference_documents"] = references
        tables[0]["_explore"]["reference_provenance"] = reference_provenance
        step = service.keep(session, answer, question, parent, tables, principal.user.id, note)
        step.started_at = started_at
        step.duration_ms = int((time.monotonic() - clock) * 1000)
        db.add(step)
        ask_progress.before_commit(step)
        # Once persistence begins, the ask is no longer cancellable.
        if key is not None and _running.get(key) is task:
            _running.pop(key, None)
        await db.commit()
        result = service.step_item(step)
        if step.status == "ok":
            await titles.start_for_step(request.app.state, step.id)
            explanations.start(request.app.state, step, model)
        return ok(result)
    except asyncio.CancelledError:
        await db.rollback()
        raise APIError(409, "ASK_CANCELLED", "Ask was cancelled") from None
    finally:
        if key is not None and _running.get(key) is task:
            _running.pop(key, None)


async def _with_explanation(request: Request, item: dict[str, Any], queue: asyncio.Queue) -> dict:
    """The answered step once its detailed explanation is written: the explanation is part of
    the streamed ask, its text sent as ``explanation`` events while the model writes it."""
    try:
        step_id = UUID(str(item.get("id")))
    except ValueError:
        return item
    writing = explanations.live.get(step_id)
    if writing is None:
        return item
    queue.put_nowait(
        (
            "progress",
            {
                "at": datetime.now(UTC).isoformat(),
                "type": "summary",
                "label": "Writing the detailed explanation",
            },
        )
    )
    async for change in writing.follow():
        if change is not None:
            queue.put_nowait(("explanation", change))
    async with request.app.state.session_factory() as db:
        step = await db.get(ProjectExploreStep, step_id)
        return service.step_item(step) if step is not None else item


@router.post("/sessions/{session_id}/ask/stream")
async def stream_ask(
    project_id: UUID,
    session_id: UUID,
    body: SessionAsk,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> StreamingResponse:
    """Stream observed progress and the persisted result, without changing the existing ask API."""
    await _writer(db, principal, project_id)
    await service.session_of(db, project_id, session_id)
    request_id = body.request_id or uuid4()
    key = (session_id, request_id)
    if key in _running:
        raise APIError(409, "ASK_ALREADY_RUNNING", "Request is already running")
    queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

    def disarm() -> None:
        if _running.get(key) is task:
            _running.pop(key, None)

    async def run() -> None:
        tokens = ask_progress.bind(
            lambda event: queue.put_nowait(("progress", event)),
            disarm,
            lambda name, data: queue.put_nowait((name, data)),
        )
        try:
            async with request.app.state.session_factory() as worker_db:
                result = await ask_in_session(
                    project_id,
                    session_id,
                    body.model_copy(update={"request_id": None}),
                    request,
                    principal,
                    worker_db,
                )
            queue.put_nowait(("result", await _with_explanation(request, result.data, queue)))
        except asyncio.CancelledError:
            queue.put_nowait(("error", {"code": "ASK_CANCELLED", "message": "Ask was cancelled"}))
        except APIError as exc:
            error = {"code": exc.code, "message": exc.message}
            if exc.reason:
                error["reason"] = exc.reason
            queue.put_nowait(("error", error))
        except Exception as exc:  # noqa: BLE001 - never stream provider or database internals
            logger.warning("Streamed ask failed (%s)", type(exc).__name__)
            queue.put_nowait(("error", {"code": "ASK_FAILED", "message": "Ask failed"}))
        finally:
            disarm()
            ask_progress.reset(tokens)
            queue.put_nowait(("done", None))

    task = asyncio.create_task(run())
    _running[key] = task

    def cancelled_before_start(finished: asyncio.Task) -> None:
        if finished.cancelled():
            disarm()
            queue.put_nowait(("error", {"code": "ASK_CANCELLED", "message": "Ask was cancelled"}))
            queue.put_nowait(("done", None))

    task.add_done_callback(cancelled_before_start)

    async def events():
        try:
            yield f"event: start\ndata: {json.dumps({'request_id': str(request_id)})}\n\n"
            while True:
                try:
                    name, value = await asyncio.wait_for(queue.get(), timeout=15)
                except TimeoutError:
                    yield ": keepalive\n\n"
                    continue
                if name == "done":
                    break
                payload = json.dumps(jsonable_encoder(value), ensure_ascii=False)
                yield f"event: {name}\ndata: {payload}\n\n"
        finally:
            if not task.done() and _running.get(key) is task:
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )


async def _step(db, project_id, session_id, step_id):
    await service.session_of(db, project_id, session_id)
    step = await db.get(ProjectExploreStep, step_id)
    if step is None or step.session_id != session_id:
        raise APIError(404, "NOT_FOUND", "Step was not found in this session")
    return step


@router.post(
    "/sessions/{session_id}/steps/{step_id}/citations/{number}/confirm",
    response_model=ApiResponse[dict[str, Any]],
)
async def confirm_paper_citation(
    project_id: UUID,
    session_id: UUID,
    step_id: UUID,
    number: int,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
):
    await _writer(db, principal, project_id)
    await require_project_access(db, principal, project_id, contribute=True, lock=True)
    step = await _step(db, project_id, session_id, step_id)
    payload = step.paper_answer or {}
    citation = next(
        (item for item in payload.get("citations", []) if item.get("n") == number), None
    )
    if not citation:
        raise APIError(404, "NOT_FOUND", "Citation was not found")
    file_id = UUID(citation["project_file_id"])
    file = await db.get(ProjectFile, file_id)
    source = payload.get("snapshot", {}).get("sources", {}).get(str(file_id), {})
    if not file or file.project_id != project_id or file.sha256 != source.get("sha256"):
        raise APIError(409, "PAPER_SOURCE_CHANGED", "The cited file is no longer available")
    chosen = await paper_answers.sources(db, project_id, [file_id])
    row = chosen[0][0]
    if (
        row.status not in ("searchable", "profiling", "ready")
        or row.sha256 != file.sha256
        or row.pipeline_version != source.get("pipeline_version")
    ):
        raise APIError(409, "PAPER_SOURCE_CHANGED", "The cited index is no longer available")
    existing = await db.scalar(
        select(PaperEvidence).where(
            PaperEvidence.step_id == step_id, PaperEvidence.number == number
        )
    )
    if existing is None:
        existing = PaperEvidence(
            project_id=project_id,
            step_id=step_id,
            project_file_id=file_id,
            number=number,
            sha256=file.sha256,
            citation=citation,
            confirmed_by=principal.user.id,
        )
        db.add(existing)
        await db.flush()
    return ok(
        {
            "id": existing.id,
            "project_id": project_id,
            "step_id": step_id,
            "n": number,
            "project_file_id": file_id,
            "sha256": existing.sha256,
            **existing.citation,
            "confirmed_by": existing.confirmed_by,
            "confirmed_at": existing.confirmed_at,
        }
    )


@router.post(
    "/sessions/{session_id}/analyze", status_code=202, response_model=ApiResponse[dict[str, Any]]
)
async def analyze_session(
    project_id: UUID,
    session_id: UUID,
    body: SessionAnalyze,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
):
    lock = _report_locks.setdefault(session_id, asyncio.Lock())
    async with lock:
        return await _analyze_session(project_id, session_id, body, request, principal, db)


async def _analyze_session(project_id, session_id, body, request, principal, db):
    await _writer(db, principal, project_id)
    session = await db.scalar(
        select(ProjectExploreSession)
        .where(
            ProjectExploreSession.id == session_id, ProjectExploreSession.project_id == project_id
        )
        .with_for_update()
    )
    if session is None:
        raise APIError(404, "NOT_FOUND", "Session was not found")
    guard.require_rollout(request.app.state.settings, project_id)
    references, reference_context, reference_provenance = await reference_documents.retrieve(
        request.app.state, db, project_id, body.reference_document_ids, body.question
    )
    fingerprint = guard.report_fingerprint(body, session) if body.request_id else None
    if body.request_id:
        previous = await db.scalars(
            select(ProjectExploreStep).where(
                ProjectExploreStep.session_id == session_id, ProjectExploreStep.kind == "report"
            )
        )
        for existing in previous:
            metadata = (existing.tables or [{}])[0].get("_explore", {})
            if metadata.get("request_id") == str(body.request_id):
                if metadata.get("request_fingerprint") != fingerprint:
                    raise APIError(
                        409,
                        "REPORT_REQUEST_CONFLICT",
                        "This request ID belongs to a different report.",
                    )
                reference_documents.check_parent(existing, references)
                return ok(service.step_item(existing))
    if await db.scalar(
        select(ProjectExploreStep.id).where(
            ProjectExploreStep.session_id == session_id,
            ProjectExploreStep.kind == "report",
            ProjectExploreStep.status == "running",
        )
    ):
        raise APIError(409, "REPORT_RUNNING", "A report is already running in this session.")
    parent = (
        await service.parent_of(db, session, body.parent_step_id) if body.parent_step_id else None
    )
    reference_documents.check_parent(parent, references)
    if not session.dataset_version_ids:
        raise APIError(
            409, "SESSION_HAS_NO_DATA", "Load a dataset version into this session before asking."
        )
    if not request.app.state.settings.explorer_url:
        raise APIError(503, "FORMULATOR_OFF", "Data Formulator is not available on this server.")
    versions = await service.versions_of(
        db, project_id, [UUID(v) for v in session.dataset_version_ids]
    )
    model = await formulator.model(db, request.app.state, project_id, principal.user.id)
    selected_versions = versions
    versions, names, reads = await service.read_all(
        request,
        db,
        project_id,
        versions,
        principal.user.id,
        hide_outcome=True,
        selections=session.dataset_resources,
    )
    tables = await service.snapshot_tables(
        db, project_id, selected_versions, reads, session.dataset_resources
    )
    if parent is not None:
        service.require_same_sources(parent, tables, reads)
    question, constraints = guard.confirmation(parent, body, tables)
    frames = guard.data_tables(tables, reads)
    preflight = data_checks.preflight(question, frames, constraints)
    note, nothing = formulator.said_of(reads)
    blocked = preflight.status == "blocked" or nothing
    outcome = "clarification" if preflight.clarification else "insufficient_evidence"
    guard.store(
        tables, guard.metadata(preflight, tables, outcome=outcome if blocked else "running")
    )
    held_back = guard.held_back(versions, reads, tables)
    tables[0]["_explore"]["reference_documents"] = references
    tables[0]["_explore"]["reference_provenance"] = reference_provenance
    if body.request_id:
        tables[0]["_explore"].update(
            request_id=str(body.request_id), request_fingerprint=fingerprint
        )
    step = service.keep(
        session,
        {
            "status": "error",
            "message": None if nothing else preflight.clarification or "; ".join(preflight.reasons),
        },
        question,
        parent,
        tables,
        principal.user.id,
        note,
    )
    if blocked:
        step.kind, step.started_at = "report", datetime.now(UTC)
        db.add(step)
        await db.commit()
        return ok(service.step_item(step))
    step.kind, step.status, step.progress, step.started_at = (
        "report",
        "running",
        [],
        datetime.now(UTC),
    )
    db.add(step)
    await db.commit()
    result = service.step_item(step)
    task = asyncio.create_task(
        reports.run(
            request.app.state,
            step.id,
            reports.payload(
                model,
                names,
                reads,
                reference_documents.apply(
                    told(
                        guard.engine_question(question, preflight.constraints, tables),
                        guard.personal(tables),
                    )
                    + guard.held_back_words(held_back),
                    reference_context,
                ),
                body.max_steps,
            ),
            frames,
            preflight.constraints,
            question,
            model,
            note,
        )
    )
    reports.running[step.id] = task
    return ok(result)


@router.get("/sessions/{session_id}/steps/{step_id}", response_model=ApiResponse[dict[str, Any]])
async def read_step(
    project_id: UUID,
    session_id: UUID,
    step_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
):
    await _reader(db, principal, project_id)
    step = await _step(db, project_id, session_id, step_id)
    return ok((await service.step_items_with_evidence(db, project_id, [step]))[0])


@router.get("/sessions/{session_id}/steps/{step_id}/explanation/stream")
async def stream_explanation(
    project_id: UUID,
    session_id: UUID,
    step_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> StreamingResponse:
    """The detailed explanation as the model writes it: ``draft`` events with its JSON text
    (``reset`` when it starts again), then ``done``; read the step for the saved explanation."""
    await _reader(db, principal, project_id)
    await _step(db, project_id, session_id, step_id)
    writing = explanations.live.get(step_id)

    async def events():
        if writing is not None:
            async for change in writing.follow():
                if change is None:
                    yield ": keepalive\n\n"
                    continue
                yield f"event: draft\ndata: {json.dumps(change, ensure_ascii=False)}\n\n"
        yield "event: done\ndata: {}\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )


@router.post(
    "/sessions/{session_id}/steps/{step_id}/explain",
    status_code=202,
    response_model=ApiResponse[dict[str, Any]],
)
async def rewrite_explanation(
    project_id: UUID,
    session_id: UUID,
    step_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
):
    await _writer(db, principal, project_id)
    step = await _step(db, project_id, session_id, step_id)
    if step.kind != "answer" or step.status != "ok":
        raise APIError(422, "EXPLANATION_UNAVAILABLE", "This step has no answer to explain.")
    await service.require_sendable(db, project_id, step, "EXPLANATION_UNAVAILABLE")
    if step.explanation_status == "pending":
        raise APIError(409, "EXPLANATION_RUNNING", "An explanation is already running.")
    if not request.app.state.settings.explorer_url:
        raise APIError(503, "FORMULATOR_OFF", "Data Formulator is not available on this server.")
    model = await formulator.model(db, request.app.state, project_id, principal.user.id)
    claimed = await db.execute(
        update(ProjectExploreStep)
        .where(
            ProjectExploreStep.id == step.id,
            or_(
                ProjectExploreStep.explanation_status.is_(None),
                ProjectExploreStep.explanation_status != "pending",
            ),
        )
        .values(explanation_status="pending", explanation_detail=None)
    )
    if not claimed.rowcount:
        raise APIError(409, "EXPLANATION_RUNNING", "An explanation is already running.")
    await db.commit()
    result = service.step_item(step)
    explanations.start(request.app.state, step, model)
    return ok(result)


@router.post(
    "/sessions/{session_id}/steps/{step_id}/cancel",
    status_code=202,
    response_model=ApiResponse[dict[str, Any]],
)
async def cancel_report(
    project_id: UUID,
    session_id: UUID,
    step_id: UUID,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
):
    await _writer(db, principal, project_id)
    step = await _step(db, project_id, session_id, step_id)
    task = reports.running.get(step_id)
    if step.status != "running" or task is None or task.done() or task.cancelling():
        raise APIError(404, "STEP_NOT_RUNNING", "Report is not running")
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    reports.running.pop(step_id, None)
    await db.refresh(step)
    if step.status == "running":
        step.status = "cancelled"
        await db.commit()
    return ok({"cancelled": True})


@router.post(
    "/sessions/{session_id}/steps/{step_id}/insight", response_model=ApiResponse[dict[str, Any]]
)
async def chart_insight(
    project_id: UUID,
    session_id: UUID,
    step_id: UUID,
    body: InsightBody,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
):
    await _writer(db, principal, project_id)
    step = await _step(db, project_id, session_id, step_id)
    block = None
    if step.kind == "report":
        block = next(
            (
                b
                for b in (step.report or {}).get("blocks", [])
                if b.get("type") == "chart" and b.get("chart_id") == body.chart_id
            ),
            None,
        )
        chart, rows, cached = (
            (block.get("chart"), block.get("rows"), block.get("insight"))
            if block
            else (None, None, None)
        )
    else:
        chart, rows, cached = step.chart, step.rows, step.insight
    if not chart or rows is None or (step.kind == "answer" and body.chart_id is not None):
        raise APIError(422, "INSIGHT_UNAVAILABLE", "There is no chart to analyze.")
    if cached:
        return ok(cached)
    await service.require_sendable(db, project_id, step, "INSIGHT_UNAVAILABLE")
    if not request.app.state.settings.explorer_url:
        raise APIError(503, "FORMULATOR_OFF", "Data Formulator is not available on this server.")
    model = await formulator.model(db, request.app.state, project_id, principal.user.id)
    try:
        async with httpx.AsyncClient(
            timeout=request.app.state.settings.explorer_timeout_seconds,
            transport=getattr(request.app.state, "explorer_transport", None),
        ) as client:
            response = await client.post(
                f"{request.app.state.settings.explorer_url.rstrip('/')}/insight",
                json={
                    "chart": chart,
                    "rows": rows,
                    "gateway_base": model.base_url,
                    "lease": model.api_key,
                    "model": model.model,
                },
            )
        answer = response.json()
        result = answer if response.is_success else answer["detail"]
        await formulator.book(request.app.state, model, result.get("usage"))
        if not response.is_success:
            raise APIError(422, "INSIGHT_UNAVAILABLE", "Chart insight is unavailable.")
        if not isinstance(result.get("title"), str) or not isinstance(
            result.get("takeaways"), list
        ):
            raise ValueError("invalid insight")
        result = {
            "title": result["title"].replace(model.api_key, "[key]"),
            "takeaways": [str(v).replace(model.api_key, "[key]") for v in result["takeaways"]],
        }
    except (httpx.HTTPError, ValueError, TypeError, KeyError, AttributeError):
        raise APIError(422, "INSIGHT_UNAVAILABLE", "Chart insight is unavailable.") from None
    if block is not None:
        report = dict(step.report)
        report["blocks"] = [
            {**b, "insight": result}
            if b.get("type") == "chart" and b.get("chart_id") == body.chart_id
            else b
            for b in report["blocks"]
        ]
        step.report = report
    else:
        step.insight = result
    await db.commit()
    return ok(result)
