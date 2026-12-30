"""The routes of the exploration threads of a data Workspace (see ``threads``): create, list,
read, rename and delete a thread, and ask a question in it, new or as a follow-up on a step.
The model's key and Data Formulator's dialog never leave. A person outside the project gets the
same refusal as on the other routes of the project."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.core.responses import ApiResponse, ok
from management.core.sessions import Principal, require_active_csrf, require_active_principal
from management.datasets.personal_columns import NOT_SENT_AGAIN, read_with
from management.datasets.pseudonyms import told, workspace_read
from management.db.session import get_db
from management.workspace.data import formulator, names, threads
from management.workspace.data.lifecycle import opening
from management.workspace.data.routes import _data_workspace, _run
from management.workspace.record import study_writes
from management.workspace.run_scope import data_floor, expected_data_floor, requested_run
from management.workspace.runs import open_run

#: Mounted under the Workspace router's ``/projects``.
router = APIRouter(
    prefix="/{project_id}/workspaces/{workspace_id}/data/threads",
    tags=["workspace data threads"],
)


class ThreadCreate(BaseModel):
    title: str | None = Field(default=None, max_length=200)


class ThreadRename(BaseModel):
    title: str = Field(min_length=1, max_length=200)


class ThreadAsk(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    parent_step_id: UUID | None = None


@router.get("", response_model=ApiResponse[list[dict[str, Any]]])
async def list_threads(
    project_id: UUID,
    workspace_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[dict[str, Any]]]:
    """The threads of the Workspace, newest first."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=False)
    return ok(await threads.threads(db, workspace.id))


@router.post("", status_code=201, response_model=ApiResponse[dict[str, Any]])
async def create_thread(
    project_id: UUID,
    workspace_id: UUID,
    body: ThreadCreate,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """A new thread; its title is "Thread N" when none is given."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    async with study_writes(request.app.state, workspace.id) as writes:
        thread = await threads.create(writes, workspace.id, body.title, principal.user.id)
        item = await threads.item_of(writes, thread)
    return ok(item)


@router.get("/{thread_id}", response_model=ApiResponse[dict[str, Any]])
async def read_thread(
    project_id: UUID,
    workspace_id: UUID,
    thread_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """The thread and its steps, oldest first."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=False)
    thread = await threads.thread_of(db, workspace.id, thread_id)
    return ok(
        {
            "thread": await threads.item_of(db, thread),
            "steps": [threads.step_item(s) for s in await threads.steps(db, thread.id)],
        }
    )


@router.patch("/{thread_id}", response_model=ApiResponse[dict[str, Any]])
async def rename_thread(
    project_id: UUID,
    workspace_id: UUID,
    thread_id: UUID,
    body: ThreadRename,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    title = body.title.strip()
    if not title:
        raise APIError(422, "VALIDATION_ERROR", "A title is required")
    await db.commit()
    async with study_writes(request.app.state, workspace.id) as writes:
        thread = await threads.thread_of(writes, workspace.id, thread_id)
        thread.title = title
        item = await threads.item_of(writes, thread)
    return ok(item)


@router.delete("/{thread_id}", status_code=204)
async def delete_thread(
    project_id: UUID,
    workspace_id: UUID,
    thread_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Response:
    """Remove the thread and its steps."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    async with study_writes(request.app.state, workspace.id) as writes:
        thread = await threads.thread_of(writes, workspace.id, thread_id)
        await threads.delete_thread(writes, thread)
    return Response(status_code=204)


@router.post("/{thread_id}/ask", status_code=201, response_model=ApiResponse[dict[str, Any]])
async def ask_in_thread(
    project_id: UUID,
    workspace_id: UUID,
    thread_id: UUID,
    body: ThreadAsk,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Ask Data Formulator in the thread; with ``parent_step_id`` the question follows up on that
    step's answer. The Workspace's table is read again under the seal's rules (a Look after the
    seal). A failed or timed-out call is a stored step with status "error". 409 DATA_REFUSED or
    NOT_SEALED when the table is not readable yet; 503 FORMULATOR_OFF."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    thread = await threads.thread_of(db, workspace.id, thread_id)
    parent = None
    if body.parent_step_id is not None:
        parent = await threads.parent_of(db, thread, body.parent_step_id)
    unsealed = await opening(db, workspace) is not None
    floor = await data_floor(db, workspace.id)
    current = await open_run(db, workspace.id)
    run_id = current.id if current else ""
    await db.commit()
    existing = requested_run.get()
    run_token = requested_run.set(
        existing if existing and existing[0] == workspace.id
        else (workspace.id, run_id)
    )
    existing_floor = expected_data_floor.get()
    floor_token = expected_data_floor.set(
        existing_floor if existing_floor and existing_floor[0] == workspace.id
        else (workspace.id, floor)
    )
    try:
        if not request.app.state.settings.explorer_url:
            raise APIError(503, "FORMULATOR_OFF", "Data Formulator is not available here.")
        model = await formulator.model(db, request.app.state, project_id, principal.user.id)
        await names.read(request.app.state, project_id, principal.user.id, workspace=workspace)
        read, personal, version_id = await _run(
            request, workspace, principal,
            lambda r: (
                formulator.table(r, allow_unsealed=unsealed, without=r.personal),
                r.personal, r.opened_from,
            ),
            expected_floor=floor,
        )  # fmt: skip
        read = await workspace_read(db, project_id, version_id, read)
        again = parent is not None and personal.may_go_again(parent.table_columns)
        before = (parent.dialog, parent.rows or []) if again else None
        answer = await formulator.ask(
            request.app.state, model, read, told(body.question, list(read.personal)), before
        )
        if parent is not None and not again:
            said = (NOT_SENT_AGAIN, answer.get("message"))
            answer["message"] = " ".join(m for m in said if m)
        columns = read_with(read.columns, parent.table_columns) if again else read.columns
        async with study_writes(request.app.state, workspace.id) as writes:
            if await data_floor(writes, workspace.id) != floor:
                raise APIError(
                    409, "DATA_RUN_CHANGED", "The data run changed while this work was running"
                )
            thread = await threads.thread_of(writes, workspace.id, thread_id)
            parent = (
                await threads.parent_of(writes, thread, body.parent_step_id)
                if body.parent_step_id else None
            )
            step = threads.keep(
                thread, answer, body.question, parent, principal.user.id, columns
            )
            writes.add(step)
            await writes.flush()
            item = threads.step_item(step)
        return ok(item)
    finally:
        expected_data_floor.reset(floor_token)
        requested_run.reset(run_token)
