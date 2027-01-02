"""Select live work or an explicitly requested read-only studio snapshot."""

from contextlib import contextmanager
from contextvars import ContextVar
from uuid import UUID

from sqlalchemy import event, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session, with_loader_criteria

from management.access.service import manages
from management.core.errors import APIError
from management.workspace.models import (
    AgentSession,
    StudyRecord,
    Workspace,
    WorkspaceExplorationThread,
)

requested_run: ContextVar[tuple[UUID, str] | None] = ContextVar(
    "requested_workspace_run", default=None
)
expected_data_floor: ContextVar[tuple[UUID, int] | None] = ContextVar(
    "expected_data_floor", default=None
)
studio_read: ContextVar[tuple[UUID, str] | None] = ContextVar("studio_read", default=None)
#: A read of the records made outside any Run, asked for while Runs may be open.
outside_read: ContextVar[UUID | None] = ContextVar("outside_read", default=None)
#: A question to the tutor about a finished Run: its turn is kept under that Run, and changes
#: nothing of the research (the tutor has no tool that writes).
asking_after: ContextVar[tuple[UUID, str] | None] = ContextVar("asking_after", default=None)


def run_key(workspace_id: UUID) -> tuple[UUID, str | None]:
    """The work of one Workspace a process holds, apart for each Run open in it."""
    scope = requested_run.get()
    return workspace_id, scope[1] if scope and scope[0] == workspace_id else None


@contextmanager
def in_run(workspace_id: UUID, run_id: str | None):
    """Read and write as the Run ``run_id`` of the Workspace; None: outside any Run, where what
    comes from another Workspace, and what a model already cost, is recorded."""
    token = requested_run.set((workspace_id, run_id) if run_id else None)
    try:
        yield
    finally:
        requested_run.reset(token)


async def finished_run(db: AsyncSession, workspace_id: UUID, run_id: str) -> bool:
    return (
        await db.scalar(
            select(StudyRecord.id)
            .where(
                StudyRecord.workspace_id == workspace_id,
                StudyRecord.object_kind == "workspace.run",
                StudyRecord.object_id == run_id,
                StudyRecord.kind == "run.finished",
            )
            .execution_options(include_all_runs=True)
        )
        is not None
    )


async def ensure_runs_it(
    db: AsyncSession, workspace: Workspace, run_id: str, user_id: UUID, membership
) -> None:
    """Only who started a Run and the Project Managers decide in it and end it; every member
    reads it. A design has its own rule (its designer and the member it is assigned to), and an
    Explore conversation belongs to the project."""
    if workspace.kind not in ("data", "question", "execution") or manages(membership):
        return
    starter = await db.scalar(
        select(StudyRecord.actor_user_id)
        .where(
            StudyRecord.workspace_id == workspace.id,
            StudyRecord.object_kind == "workspace.run",
            StudyRecord.object_id == run_id,
            StudyRecord.kind == "run.started",
        )
        .execution_options(include_all_runs=True)
    )
    if starter is not None and starter != user_id:
        raise APIError(
            403,
            "RUN_NOT_YOURS",
            "Only the member who started this run or a Project Manager can answer in it",
            reason="NOT_YOUR_RUN",
        )


async def _select_start(
    db: AsyncSession, workspace_id: UUID, *, for_write: bool = False
) -> StudyRecord | None:
    requested = requested_run.get()
    explicit = requested[1] if requested and requested[0] == workspace_id else None
    if explicit == "" and not for_write and outside_read.get() == workspace_id:
        return None
    reading = studio_read.get() == requested and (not for_write or asking_after.get() == requested)
    if explicit and reading:
        start = await db.scalar(
            select(StudyRecord)
            .execution_options(include_all_runs=True)
            .where(
                StudyRecord.workspace_id == workspace_id,
                StudyRecord.object_kind == "workspace.run",
                StudyRecord.object_id == explicit,
                StudyRecord.kind == "run.started",
            )
        )
        if start is None:
            raise APIError(
                409, "RUN_MISMATCH", "The requested Run does not belong to this Workspace"
            )
        return start
    rows = await db.scalars(
        select(StudyRecord)
        .where(
            StudyRecord.workspace_id == workspace_id,
            StudyRecord.kind.in_(("run.started", "run.finished")),
            StudyRecord.object_kind == "workspace.run",
        )
        .order_by(StudyRecord.seq)
        .execution_options(include_all_runs=True)
    )
    starts: dict[str, StudyRecord] = {}
    for row in rows:
        if row.kind == "run.started":
            starts[str(row.object_id)] = row
        else:
            starts.pop(str(row.object_id), None)
    if explicit is not None:
        if not explicit and not starts:
            return None
        if explicit not in starts:
            raise APIError(409, "RUN_MISMATCH", "The requested Run is not active in this Workspace")
        return starts[explicit]
    if len(starts) > 1:
        raise APIError(409, "RUN_ID_REQUIRED", "Select an active Run")
    return next(iter(starts.values()), None)


async def selected_run_id(db: AsyncSession, workspace_id: UUID) -> str | None:
    start = await _select_start(db, workspace_id)
    return str(start.object_id) if start is not None else None


async def data_floor(db: AsyncSession, workspace_id: UUID) -> int:
    start = await _select_start(db, workspace_id)
    if start is None:
        return 0
    data = (start.payload or {}).get("data") or {}
    return start.seq if (data.get("plan") or {}).get("fresh_data") is True else 0


async def guard_write(db: AsyncSession, workspace_id: UUID | None) -> None:
    if workspace_id is None:
        return
    requested = requested_run.get()
    if requested is None or requested[0] != workspace_id:
        return
    await db.scalar(select(Workspace.id).where(Workspace.id == workspace_id).with_for_update())
    await _select_start(db, workspace_id, for_write=True)
    floor = expected_data_floor.get()
    if (
        floor is not None
        and floor[0] == workspace_id
        and await data_floor(db, workspace_id) != floor[1]
    ):
        raise APIError(409, "RUN_MISMATCH", "The requested Run has changed")


@event.listens_for(Session, "do_orm_execute")
def _scope_records(state) -> None:
    requested = requested_run.get()
    if not state.is_select or requested is None or state.execution_options.get("include_all_runs"):
        return
    workspace_id, run_id = requested
    if run_id:

        def predicate(row):
            return or_(row.workspace_id != workspace_id, row.run_id == run_id)
    else:

        def predicate(row):
            return or_(row.workspace_id != workspace_id, row.run_id.is_(None))

    state.statement = state.statement.options(
        with_loader_criteria(StudyRecord, predicate, include_aliases=True)
    )


@event.listens_for(Session, "before_flush")
def _attribute_new_rows(session, _flush_context, _instances) -> None:
    requested = requested_run.get()
    if requested is None:
        return
    workspace_id, run_id = requested
    for row in session.new:
        if isinstance(row, (StudyRecord, AgentSession, WorkspaceExplorationThread)):
            if row.workspace_id == workspace_id and row.run_id is None:
                row.run_id = run_id or None
