"""Exploration threads of a data Workspace: the questions asked of its table with Data
Formulator, kept as threads of steps (see ``formulator``). A step may follow up on a parent step
of the same thread; several steps may share a parent (branches). Data Formulator's dialog is
kept with the step to ask follow-ups and is never put in an item."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.workspace.models import (
    WorkspaceExplorationStep,
    WorkspaceExplorationThread,
)
from management.workspace.run_scope import selected_run_id

LABEL = "exploratory"


def step_item(step: WorkspaceExplorationStep) -> dict[str, Any]:
    return {
        "id": step.id,
        "thread_id": step.thread_id,
        "parent_step_id": step.parent_step_id,
        "question": step.question,
        "status": step.status,
        "message": step.message,
        "code": step.code,
        "rows": step.rows or [],
        # no column for it: rows held back leave row_count above zero with no row kept
        "rows_hidden": step.status == "ok" and not step.rows and (step.row_count or 0) > 0,
        "row_count": step.row_count,
        "columns": step.columns or [],
        "chart": step.chart,
        "refined_goal": step.refined_goal,
        "explanation": step.explanation,
        "part": step.part,
        "rows_read": step.rows_read,
        "with_outcome": step.with_outcome,
        "label": LABEL if step.with_outcome else None,
        "df_version": step.df_version,
        "created_at": step.created_at,
        "created_by": step.created_by,
    }


def thread_item(
    thread: WorkspaceExplorationThread, step_count: int, last_step_at: datetime | None
) -> dict[str, Any]:
    return {
        "id": thread.id,
        "title": thread.title,
        "created_at": thread.created_at,
        "created_by": thread.created_by,
        "step_count": step_count,
        "last_step_at": last_step_at,
    }


async def _counts(db: AsyncSession, thread_ids: list[UUID]) -> dict[UUID, tuple[int, datetime]]:
    if not thread_ids:
        return {}
    rows = await db.execute(
        select(
            WorkspaceExplorationStep.thread_id,
            func.count(WorkspaceExplorationStep.id),
            func.max(WorkspaceExplorationStep.created_at),
        )
        .where(WorkspaceExplorationStep.thread_id.in_(thread_ids))
        .group_by(WorkspaceExplorationStep.thread_id)
    )
    return {thread_id: (n, last) for thread_id, n, last in rows}


async def threads(db: AsyncSession, workspace_id: UUID) -> list[dict[str, Any]]:
    run_id = await selected_run_id(db, workspace_id)
    query = select(WorkspaceExplorationThread).where(
        WorkspaceExplorationThread.workspace_id == workspace_id,
        WorkspaceExplorationThread.run_id == run_id,
    )
    found = (
        await db.scalars(
            query.order_by(
                WorkspaceExplorationThread.created_at.desc(), WorkspaceExplorationThread.id.desc()
            )
        )
    ).all()
    counts = await _counts(db, [t.id for t in found])
    return [thread_item(t, *counts.get(t.id, (0, None))) for t in found]


async def thread_of(db: AsyncSession, workspace_id: UUID, thread_id: UUID):
    thread = await db.get(WorkspaceExplorationThread, thread_id)
    run_id = await selected_run_id(db, workspace_id)
    if (
        thread is None
        or thread.workspace_id != workspace_id
        or thread.run_id != run_id
    ):
        raise APIError(404, "NOT_FOUND", "Thread was not found")
    return thread


async def item_of(db: AsyncSession, thread: WorkspaceExplorationThread) -> dict[str, Any]:
    n, last = (await _counts(db, [thread.id])).get(thread.id, (0, None))
    return thread_item(thread, n, last)


async def create(
    db: AsyncSession, workspace_id: UUID, title: str | None, by: UUID
) -> WorkspaceExplorationThread:
    title = (title or "").strip()
    if not title:
        have = await threads(db, workspace_id)
        title = f"Thread {len(have) + 1}"
    thread = WorkspaceExplorationThread(
        workspace_id=workspace_id, run_id=await selected_run_id(db, workspace_id),
        title=title, created_by=by,
    )
    db.add(thread)
    await db.flush()
    return thread


async def steps(db: AsyncSession, thread_id: UUID) -> list[WorkspaceExplorationStep]:
    return list(
        (
            await db.scalars(
                select(WorkspaceExplorationStep)
                .where(WorkspaceExplorationStep.thread_id == thread_id)
                .order_by(WorkspaceExplorationStep.created_at, WorkspaceExplorationStep.id)
            )
        ).all()
    )


async def delete_thread(db: AsyncSession, thread: WorkspaceExplorationThread) -> None:
    # explicit, so that it does not rest on the database enforcing the cascade
    await db.execute(
        delete(WorkspaceExplorationStep).where(WorkspaceExplorationStep.thread_id == thread.id)
    )
    await db.delete(thread)


async def parent_of(
    db: AsyncSession, thread: WorkspaceExplorationThread, step_id: UUID
) -> WorkspaceExplorationStep:
    parent = await db.get(WorkspaceExplorationStep, step_id)
    if parent is None or parent.thread_id != thread.id:
        raise APIError(404, "NOT_FOUND", "Step was not found in this thread")
    if parent.status != "ok" or not parent.dialog:
        raise APIError(
            409, "PARENT_NOT_ANSWERED", "A follow-up needs a parent step that was answered"
        )
    return parent


def keep(
    thread: WorkspaceExplorationThread,
    answer: dict[str, Any],
    question: str,
    parent: WorkspaceExplorationStep | None,
    by: UUID,
    table_columns: list[str] | None,
) -> WorkspaceExplorationStep:
    """The step for the explorer's answer (an error is a step too) over ``table_columns``."""
    ok = answer.get("status") == "ok"
    return WorkspaceExplorationStep(
        thread_id=thread.id,
        parent_step_id=parent.id if parent else None,
        question=question,
        status="ok" if ok else "error",
        message=str(answer.get("message") or "")[:300] or None,
        code=answer.get("code") if ok else None,
        rows=answer.get("rows") if ok else None,
        row_count=answer.get("row_count") if ok else None,
        columns=answer.get("columns") if ok else None,
        chart=answer.get("chart") if ok else None,
        refined_goal=answer.get("refined_goal") if ok else None,
        explanation=answer.get("explanation") if ok else None,
        table_columns=table_columns,
        part=answer["part"],
        rows_read=answer["rows_read"],
        with_outcome=answer["with_outcome"],
        df_version=answer.get("df_version") if ok else None,
        dialog=answer.get("dialog") if ok else None,
        created_by=by,
    )
