"""The questions a Project Manager gave a member to design: which designs each has, and whether
it still waits for one. Read across Runs, from the Study Record alone."""

from collections.abc import Collection
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.workspace.models import StudyRecord, Workspace
from management.workspace.pending import DESIGN

ASSIGNED = "design.assigned"
SUBMITTED = ("proposed", "approved", "committed")


@dataclass
class Work:
    """The designs of one question."""

    question: str | None = None
    #: the latest design of it whose Run is open
    design_id: str | None = None
    run_id: str | None = None
    #: the last step that put one of them before a Project Manager
    submitted_seq: int = 0

    def waits(self, assigned_seq: int) -> bool:
        return self.design_id is not None and self.submitted_seq < assigned_seq

    def view(self, assigned_seq: int) -> dict[str, Any]:
        return {
            "question": self.question,
            "design_id": self.design_id,
            "run_id": self.run_id,
            "open": self.waits(assigned_seq),
        }


async def designs_by_question(
    db: AsyncSession, workspace_ids: Collection[UUID]
) -> dict[tuple[UUID, str], Work]:
    """By Workspace and question key (``object_id:version``)."""
    question = StudyRecord.payload["data", "question"]
    rows = (
        await db.execute(
            select(
                StudyRecord.workspace_id,
                StudyRecord.object_id,
                StudyRecord.kind,
                StudyRecord.status,
                StudyRecord.run_id,
                StudyRecord.seq,
                question["object_id"].as_string().label("asked"),
                question["version"].as_integer().label("version"),
                question["text"].as_string().label("text"),
            )
            .where(
                StudyRecord.workspace_id.in_(workspace_ids),
                or_(StudyRecord.object_kind == DESIGN, StudyRecord.kind == "run.finished"),
            )
            .order_by(StudyRecord.seq)
            .execution_options(include_all_runs=True)
        )
    ).all()
    ended = {row.object_id for row in rows if row.kind == "run.finished"}
    works: dict[tuple[UUID, str], Work] = {}
    of_design: dict[str, Work] = {}
    for row in rows:
        if row.kind == "run.finished":
            continue
        if row.object_id not in of_design:
            if row.asked is None:
                continue
            work = works.setdefault((row.workspace_id, f"{row.asked}:{row.version}"), Work())
            of_design[row.object_id] = work
            work.question = row.text
            if row.run_id not in ended:
                work.design_id, work.run_id = row.object_id, row.run_id
        if row.status in SUBMITTED:
            of_design[row.object_id].submitted_seq = row.seq
    return works


async def open_work(
    db: AsyncSession, project_ids: Collection[UUID], user_id: UUID
) -> list[tuple[StudyRecord, Workspace, Work]]:
    """What the member was given to design and has not submitted yet."""
    rows = (
        await db.execute(
            select(StudyRecord, Workspace)
            .join(Workspace, Workspace.id == StudyRecord.workspace_id)
            .where(StudyRecord.study_id.in_(project_ids), StudyRecord.kind == ASSIGNED)
            .order_by(StudyRecord.seq)
            .execution_options(include_all_runs=True)
        )
    ).all()
    # a new assignment of a question replaces the last one
    latest = {(w.id, row.payload["question_key"]): (row, w) for row, w in rows}
    mine = {
        key: found
        for key, found in latest.items()
        if found[0].payload.get("assignee_user_id") == str(user_id)
    }
    if not mine:
        return []
    works = await designs_by_question(db, {workspace_id for workspace_id, _ in mine})
    return [
        (row, workspace, works[key])
        for key, (row, workspace) in mine.items()
        if key in works and works[key].waits(row.seq)
    ]
