"""How many runs each stage has and how they stand. Counts only, never what a run found."""

from collections import Counter
from collections.abc import Collection
from typing import NamedTuple
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.projects.models import Project
from management.workspace.models import AgentSession, StudyRecord, Workspace
from management.workspace.runs import FINISHED, RUN, STARTED


class StageRuns(NamedTuple):
    project_id: UUID
    #: The stage's Workspace kind: ``data``, ``question``, ``design`` or ``execution``.
    kind: str
    #: ``completed``, ``working`` (an agent is at it), ``open`` or ``ended`` (stopped, failed or
    #: abandoned).
    state: str


async def count_stage_runs(
    db: AsyncSession, project_ids: Collection[UUID] | None = None
) -> Counter[StageRuns]:
    """The runs of ``project_ids``, or of every project that is not archived."""
    of_projects = (
        Project.archived_at.is_(None) if project_ids is None else Project.id.in_(project_ids)
    )
    records = await db.execute(
        select(
            Workspace.project_id,
            Workspace.kind,
            StudyRecord.object_id,
            StudyRecord.kind,
            StudyRecord.status,
        )
        .join(Workspace, Workspace.id == StudyRecord.workspace_id)
        .join(Project, Project.id == Workspace.project_id)
        .where(
            StudyRecord.object_kind == RUN, StudyRecord.kind.in_((STARTED, FINISHED)), of_projects
        )
        .execution_options(include_all_runs=True)
    )
    working = set(
        await db.scalars(
            select(AgentSession.run_id).where(
                AgentSession.status == "running", AgentSession.run_id.is_not(None)
            )
        )
    )
    stage: dict[str, tuple[UUID, str]] = {}
    ended: dict[str, str] = {}
    for project_id, kind, run_id, event, status in records:
        if event == STARTED:
            stage[str(run_id)] = (project_id, kind)
        else:
            ended[str(run_id)] = "completed" if status == "completed" else "ended"
    return Counter(
        StageRuns(
            project_id, kind, ended.get(run_id) or ("working" if run_id in working else "open")
        )
        for run_id, (project_id, kind) in stage.items()
    )
