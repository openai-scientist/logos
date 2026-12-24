from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from management.datasets.models import Dataset, DatasetVersion
from management.projects.models import Project
from management.research.models import ResearchRun, active_run_filter
from management.workspace.models import StudyRecord, Workspace

#: The Workspaces whose Runs are the project's research; Explore is one member's own reading.
STAGE_KINDS = ("data", "question", "design", "execution")


async def _stage_run_open(db: AsyncSession, project_id: UUID) -> bool:
    """Whether a Run of a stage is open, whoever's and in whichever Workspace."""
    finished = aliased(StudyRecord)
    found = await db.scalar(
        select(StudyRecord.id)
        .join(Workspace, Workspace.id == StudyRecord.workspace_id)
        .where(
            StudyRecord.study_id == project_id,
            StudyRecord.kind == "run.started",
            Workspace.kind.in_(STAGE_KINDS),
            ~select(finished.id)
            .where(
                finished.workspace_id == StudyRecord.workspace_id,
                finished.object_id == StudyRecord.object_id,
                finished.kind == "run.finished",
            )
            .exists(),
        )
        .limit(1)
        .execution_options(include_all_runs=True)
    )
    return found is not None


async def derive_project_status(db: AsyncSession, project: Project) -> str:
    """Research progress as the project's datasets and runs show it."""
    await db.flush()
    active = await db.scalar(
        select(ResearchRun.status).where(ResearchRun.project_id == project.id, active_run_filter())
    )
    if active == "awaiting_review":
        return "needs_review"
    if active is not None or await _stage_run_open(db, project.id):
        return "researching"
    has_data = await db.scalar(
        select(DatasetVersion.id)
        .join(Dataset, Dataset.id == DatasetVersion.dataset_id)
        .where(Dataset.project_id == project.id)
        .limit(1)
    )
    return "data_ready" if has_data else "draft"


async def refresh_project_status(db: AsyncSession, project: Project) -> None:
    """Recompute the status after a dataset or run change.

    ``completed`` is set by a Project Manager and stays until they reopen the project.
    """
    if project.status == "completed":
        return
    status = await derive_project_status(db, project)
    if project.status != status:
        project.status = status
