from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.datasets.models import Dataset, DatasetVersion
from management.projects.models import Project


async def derive_project_status(db: AsyncSession, project: Project) -> str:
    """Research progress as the project's datasets show it."""
    await db.flush()
    has_data = await db.scalar(
        select(DatasetVersion.id)
        .join(Dataset, Dataset.id == DatasetVersion.dataset_id)
        .where(Dataset.project_id == project.id)
        .limit(1)
    )
    return "data_ready" if has_data else "draft"


async def refresh_project_status(db: AsyncSession, project: Project) -> None:
    """Recompute the status after a dataset change.

    ``completed`` is set by a Project Manager and stays until they reopen the project.
    """
    if project.status == "completed":
        return
    status = await derive_project_status(db, project)
    if project.status != status:
        project.status = status
