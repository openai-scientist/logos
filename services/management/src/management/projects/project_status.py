from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.datasets.models import Dataset, DatasetVersion
from management.projects.models import Project
from management.workspace import pending


async def derive_project_status(db: AsyncSession, project: Project) -> str:
    """Where the project stands: something waits for a Project Manager's decision, else research
    is under way or has given a result, else it has data, else nothing yet."""
    await db.flush()
    ids = [project.id]
    for status, waiting in (
        ("needs_review", pending.links(ids, ["submitted"])),
        ("needs_review", pending.designs(ids, ["proposed"])),
        ("researching", pending.stage_runs(ids)),
        ("researching", pending.stage_runs(ids, completed=True)),
    ):
        if (await db.execute(waiting.limit(1))).first() is not None:
            return status
    has_data = await db.scalar(
        select(DatasetVersion.id)
        .join(Dataset, Dataset.id == DatasetVersion.dataset_id)
        .where(Dataset.project_id == project.id)
        .limit(1)
    )
    return "data_ready" if has_data else "draft"


async def refresh_project_status(db: AsyncSession, project: Project) -> None:
    """Recompute the status after a dataset, a Run or a request for approval changed.

    ``completed`` is set by a Project Manager and stays until they reopen the project.
    """
    if project.status == "completed":
        return
    status = await derive_project_status(db, project)
    if project.status != status:
        project.status = status
