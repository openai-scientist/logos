"""Create the four project stage workspaces in the project's transaction."""

from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from management.workspace.models import Workspace
from management.workspace.record import append_record

STAGES = (
    ("data", "Dataset"),
    ("question", "Hypothesis"),
    ("design", "Experimental Design"),
    ("execution", "Execution"),
)


async def provision(db: AsyncSession, project_id: UUID, user_id: UUID) -> None:
    for kind, name in STAGES:
        row = Workspace(project_id=project_id, kind=kind, name=name, created_by=user_id)
        db.add(row)
        await db.flush()
        await append_record(
            db,
            row.id,
            kind="workspace.created",
            payload={"summary": f"Created Workspace {name} ({kind})."},
            actor_kind="user",
            actor_user_id=user_id,
        )
