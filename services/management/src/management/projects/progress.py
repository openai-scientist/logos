"""How far each project is and who works in it, for the page that lists them."""

from collections import defaultdict
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.urls import avatar_url
from management.identity.models import User, UserStatus
from management.identity.service import display_name_or_local_part
from management.projects.models import ProjectMembership
from management.projects.schemas.progress import ProjectPerson, ProjectProgress, StageProgress
from management.workspace.run_counts import StageRuns, count_stage_runs

STAGES = ("data", "question", "design", "execution")
#: The faces a project card has room for.
SHOWN_PEOPLE = 4


async def project_progress(db: AsyncSession, user_id: UUID, prefix: str) -> list[ProjectProgress]:
    """Every project ``user_id`` is an active member of."""
    project_ids = list(
        await db.scalars(
            select(ProjectMembership.project_id).where(
                ProjectMembership.user_id == user_id, ProjectMembership.status == "active"
            )
        )
    )
    if not project_ids:
        return []
    runs = await count_stage_runs(db, project_ids)
    rows = await db.execute(
        select(ProjectMembership.project_id, User)
        .join(User, User.id == ProjectMembership.user_id)
        .where(
            ProjectMembership.project_id.in_(project_ids),
            ProjectMembership.status == "active",
            User.status == UserStatus.ACTIVE,
        )
        .order_by(func.lower(func.coalesce(User.display_name, User.email)), User.id)
    )
    people: defaultdict[UUID, list[ProjectPerson]] = defaultdict(list)
    for project_id, user in rows:
        people[project_id].append(
            ProjectPerson(
                user_id=str(user.id),
                display_name=display_name_or_local_part(user.display_name, user.email),
                avatar_url=avatar_url(prefix, user.id, user.avatar_storage_key),
            )
        )
    return [
        ProjectProgress(
            project_id=str(project_id),
            stages=[
                StageProgress(
                    kind=kind,
                    completed=runs[StageRuns(project_id, kind, "completed")],
                    working=runs[StageRuns(project_id, kind, "working")],
                    open=runs[StageRuns(project_id, kind, "open")],
                    ended=runs[StageRuns(project_id, kind, "ended")],
                )
                for kind in STAGES
            ],
            people=people[project_id][:SHOWN_PEOPLE],
            people_count=len(people[project_id]),
        )
        for project_id in project_ids
    ]
