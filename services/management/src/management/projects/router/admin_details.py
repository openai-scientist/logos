"""What a Platform Admin sees of one project: who runs it, how big it is and what it uses.

Counts and dates only. The names of its members, datasets and runs, and anything they hold,
stay with the project."""

from datetime import datetime
from uuid import UUID

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import get_project, require_platform_admin
from management.core.responses import ApiResponse, ErrorResponse, ok
from management.core.sessions import Principal
from management.core.urls import api_prefix, avatar_url
from management.datasets.models import Dataset, DatasetVersion
from management.db.session import get_db
from management.identity.models import User, UserStatus
from management.identity.service import display_name_or_local_part
from management.projects.models import ProjectFile, ProjectMembership
from management.projects.schemas.spending import TokenAllowance
from management.projects.spending_service import read_allowance
from management.workspace.models import StudyRecord, Workspace

router = APIRouter(prefix="/admin/projects", tags=["projects"])


class ProjectOwner(BaseModel):
    user_id: str
    display_name: str
    email: str
    avatar_url: str | None
    active: bool = Field(description="False when the account is suspended or was deleted")


class AdminProjectDetails(BaseModel):
    project_id: str
    project_name: str
    status: str = Field(description="`archived`, else how far the research is")
    created_at: datetime
    last_activity_at: datetime | None = Field(description="The last step of any stage")
    owner: ProjectOwner
    managers: int
    researchers: int
    invited: int
    datasets: int
    runs: int
    storage_bytes: int = Field(description="Uploaded datasets and documents")
    tokens: TokenAllowance


@router.get(
    "/{project_id}",
    response_model=ApiResponse[AdminProjectDetails],
    summary="How one project is run",
    description="Platform Admin only. Never the project's research, also not a title of it.",
    responses={404: {"model": ErrorResponse, "description": "No such project"}},
)
async def read_project_details(
    project_id: UUID,
    _: Principal = Depends(require_platform_admin),
    db: AsyncSession = Depends(get_db, scope="function"),
    prefix: str = Depends(api_prefix),
) -> ApiResponse[AdminProjectDetails]:
    project = await get_project(db, project_id)
    owner = await db.get(User, project.owner_user_id)
    people: dict[str, int] = {}
    for status, role, count in await db.execute(
        select(ProjectMembership.status, ProjectMembership.role_code, func.count())
        .where(
            ProjectMembership.project_id == project_id,
            ProjectMembership.status.in_(("active", "invited")),
        )
        .group_by(ProjectMembership.status, ProjectMembership.role_code)
    ):
        key = "invited" if status == "invited" else role
        people[key] = people.get(key, 0) + count

    async def total(query) -> int:
        return int(await db.scalar(query) or 0)

    dataset_bytes = await total(
        select(func.sum(DatasetVersion.size_bytes))
        .join(Dataset, Dataset.id == DatasetVersion.dataset_id)
        .where(Dataset.project_id == project_id)
    )
    file_bytes = await total(
        select(func.sum(ProjectFile.size_bytes)).where(ProjectFile.project_id == project_id)
    )
    in_project = select(Workspace.id).where(Workspace.project_id == project_id)
    steps = StudyRecord.workspace_id.in_(in_project)
    last = await db.scalar(
        select(func.max(StudyRecord.created_at))
        .where(steps)
        .execution_options(include_all_runs=True)
    )
    runs = await total(
        select(func.count())
        .select_from(StudyRecord)
        .where(steps, StudyRecord.kind == "run.started")
        .execution_options(include_all_runs=True)
    )
    return ok(
        AdminProjectDetails(
            project_id=str(project.id),
            project_name=project.name,
            status="archived" if project.archived_at is not None else project.status,
            created_at=project.created_at,
            last_activity_at=last,
            owner=ProjectOwner(
                user_id=str(owner.id),
                display_name=display_name_or_local_part(owner.display_name, owner.email),
                email=owner.email,
                avatar_url=avatar_url(prefix, owner.id, owner.avatar_storage_key),
                active=owner.status == UserStatus.ACTIVE,
            ),
            managers=people.get("project_manager", 0),
            researchers=people.get("researcher", 0) + people.get("reviewer", 0),
            invited=people.get("invited", 0),
            datasets=await total(
                select(func.count()).select_from(Dataset).where(Dataset.project_id == project_id)
            ),
            runs=runs,
            storage_bytes=dataset_bytes + file_bytes,
            tokens=await read_allowance(db, project_id),
        )
    )
