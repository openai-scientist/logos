"""Search what the caller may read now: projects, datasets and runs.

The query reads the live tables, so nothing stale is found. Permission is part of the query, not
a filter after it: a project is searched only while the caller is an active member of it in their
own, active tenant, so an object out of reach is never in the results or in the total. A
Reviewer finds the project and the runs assigned to them, never its datasets. A dataset whose
classification was ever raised above `internal` is left out: its narrower access is checked
only where it lives. A hit names the object and its own title, never other content.
"""

from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel
from sqlalchemy import Select, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.run_scope import assigned_runs
from management.core.responses import ApiResponse, paginated
from management.core.roles import ProjectRole
from management.core.search import matches
from management.core.sessions import Principal, require_active_principal
from management.datasets.models import Dataset, DatasetClassification
from management.db.session import get_db
from management.identity.models import Tenant
from management.projects.models import Project, ProjectMembership
from management.research.models import ResearchRun

router = APIRouter(prefix="/search", tags=["search"])

Kind = Literal["project", "dataset", "run"]
NARROW_LEVELS = ("confidential", "restricted")


class SearchHit(BaseModel):
    kind: Kind
    id: str
    project_id: str
    #: The object's own name: the project or dataset name, the run's research question.
    title: str


def _member_projects(user_id: UUID, tenant_id: UUID, roles: set[str] | None = None):
    query = (
        select(ProjectMembership.project_id)
        .join(Project, Project.id == ProjectMembership.project_id)
        .where(
            ProjectMembership.user_id == user_id,
            ProjectMembership.status == "active",
            Project.tenant_id == tenant_id,
        )
    )
    if roles is not None:
        query = query.where(ProjectMembership.role_code.in_(roles))
    return query


def _queries(principal: Principal, q: str) -> list[tuple[Kind, Select]]:
    user_id, tenant_id = principal.user.id, principal.user.tenant_id
    members = _member_projects(user_id, tenant_id)
    readers = _member_projects(user_id, tenant_id, {ProjectRole.MANAGER, ProjectRole.RESEARCHER})
    reviewers = _member_projects(user_id, tenant_id, {ProjectRole.REVIEWER})
    problem = ResearchRun.research_case[("problem", "text")].as_string()
    narrow = select(DatasetClassification.dataset_id).where(
        DatasetClassification.level.in_(NARROW_LEVELS)
    )
    assigned = assigned_runs(user_id)
    return [
        (
            "project",
            select(Project.id, Project.id, Project.name)
            .where(Project.id.in_(members), matches(q, Project.name, Project.description))
            .order_by(Project.name, Project.id),
        ),
        (
            "dataset",
            select(Dataset.id, Dataset.project_id, Dataset.name)
            .where(
                Dataset.project_id.in_(readers),
                ~narrow.where(DatasetClassification.dataset_id == Dataset.id).exists(),
                matches(q, Dataset.name, Dataset.description),
            )
            .order_by(Dataset.name, Dataset.id),
        ),
        (
            "run",
            select(ResearchRun.id, ResearchRun.project_id, problem)
            .where(
                or_(
                    ResearchRun.project_id.in_(readers),
                    ResearchRun.project_id.in_(reviewers) & ResearchRun.id.in_(assigned),
                ),
                matches(q, problem),
            )
            .order_by(ResearchRun.created_at.desc(), ResearchRun.id),
        ),
    ]


@router.get("", response_model=ApiResponse[list[SearchHit]])
async def search(
    q: str = Query(min_length=3, max_length=120, description="Every word must appear."),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[SearchHit]]:
    """Projects first, then datasets, then runs; the total counts only what the caller may
    read. A suspended tenant finds nothing."""
    tenant_state = await db.scalar(
        select(Tenant.state).where(Tenant.id == principal.user.tenant_id)
    )
    queries = [] if tenant_state != "active" else _queries(principal, q)
    counts = [
        int(await db.scalar(select(func.count()).select_from(query.subquery())) or 0)
        for _, query in queries
    ]
    hits: list[SearchHit] = []
    skip, room = offset, limit
    for (kind, query), count in zip(queries, counts, strict=True):
        if room == 0:
            break
        if skip >= count:
            skip -= count
            continue
        rows = await db.execute(query.offset(skip).limit(room))
        for object_id, project_id, title in rows.all():
            hits.append(
                SearchHit(kind=kind, id=str(object_id), project_id=str(project_id), title=title)
            )
        room, skip = limit - len(hits), 0
    return paginated(hits, total=sum(counts), limit=limit, offset=offset)
