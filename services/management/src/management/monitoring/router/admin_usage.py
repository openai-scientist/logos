from datetime import datetime

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import require_platform_admin
from management.core.errors import APIError
from management.core.responses import ApiResponse, paginated
from management.core.search import SearchTerm, matches
from management.core.sessions import Principal
from management.core.urls import api_prefix, avatar_url
from management.db.session import get_db
from management.identity.models import User
from management.identity.service import display_name_or_local_part
from management.projects.models import Project, ProjectMembership
from management.projects.token_ceiling import default_ceiling
from management.research.models import CostEntry

router = APIRouter(prefix="/admin/usage", tags=["usage"])


class ProjectManagerRef(BaseModel):
    user_id: str
    display_name: str = Field(description="The given name, or the part of the email before the @.")
    avatar_url: str | None = Field(
        description="Where the avatar is served; null when the person has none."
    )


class ProjectUsageItem(BaseModel):
    project_id: str
    project_name: str
    archived: bool
    tokens_used: int = Field(description="Model tokens (input + output) the project has used.")
    token_ceiling: int = Field(description="The most tokens it may use in a month.")
    own_token_ceiling: int | None = Field(
        description="Its own ceiling; null while the Platform's default applies."
    )
    last_used_at: datetime | None
    managers: list[ProjectManagerRef] = Field(
        description=(
            "The project's active Project Managers, the owner first and then by name. "
            "Who runs the project is operational metadata; no other member or role is listed."
        )
    )


@router.get(
    "/projects",
    response_model=ApiResponse[list[ProjectUsageItem]],
    summary="Tokens per project",
    description=(
        "Platform Admin only. Projects with the most tokens used come first. `q` finds "
        "projects by name. `from` and `to` "
        "limit which usage is counted by the time it was recorded; projects with none in the "
        "range are still listed, with zeros."
    ),
)
async def project_usage(
    from_time: datetime | None = Query(
        default=None, alias="from", description="Inclusive, ISO-8601 with a timezone offset"
    ),
    to_time: datetime | None = Query(
        default=None, alias="to", description="Inclusive, ISO-8601 with a timezone offset"
    ),
    q: SearchTerm = None,
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    prefix: str = Depends(api_prefix),
    _: Principal = Depends(require_platform_admin),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[ProjectUsageItem]]:
    if any(value is not None and value.utcoffset() is None for value in (from_time, to_time)):
        raise APIError(422, "TIMEZONE_REQUIRED", "Time filters must include a timezone")
    if from_time is not None and to_time is not None and from_time > to_time:
        raise APIError(422, "INVALID_TIME_RANGE", "The 'from' filter must not be after 'to'")
    in_range = []
    if from_time is not None:
        in_range.append(CostEntry.occurred_at >= from_time)
    if to_time is not None:
        in_range.append(CostEntry.occurred_at <= to_time)

    totals = (
        select(
            CostEntry.project_id.label("project_id"),
            func.sum(CostEntry.input_tokens + CostEntry.output_tokens).label("tokens_used"),
            func.max(CostEntry.occurred_at).label("last_used_at"),
        )
        .where(*in_range)
        .group_by(CostEntry.project_id)
        .subquery()
    )
    named = [matches(q, Project.name)] if q else []
    total = int(await db.scalar(select(func.count()).select_from(Project).where(*named)) or 0)
    rows = (
        await db.execute(
            select(Project, totals)
            .outerjoin(totals, totals.c.project_id == Project.id)
            .where(*named)
            .order_by(func.coalesce(totals.c.tokens_used, 0).desc(), Project.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
    ).all()
    project_ids = [row[0].id for row in rows]
    managers: dict[str, list[ProjectManagerRef]] = {}
    if project_ids:
        owners = {row[0].id: row[0].owner_user_id for row in rows}
        people = await db.execute(
            select(ProjectMembership.project_id, User)
            .join(User, User.id == ProjectMembership.user_id)
            .where(
                ProjectMembership.project_id.in_(project_ids),
                ProjectMembership.status == "active",
                ProjectMembership.role_code == "project_manager",
            )
        )
        found: dict[str, list[tuple[bool, str, ProjectManagerRef]]] = {}
        for project_id, user in people:
            name = display_name_or_local_part(user.display_name, user.email)
            ref = ProjectManagerRef(
                user_id=str(user.id),
                display_name=name,
                avatar_url=avatar_url(prefix, user.id, user.avatar_storage_key),
            )
            found.setdefault(str(project_id), []).append(
                (user.id != owners[project_id], name.casefold(), ref)
            )
        for project_id, items in found.items():
            managers[project_id] = [ref for _, _, ref in sorted(items, key=lambda i: i[:2])]
    ceiling = await default_ceiling(db)
    return paginated(
        [
            ProjectUsageItem(
                project_id=str(project.id),
                project_name=project.name,
                archived=project.archived_at is not None,
                tokens_used=int(tokens_used or 0),
                token_ceiling=project.token_ceiling or ceiling,
                own_token_ceiling=project.token_ceiling,
                last_used_at=last_used_at,
                managers=managers.get(str(project.id), []),
            )
            for project, _project_id, tokens_used, last_used_at in rows
        ],
        total=total,
        limit=limit,
        offset=offset,
    )
