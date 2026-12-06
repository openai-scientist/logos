"""The project activity feed for the Workspace screen."""

import csv
import io
from collections.abc import Iterator
from datetime import UTC, datetime
from uuid import UUID

from fastapi import APIRouter, Depends, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import require_project_access
from management.audit.service import record_audit
from management.core.errors import APIError
from management.core.responses import ApiResponse, ErrorResponse, ok, paginated
from management.core.sessions import Principal, require_active_principal
from management.core.urls import api_prefix
from management.db.session import get_db
from management.projects.activity import activity_catalog, list_activity
from management.projects.schemas.activity import ActivityCategory, ActivityItem

router = APIRouter(prefix="/projects", tags=["project-activity"])

EXPORT_LIMIT = 10_000
PAGE = 100
CSV_COLUMNS = ("Time (UTC)", "Person", "Action", "Summary", "Category", "Resource type", "Resource")

ACTIVITY_ERRORS = {
    403: {
        "model": ErrorResponse,
        "description": "Project Manager or Researcher role is required",
    },
    404: {"model": ErrorResponse, "description": "The project does not exist or is not yours"},
    422: {
        "model": ErrorResponse,
        "description": "TIMEZONE_REQUIRED or INVALID_TIME_RANGE for the time filters",
    },
}


class ActivityAction(BaseModel):
    action: str
    summary: str
    category: ActivityCategory


def _check_range(from_time: datetime | None, to_time: datetime | None) -> None:
    if any(value is not None and value.utcoffset() is None for value in (from_time, to_time)):
        raise APIError(422, "TIMEZONE_REQUIRED", "Activity time filters must include a timezone")
    if from_time is not None and to_time is not None and from_time >= to_time:
        raise APIError(422, "INVALID_TIME_RANGE", "The 'from' filter must be before 'to'")


@router.get(
    "/{project_id}/activity",
    response_model=ApiResponse[list[ActivityItem]],
    summary="Project activity",
    description=(
        "Newest first. For the Project Manager, Researchers and Platform Admins, "
        "also on archived projects. "
        "Covers the actions listed in the handoff; events from before an action was recorded "
        "are not shown, so an empty page does not mean nothing ever happened. "
        "Filter by `category`, by `action` (a code from `/activity/actions`), by the person who "
        "did it (`actor`) and by time."
    ),
    responses=ACTIVITY_ERRORS,
)
async def read_activity(
    project_id: UUID,
    category: ActivityCategory | None = None,
    action: str | None = Query(default=None, max_length=80),
    actor: UUID | None = Query(default=None, description="The user who did it"),
    from_time: datetime | None = Query(
        default=None, alias="from", description="Inclusive lower bound, RFC 3339 with offset"
    ),
    to_time: datetime | None = Query(
        default=None, alias="to", description="Exclusive upper bound, RFC 3339 with offset"
    ),
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
    prefix: str = Depends(api_prefix),
) -> ApiResponse[list[ActivityItem]]:
    _check_range(from_time, to_time)
    project, _ = await require_project_access(db, principal, project_id, contribute=True)
    items, total = await list_activity(
        db,
        project_id=project.id,
        project_name=project.name,
        category=category,
        from_time=from_time,
        to_time=to_time,
        limit=limit,
        offset=offset,
        prefix=prefix,
        actor_user_id=actor,
        action=action,
    )
    return paginated(items, total=total, limit=limit, offset=offset)


@router.get(
    "/{project_id}/activity/actions",
    response_model=ApiResponse[list[ActivityAction]],
    summary="The actions the activity feed can show",
    description="For the action filter: each code with its plain-English summary and category.",
    responses=ACTIVITY_ERRORS,
)
async def read_activity_actions(
    project_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[ActivityAction]]:
    await require_project_access(db, principal, project_id, contribute=True)
    return ok([ActivityAction(**entry) for entry in activity_catalog()])


def _safe(value: str) -> str:
    """A spreadsheet runs a cell that starts like a formula; a leading quote keeps it text."""
    return "'" + value if value[:1] in ("=", "+", "-", "@", "\t", "\r") else value


def _csv_rows(items: list[ActivityItem]) -> Iterator[str]:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(CSV_COLUMNS)
    yield buffer.getvalue()
    for item in items:
        buffer.seek(0)
        buffer.truncate()
        writer.writerow(
            [
                _safe(value)
                for value in (
                    item.created_at.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S"),
                    item.actor.display_name,
                    item.action,
                    item.summary,
                    item.category,
                    item.resource.type,
                    item.resource.display_name,
                )
            ]
        )
        yield buffer.getvalue()


@router.get(
    "/{project_id}/activity/export",
    summary="Export the project activity as CSV",
    description=(
        "The same filters and the same access as the feed, newest first, at most "
        f"{EXPORT_LIMIT} rows. Times are UTC. The export itself is recorded in the audit log."
    ),
    responses={200: {"content": {"text/csv": {}}}, **ACTIVITY_ERRORS},
)
async def export_activity(
    project_id: UUID,
    category: ActivityCategory | None = None,
    action: str | None = Query(default=None, max_length=80),
    actor: UUID | None = Query(default=None),
    from_time: datetime | None = Query(default=None, alias="from"),
    to_time: datetime | None = Query(default=None, alias="to"),
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
    prefix: str = Depends(api_prefix),
) -> StreamingResponse:
    _check_range(from_time, to_time)
    project, _ = await require_project_access(db, principal, project_id, contribute=True)
    items: list[ActivityItem] = []
    while len(items) < EXPORT_LIMIT:
        page, total = await list_activity(
            db,
            project_id=project.id,
            project_name=project.name,
            category=category,
            from_time=from_time,
            to_time=to_time,
            limit=PAGE,
            offset=len(items),
            prefix=prefix,
            actor_user_id=actor,
            action=action,
        )
        items.extend(page)
        if not page or len(items) >= total:
            break
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="project.activity_exported",
        resource_type="project",
        resource_id=project.id,
        project_id=project.id,
        details={"rows": len(items)},
    )
    await db.commit()
    stamp = datetime.now(UTC).strftime("%Y%m%d")
    return StreamingResponse(
        _csv_rows(items),
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="activity-{stamp}.csv"',
            "Cache-Control": "private, no-store",
        },
    )
