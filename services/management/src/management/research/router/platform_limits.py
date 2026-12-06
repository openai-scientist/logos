"""The Platform's limits a project's people may see, read only.

The Platform's settings are the admin's (`/admin/settings`). A project member sets a run budget
and a monthly limit without them, so a value above the Platform's ceiling was cut at admission
without the person having been told. This route says the ceilings and defaults in force, and
nothing else.
"""

from uuid import UUID

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import require_project_access
from management.core.responses import ApiResponse, ErrorResponse, ok
from management.core.sessions import Principal, require_active_principal
from management.db.session import get_db
from management.research.platform_settings import load_platform_settings, platform_version

router = APIRouter(prefix="/projects/{project_id}/platform-limits", tags=["platform-limits"])


class PlatformLimits(BaseModel):
    """What a project's runs are held to, in tokens (input + output)."""

    version: int = Field(
        description="The Platform settings version in force; 0 while the Platform runs on its "
        "defaults."
    )
    run_default_token_budget: int = Field(
        description="The budget a new run starts with when it names none."
    )
    run_max_token_budget: int = Field(
        description="The most a run may have; a project setting above it is cut to it at admission."
    )
    max_active_runs_per_user: int = Field(
        description="Runs in progress (not finished or stopped) one user may have at once."
    )
    user_monthly_token_limit: int = Field(
        description="Tokens one user's runs may use in a calendar month (UTC), over all projects."
    )


@router.get(
    "",
    response_model=ApiResponse[PlatformLimits],
    summary="The Platform's limits that apply to this project's runs",
    description=(
        "For any member of the project. Only the run budget, the active-run limit and the "
        "monthly limit of one user: the Platform's own totals and its operating settings stay "
        "with the Platform Admin. A non-member gets 404."
    ),
    responses={
        404: {"model": ErrorResponse, "description": "The project does not exist or is not yours"}
    },
)
async def read_platform_limits(
    project_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[PlatformLimits]:
    await require_project_access(db, principal, project_id)
    platform = await load_platform_settings(db)
    return ok(
        PlatformLimits(
            version=await platform_version(db),
            run_default_token_budget=platform.run_default_token_budget,
            run_max_token_budget=platform.run_max_token_budget,
            max_active_runs_per_user=platform.max_active_runs_per_user,
            user_monthly_token_limit=platform.user_monthly_token_limit,
        ),
        "Platform limits loaded",
    )
