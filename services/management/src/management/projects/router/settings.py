"""Project settings: one GET for every section, one PATCH per section, and the versions
they published: read, compare, roll back."""

from datetime import datetime
from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import ensure_writable_project, require_project_access
from management.core.responses import ApiResponse, ErrorResponse, ok
from management.core.roles import ProjectRole
from management.core.sessions import Principal, require_active_csrf, require_active_principal
from management.db.session import get_db
from management.projects import token_requests
from management.projects.schemas.settings import (
    AccessContext,
    AccessPermissions,
    InvitationDefaults,
    ProjectSettingsData,
    ProjectSettingsPatch,
)
from management.projects.service import _manage_project, project_access
from management.projects.settings_service import (
    compare_versions,
    get_snapshot,
    invite_ttl_hours,
    list_versions,
    patch_section,
    rollback,
    version_snapshot,
)

router = APIRouter(prefix="/projects", tags=["project-settings"])

SETTINGS_ERRORS = {
    403: {"model": ErrorResponse, "description": "Project Manager role is required"},
    404: {
        "model": ErrorResponse,
        "description": "The project does not exist or is not yours (NOT_FOUND), "
        "or the section does not exist (SETTINGS_SECTION_NOT_FOUND)",
    },
}


@router.get(
    "/{project_id}/access-context",
    response_model=ApiResponse[AccessContext],
    summary="What I may do in this project",
    description=(
        "For any member: permissions worked out from the session, the membership and the "
        "project's settings as they are now, plus invitation defaults when you may invite. "
        "These drive the UI only; every API checks again. Refresh after a settings change, a "
        "role change, a restore, or a 403."
    ),
    responses={404: SETTINGS_ERRORS[404]},
)
async def read_access_context(
    project_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[AccessContext]:
    rights = await project_access(db, principal, project_id)
    snapshot = await get_snapshot(db, project_id)
    writable = rights.project.archived_at is None
    invitation = None
    if rights.can_invite:
        access = rights.access
        invitation = InvitationDefaults(
            default_role="researcher",
            allowed_roles=([ProjectRole.MANAGER] if rights.can_manage else [])
            + [ProjectRole.RESEARCHER],
            allowed_domains=access["domains"],
            configured_expiry_days=access["expiry_days"],
            effective_ttl_hours=invite_ttl_hours(access, request.app.state.settings),
        )
    return ok(
        AccessContext(
            settings_version=snapshot.version,
            permissions=AccessPermissions(
                can_invite=writable and rights.can_invite,
                can_view_invite_candidates=writable and rights.can_invite,
                can_manage_members=writable and rights.can_manage,
                can_manage_settings=writable and rights.can_manage,
                can_read_raw_datasets=rights.can_read_raw_data,
            ),
            invitation=invitation,
        )
    )


@router.get(
    "/{project_id}/settings",
    response_model=ApiResponse[ProjectSettingsData],
    summary="Read project settings",
    description=(
        "Every section with defaults filled in; the Platform applies every field. How an agent "
        "works (model, literature, mode) is in the project's configuration."
    ),
    responses=SETTINGS_ERRORS,
)
async def read_project_settings(
    project_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[ProjectSettingsData]:
    await require_project_access(db, principal, project_id, manage=True)
    return ok(await get_snapshot(db, project_id), "Project settings loaded")


@router.patch(
    "/{project_id}/settings/{section}",
    response_model=ApiResponse[ProjectSettingsData],
    summary="Save one settings section",
    description=(
        "Send the `version` you read and only the fields to change. A stale version answers "
        "409 SETTINGS_VERSION_CONFLICT; an archived project answers 409 PROJECT_ARCHIVED; an "
        "invalid value answers 422 VALIDATION_ERROR naming the field."
    ),
    responses={
        **SETTINGS_ERRORS,
        409: {
            "model": ErrorResponse,
            "description": "SETTINGS_VERSION_CONFLICT or PROJECT_ARCHIVED",
        },
        422: {
            "model": ErrorResponse,
            "description": "VALIDATION_ERROR, EMPTY_UPDATE or SETTING_UNSUPPORTED",
        },
    },
)
async def update_project_settings(
    project_id: UUID,
    section: str,
    body: ProjectSettingsPatch,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[ProjectSettingsData]:
    project, _ = await _manage_project(db, principal, project_id)
    ensure_writable_project(project)
    before = (await get_snapshot(db, project_id)).sections["spending"]
    data = await patch_section(
        db,
        project_id=project_id,
        section=section,
        version=body.version,
        values=body.values,
        actor_user_id=principal.user.id,
        request_id=getattr(request.state, "request_id", None),
    )
    await token_requests.settle_raised(
        db,
        project_id,
        before,
        data.sections["spending"],
        by=principal.user.id,
        request_id=getattr(request.state, "request_id", None),
    )
    return ok(data, "Settings saved")


class SettingsVersionItem(BaseModel):
    version: int
    digest: str
    published_by_user_id: str | None
    created_at: datetime


class SettingsChange(BaseModel):
    section: str
    field: str
    #: Empty for a free-text field: a change is named, its values are not.
    from_value: Any = Field(alias="from", serialization_alias="from")
    to_value: Any = Field(alias="to", serialization_alias="to")


class RollbackIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int = Field(ge=0, description="The version the client read.")
    to_version: int = Field(ge=0, description="The version whose values to publish again.")


@router.get(
    "/{project_id}/settings/versions",
    response_model=ApiResponse[list[SettingsVersionItem]],
    summary="Every published version of the project's settings, newest first",
    responses=SETTINGS_ERRORS,
)
async def list_settings_versions(
    project_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[SettingsVersionItem]]:
    await require_project_access(db, principal, project_id, manage=True)
    return ok(
        [
            SettingsVersionItem(
                version=row.version,
                digest=row.digest,
                published_by_user_id=(
                    str(row.published_by_user_id) if row.published_by_user_id else None
                ),
                created_at=row.created_at,
            )
            for row in await list_versions(db, project_id)
        ]
    )


@router.get(
    "/{project_id}/settings/versions/{version}",
    response_model=ApiResponse[ProjectSettingsData],
    summary="One past version of the settings, defaults filled in (0 is the defaults)",
    responses=SETTINGS_ERRORS,
)
async def read_settings_version(
    project_id: UUID,
    version: int,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[ProjectSettingsData]:
    await require_project_access(db, principal, project_id, manage=True)
    return ok(await version_snapshot(db, project_id, version))


@router.get(
    "/{project_id}/settings/compare",
    response_model=ApiResponse[list[SettingsChange]],
    summary="The fields whose values differ between two versions",
    responses=SETTINGS_ERRORS,
)
async def compare_settings(
    project_id: UUID,
    from_version: int = Query(alias="from", ge=0),
    to_version: int = Query(alias="to", ge=0),
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[SettingsChange]]:
    await require_project_access(db, principal, project_id, manage=True)
    changes = await compare_versions(db, project_id, from_version, to_version)
    return ok([SettingsChange.model_validate(change) for change in changes])


@router.post(
    "/{project_id}/settings/rollback",
    response_model=ApiResponse[ProjectSettingsData],
    summary="Publish the values of an earlier version as a new version",
    description=(
        "Rolling back from version 5 to 3 publishes version 6 with the values of version 3; "
        "versions 3, 4 and 5 stay readable. A stale `version` answers 409 "
        "SETTINGS_VERSION_CONFLICT."
    ),
    responses=SETTINGS_ERRORS,
)
async def rollback_settings(
    project_id: UUID,
    body: RollbackIn,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[ProjectSettingsData]:
    project, _ = await _manage_project(db, principal, project_id)
    ensure_writable_project(project)
    before = (await get_snapshot(db, project_id)).sections["spending"]
    data = await rollback(
        db,
        project_id=project_id,
        to_version=body.to_version,
        version=body.version,
        actor_user_id=principal.user.id,
        request_id=getattr(request.state, "request_id", None),
    )
    await token_requests.settle_raised(
        db,
        project_id,
        before,
        data.sections["spending"],
        by=principal.user.id,
        request_id=getattr(request.state, "request_id", None),
    )
    return ok(data, "Settings rolled back")
