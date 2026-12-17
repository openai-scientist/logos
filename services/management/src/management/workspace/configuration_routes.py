"""The configuration of the Platform, a project and a Workspace: what each may set, what is in
force and where it comes from, every version, and publishing the next one.

An admin sets the Platform's, a Project Manager the project's, whoever contributes to the project
the Workspace's. Nothing here names a setting: the catalogue does."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import (
    ensure_writable_project,
    lock_project_scope,
    require_platform_admin,
    require_project_access,
)
from management.audit.service import record_audit
from management.configuration import resolve, store
from management.configuration.agent_models import PREFIX, offered, profile_of
from management.configuration.catalogue import (
    CATALOGUE,
    PLATFORM,
    WORKSPACE,
    Refused,
)
from management.core.errors import APIError
from management.core.responses import ApiResponse, ok
from management.core.sessions import (
    Principal,
    ensure_recent_auth,
    require_active_csrf,
    require_active_principal,
)
from management.db.session import get_db
from management.workspace.configuration import follow_mode
from management.workspace.models import Workspace
from management.workspace.runs import runs_of

#: Mounted under the Workspace router's ``/projects``.
router = APIRouter(prefix="/{project_id}", tags=["configuration"])
admin_router = APIRouter(prefix="/admin/configuration", tags=["configuration"])


class SettingView(BaseModel):
    key: str
    title: str
    help: str
    intent: str | None = Field(description="What the researcher means by it; null: advanced.")
    applies: str = Field(
        description=(
            "`run`: frozen when a Run opens. `design`: copied into a design when it is made. "
            "`now`: from the next step that reads it."
        )
    )
    value_schema: dict[str, Any] = Field(description="The JSON Schema a value is checked by.")
    choices: list[str] | None = Field(description="For a model: the ones offered.")
    value: Any = Field(description="In force here now.")
    origin: str = Field(description="The scope the value comes from, or `default`.")
    set_here: bool
    inherited: Any = Field(description="What would be in force if it was not set here.")


class ConfigurationView(BaseModel):
    scope: str
    version: int = Field(description="Send it back on PATCH; 0 until the first save.")
    settings: list[SettingView]
    open_runs: list[dict[str, Any]] = Field(
        description="Runs open now under this scope: they keep the `run` values they opened with."
    )


class ConfigurationPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int = Field(ge=0, description="The version the client read.")
    set: dict[str, Any] = Field(default_factory=dict, description="Settings to choose here.")
    unset: list[str] = Field(
        default_factory=list, description="Settings to give back to the wider scope."
    )


class ConfigurationVersion(BaseModel):
    version: int
    published_by_user_id: str | None = Field(
        description="Null when the Platform moved earlier settings here itself."
    )
    created_at: datetime
    settings: dict[str, Any]
    changes: dict[str, dict[str, Any]]


class Rollback(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int = Field(ge=0, description="The version the client read.")
    to_version: int = Field(ge=0, description="The version whose choices to publish again.")


class Place:
    """One scope: which settings it may set, and who and what is under it."""

    def __init__(self, project_id: UUID | None = None, workspace: Workspace | None = None) -> None:
        self.project_id = project_id
        self.workspace = workspace
        self.scope, self.scope_id = resolve.scope_ids(project_id, workspace and workspace.id)[-1]
        self.kind = None if workspace is None else workspace.kind

    async def inherited(self, db: AsyncSession) -> Mapping[str, Any]:
        """What would be in force with nothing set here."""
        if self.scope == PLATFORM:
            return {key: setting.default for key, setting in CATALOGUE.items()}
        project = self.project_id if self.scope == WORKSPACE else None
        return (await resolve.effective(db, project)).values

    async def under(self, db: AsyncSession) -> list[Workspace]:
        """The Workspaces its choices reach."""
        if self.workspace is not None:
            return [self.workspace]
        query = select(Workspace)
        if self.scope != PLATFORM:
            query = query.where(Workspace.project_id == self.project_id)
        return list(await db.scalars(query))

    async def open_runs(self, db: AsyncSession) -> list[dict[str, Any]]:
        if self.scope == PLATFORM:
            return []
        found = []
        for workspace in await self.under(db):
            for run in await runs_of(db, workspace.id):
                if run.finished is not None:
                    continue
                found.append(
                    {"workspace_id": str(workspace.id), "run_id": run.id, "number": run.number}
                )
        return found


async def _offered(db: AsyncSession, values: Mapping[str, Any]) -> dict[str, list[str]]:
    """The models offered for each setting that names one."""
    found = {}
    for profile, prefix in PREFIX.items():
        found[f"{prefix}.model"] = offered(await profile_of(db, profile), values, profile)
    return found


async def view(db: AsyncSession, place: Place) -> ConfigurationView:
    now = await resolve.effective(db, place.project_id, place.workspace and place.workspace.id)
    here = resolve.chosen(await store.head(db, place.scope, place.scope_id))
    inherited = await place.inherited(db)
    choices = await _offered(db, now.values)
    return ConfigurationView(
        scope=place.scope,
        version=now.versions[place.scope],
        settings=[
            SettingView(
                key=key,
                title=setting.title,
                help=setting.help,
                intent=setting.intent,
                applies=setting.applies,
                value_schema=setting.schema(),
                choices=choices.get(key),
                value=now[key],
                origin=now.origin[key],
                set_here=key in here,
                inherited=inherited[key],
            )
            for key, setting in CATALOGUE.items()
            if place.scope in setting.scopes and setting.means_something_in(place.kind)
        ],
        open_runs=await place.open_runs(db),
    )


async def _check_models(db: AsyncSession, place: Place, changed: set[str]) -> None:
    """A chosen model is one the Platform offers, and the reviewer's is not the agent's: the two
    are judged together, as they would be in force."""
    if not changed & {"agent.model", "critic.model"}:
        return
    now = await resolve.effective(db, place.project_id, place.workspace and place.workspace.id)
    used = {}
    for profile, prefix in PREFIX.items():
        row = await profile_of(db, profile)
        model = now[f"{prefix}.model"]
        offers = offered(row, now.values, profile)
        if model is not None and model not in offers:
            raise APIError(
                422,
                "MODEL_NOT_OFFERED",
                f"{prefix}.model: the Platform offers {', '.join(offers) or 'no model'}",
            )
        used[prefix] = model or (row.model if row else None)
    if used["agent"] is not None and used["agent"] == used["critic"]:
        raise APIError(
            422,
            "REVIEWER_SAME_AS_AGENT",
            "The reviewer's model must differ from the agent's, or the review is not independent",
        )


async def _publish(
    db: AsyncSession,
    request: Request,
    principal: Principal,
    place: Place,
    *,
    version: int,
    set_: Mapping[str, Any],
    unset: list[str],
    action: str,
) -> ConfigurationView:
    for key in [*set_, *unset]:
        setting = CATALOGUE.get(key)
        if setting is not None and not setting.means_something_in(place.kind):
            raise APIError(422, "INVALID_SETTING", f"{key}: not a setting of this Workspace")
    try:
        # a choice that is refused leaves no version behind
        async with db.begin_nested():
            row, changes = await resolve.publish(
                db, place.scope, place.scope_id, parent_version=version, set_=set_, unset=unset,
                user_id=principal.user.id,
            )  # fmt: skip
            await _check_models(db, place, set(changes))
    except Refused as error:
        raise APIError(422, "INVALID_SETTING", f"{error.key}: {error.why}") from error
    if changes:
        record_audit(
            db,
            actor_user_id=principal.user.id,
            action=action,
            resource_type=f"{place.scope}_configuration",
            resource_id=place.scope_id,
            project_id=place.project_id,
            request_id=getattr(request.state, "request_id", None),
            details={"version": row.version if row else 0, "changes": changes},
        )
        await db.flush()
    shown = await view(db, place)
    if "agent.mode" in changes:  # the mode holds at once: running turns follow it, once written
        under = await place.under(db)
        await db.commit()
        await follow_mode(request.app.state, under)
    return shown


async def _versions(db: AsyncSession, place: Place) -> list[ConfigurationVersion]:
    """The versions that changed what was chosen here, newest first: a scope's version holds
    other settings too, and a save of those is not one of these."""
    found = []
    before: dict[str, Any] = {}
    for row in reversed(await store.history(db, place.scope, place.scope_id)):
        now = resolve.chosen(row)
        changes = {
            key: {"from": before.get(key), "to": now.get(key)}
            for key in sorted(before.keys() | now.keys())
            if (key in before, before.get(key)) != (key in now, now.get(key))
        }
        if changes:
            found.append(
                ConfigurationVersion(
                    version=row.version,
                    published_by_user_id=None
                    if row.published_by_user_id is None
                    else str(row.published_by_user_id),
                    created_at=row.created_at,
                    settings=now,
                    changes=changes,
                )
            )
        before = now
    return found[::-1]


async def _rollback(
    db: AsyncSession, request: Request, principal: Principal, place: Place, body: Rollback
) -> ConfigurationView:
    target = None
    if body.to_version:
        target = await store.at(db, place.scope, place.scope_id, body.to_version)
        if target is None:
            raise APIError(404, "NOT_FOUND", "This configuration version does not exist")
    wanted = resolve.chosen(target)
    held = resolve.chosen(await store.head(db, place.scope, place.scope_id))
    return await _publish(
        db, request, principal, place, version=body.version, set_=wanted,
        unset=[key for key in held if key not in wanted], action="configuration.rolled_back",
    )  # fmt: skip


async def _project(db: AsyncSession, principal: Principal, project_id: UUID, **needs) -> Place:
    project, _ = await require_project_access(db, principal, project_id, **needs)
    if needs:
        ensure_writable_project(project)
        await lock_project_scope(db, project_id)
    return Place(project_id)


async def _workspace(
    db: AsyncSession, principal: Principal, project_id: UUID, workspace_id: UUID, **needs
) -> Place:
    await _project(db, principal, project_id, **needs)
    workspace = await db.get(Workspace, workspace_id)
    if workspace is None or workspace.project_id != project_id:
        raise APIError(404, "NOT_FOUND", "Workspace was not found")
    return Place(project_id, workspace)


# ---- the Platform ------------------------------------------------------------------------------


@admin_router.get("", response_model=ApiResponse[ConfigurationView])
async def read_platform(
    _: Principal = Depends(require_platform_admin),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[ConfigurationView]:
    return ok(await view(db, Place()))


@admin_router.patch(
    "",
    response_model=ApiResponse[ConfigurationView],
    dependencies=[Depends(require_active_csrf)],
)
async def update_platform(
    body: ConfigurationPatch,
    request: Request,
    principal: Principal = Depends(require_platform_admin),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[ConfigurationView]:
    ensure_recent_auth(request, principal)
    return ok(
        await _publish(
            db, request, principal, Place(), version=body.version, set_=body.set,
            unset=body.unset, action="configuration.updated",
        )
    )  # fmt: skip


@admin_router.get("/versions", response_model=ApiResponse[list[ConfigurationVersion]])
async def platform_versions(
    _: Principal = Depends(require_platform_admin),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[ConfigurationVersion]]:
    return ok(await _versions(db, Place()))


@admin_router.post(
    "/rollback",
    response_model=ApiResponse[ConfigurationView],
    dependencies=[Depends(require_active_csrf)],
)
async def rollback_platform(
    body: Rollback,
    request: Request,
    principal: Principal = Depends(require_platform_admin),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[ConfigurationView]:
    ensure_recent_auth(request, principal)
    return ok(await _rollback(db, request, principal, Place(), body))


# ---- a project ---------------------------------------------------------------------------------


@router.get("/configuration", response_model=ApiResponse[ConfigurationView])
async def read_project(
    project_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[ConfigurationView]:
    """Any member reads it: it says how the agents of the project work."""
    return ok(await view(db, await _project(db, principal, project_id)))


@router.patch("/configuration", response_model=ApiResponse[ConfigurationView])
async def update_project(
    project_id: UUID,
    body: ConfigurationPatch,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[ConfigurationView]:
    """Send the ``version`` you read; a stale one answers 409 CONFLICT. A Workspace that set a
    value of its own keeps it, and an open Run keeps what it opened with."""
    place = await _project(db, principal, project_id, manage=True)
    return ok(
        await _publish(
            db, request, principal, place, version=body.version, set_=body.set, unset=body.unset,
            action="configuration.updated",
        )
    )  # fmt: skip


@router.get("/configuration/versions", response_model=ApiResponse[list[ConfigurationVersion]])
async def project_versions(
    project_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[ConfigurationVersion]]:
    return ok(await _versions(db, await _project(db, principal, project_id)))


@router.post("/configuration/rollback", response_model=ApiResponse[ConfigurationView])
async def rollback_project(
    project_id: UUID,
    body: Rollback,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[ConfigurationView]:
    place = await _project(db, principal, project_id, manage=True)
    return ok(await _rollback(db, request, principal, place, body))


# ---- a Workspace -------------------------------------------------------------------------------


@router.get(
    "/workspaces/{workspace_id}/configuration", response_model=ApiResponse[ConfigurationView]
)
async def read_workspace(
    project_id: UUID,
    workspace_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[ConfigurationView]:
    return ok(await view(db, await _workspace(db, principal, project_id, workspace_id)))


@router.patch(
    "/workspaces/{workspace_id}/configuration", response_model=ApiResponse[ConfigurationView]
)
async def update_workspace(
    project_id: UUID,
    workspace_id: UUID,
    body: ConfigurationPatch,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[ConfigurationView]:
    """Send the ``version`` you read; a stale one answers 409 CONFLICT. An open Run keeps the
    ``run`` values it opened with: they are the next Run's."""
    place = await _workspace(db, principal, project_id, workspace_id, contribute=True)
    return ok(
        await _publish(
            db, request, principal, place, version=body.version, set_=body.set, unset=body.unset,
            action="configuration.updated",
        )
    )  # fmt: skip


@router.get(
    "/workspaces/{workspace_id}/configuration/versions",
    response_model=ApiResponse[list[ConfigurationVersion]],
)
async def workspace_versions(
    project_id: UUID,
    workspace_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[ConfigurationVersion]]:
    return ok(await _versions(db, await _workspace(db, principal, project_id, workspace_id)))


@router.post(
    "/workspaces/{workspace_id}/configuration/rollback",
    response_model=ApiResponse[ConfigurationView],
)
async def rollback_workspace(
    project_id: UUID,
    workspace_id: UUID,
    body: Rollback,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[ConfigurationView]:
    place = await _workspace(db, principal, project_id, workspace_id, contribute=True)
    return ok(await _rollback(db, request, principal, place, body))
