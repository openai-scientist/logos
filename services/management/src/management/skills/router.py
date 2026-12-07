"""The Skill Registry's routes: create a Skill, add and edit a draft, publish, deprecate, list.

A platform Skill is written by a platform maintainer; a project's by its members, for that
project only. A published version never changes."""

from __future__ import annotations

from typing import Any, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import require_project_access
from management.core.errors import APIError
from management.core.responses import ApiResponse, ok
from management.core.sessions import Principal, require_active_csrf, require_active_principal
from management.db.session import get_db
from management.skills import service
from management.skills.models import Skill, SkillVersion

router = APIRouter(prefix="/skills", tags=["skills"])

NAME = r"^[a-z0-9][a-z0-9-]{0,99}$"


class Content(BaseModel):
    description: str = Field(min_length=1, max_length=1000, description="When to read it.")
    stages: list[str] = Field(
        default_factory=list, description="Stages it applies to; all if empty."
    )
    body: str = Field(min_length=1)


class SkillCreate(Content):
    name: str = Field(pattern=NAME)
    scope: Literal["platform", "project"]
    project_id: UUID | None = None


class DraftEdit(BaseModel):
    description: str | None = Field(default=None, min_length=1, max_length=1000)
    stages: list[str] | None = None
    body: str | None = Field(default=None, min_length=1)


class Deprecation(BaseModel):
    reason: str = Field(min_length=1, max_length=2000)
    ablation: dict[str, Any] | None = Field(
        default=None, description="The result of an ablation that led to it, when there is one."
    )


def _version(v: SkillVersion) -> dict[str, Any]:
    return {
        "number": v.number,
        "status": v.status,
        "description": v.description,
        "stages": list(v.stages),
        "body": v.body,
        "sha256": v.sha256,
        "published_at": v.published_at,
        "deprecation": v.deprecation,
    }


async def _item(db: AsyncSession, skill: Skill) -> dict[str, Any]:
    versions = await service.versions_of(db, skill.id)
    now = service.current(versions)
    return {
        "id": skill.id,
        "name": skill.name,
        "scope": skill.scope,
        "project_id": skill.project_id,
        "current": None if now is None else now.number,
        "versions": [_version(v) for v in versions],
    }


async def _skill(db: AsyncSession, principal: Principal, skill_id: UUID, *, write: bool) -> Skill:
    skill = await db.get(Skill, skill_id)
    if skill is None:
        raise APIError(404, "NOT_FOUND", "Skill was not found")
    if write:
        await service.ensure_author(db, principal, skill)
    else:
        await service.ensure_reader(db, principal, skill)
    return skill


@router.get("", response_model=ApiResponse[list[dict[str, Any]]])
async def list_skills(
    project_id: UUID | None = Query(default=None),
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[dict[str, Any]]]:
    """The platform's Skills, and the project's when ``project_id`` names one of yours."""
    keys = [service.PLATFORM]
    if project_id is not None:
        await require_project_access(db, principal, project_id)
        keys.append(str(project_id))
    rows = await db.scalars(
        select(Skill).where(Skill.scope_key.in_(keys)).order_by(Skill.scope, Skill.name)
    )
    return ok([await _item(db, s) for s in rows])


@router.post("", status_code=201, response_model=ApiResponse[dict[str, Any]])
async def create_skill(
    body: SkillCreate,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """A Skill and its first version, a draft."""
    if (body.scope == "project") != (body.project_id is not None):
        raise APIError(422, "SKILL_SCOPE", "A project Skill names its project; a platform one none")
    draft = Skill(name=body.name, scope=body.scope, project_id=body.project_id)
    await service.ensure_author(db, principal, draft)
    skill = await service.create(
        db,
        scope=body.scope,
        project_id=body.project_id,
        name=body.name,
        created_by=principal.user.id,
    )
    await service.add_version(
        db,
        skill,
        description=body.description,
        stages=body.stages,
        body=body.body,
        created_by=principal.user.id,
        limit=service.body_limit(request.app.state.settings),
    )
    item = await _item(db, skill)
    await db.commit()
    return ok(item)


@router.get("/{skill_id}", response_model=ApiResponse[dict[str, Any]])
async def get_skill(
    skill_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    skill = await _skill(db, principal, skill_id, write=False)
    return ok(await _item(db, skill))


@router.post("/{skill_id}/versions", status_code=201, response_model=ApiResponse[dict[str, Any]])
async def add_version(
    skill_id: UUID,
    body: Content,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """A new draft: how a published Skill changes."""
    skill = await _skill(db, principal, skill_id, write=True)
    made = await service.add_version(
        db,
        skill,
        description=body.description,
        stages=body.stages,
        body=body.body,
        created_by=principal.user.id,
        limit=service.body_limit(request.app.state.settings),
    )
    out = _version(made)
    await db.commit()
    return ok(out)


@router.patch("/{skill_id}/versions/{number}", response_model=ApiResponse[dict[str, Any]])
async def edit_version(
    skill_id: UUID,
    number: int,
    body: DraftEdit,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Change a draft; a published version answers 409."""
    skill = await _skill(db, principal, skill_id, write=True)
    version = await service.version_of(db, skill.id, number)
    service.edit_draft(
        skill,
        version,
        description=body.description,
        stages=body.stages,
        body=body.body,
        limit=service.body_limit(request.app.state.settings),
    )
    out = _version(version)
    await db.commit()
    return ok(out)


@router.post("/{skill_id}/versions/{number}/publish", response_model=ApiResponse[dict[str, Any]])
async def publish_version(
    skill_id: UUID,
    number: int,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Publishing is using: the version is in the index at once; Workspaces that pinned an
    older one are offered it."""
    skill = await _skill(db, principal, skill_id, write=True)
    version = service.publish(await service.version_of(db, skill.id, number), principal.user.id)
    out = _version(version)
    await db.commit()
    return ok(out)


@router.post("/{skill_id}/versions/{number}/deprecate", response_model=ApiResponse[dict[str, Any]])
async def deprecate_version(
    skill_id: UUID,
    number: int,
    body: Deprecation,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """The version leaves the index of Workspaces that never read it; one that pinned it still
    reads it, with a warning."""
    skill = await _skill(db, principal, skill_id, write=True)
    version = service.deprecate(
        await service.version_of(db, skill.id, number),
        principal.user.id,
        reason=body.reason,
        ablation=body.ablation,
    )
    out = _version(version)
    await db.commit()
    return ok(out)
