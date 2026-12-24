"""The readable name of a project in its address: made once, when the project is created."""

import re
import unicodedata
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.sessions import Principal
from management.projects.models import SLUG_MAX, SLUG_UNIQUE, Project, ProjectMembership

FALLBACK = "project"
_UUID = re.compile(r"[0-9a-f]{8}-?[0-9a-f]{4}-?[0-9a-f]{4}-?[0-9a-f]{4}-?[0-9a-f]{12}")
#: Creations of one name at the same moment take turns; this is far past any real queue.
_ATTEMPTS = 20


def _cut(slug: str, limit: int) -> str:
    """At most ``limit`` characters, ending on a whole word when there is more than one."""
    if len(slug) <= limit:
        return slug
    head = slug[:limit]
    if slug[limit] != "-" and "-" in head:
        head = head.rsplit("-", 1)[0]
    return head.strip("-")


def slugify(name: str) -> str:
    """Lower case, no accents (d with a stroke is d), every other run of characters one "-"."""
    text = unicodedata.normalize("NFKD", name.replace("\u0111", "d").replace("\u0110", "D"))
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    slug = _cut(re.sub(r"[^a-z0-9]+", "-", text).strip("-"), SLUG_MAX) or FALLBACK
    # an address that reads as a UUID would be taken for a project id
    return _cut(f"{FALLBACK}-{slug}", SLUG_MAX) if _UUID.fullmatch(slug) else slug


async def free_slug(db: AsyncSession, tenant_id: UUID, name: str) -> str:
    """The slug of ``name``, or with -2, -3... the first one the tenant has not taken."""
    base = slugify(name)
    candidate, number = base, 1
    while await db.scalar(
        select(Project.id).where(Project.tenant_id == tenant_id, Project.slug == candidate)
    ):
        number += 1
        suffix = f"-{number}"
        candidate = f"{_cut(base, SLUG_MAX - len(suffix))}{suffix}"
    return candidate


async def add_with_slug(db: AsyncSession, project: Project) -> None:
    """Add and flush the project under a free slug; another creation may take it first."""
    for attempt in range(_ATTEMPTS):
        project.slug = await free_slug(db, project.tenant_id, project.name)
        try:
            async with db.begin_nested():
                db.add(project)
            return
        except IntegrityError as error:
            # Postgres names the constraint, SQLite the columns
            taken = SLUG_UNIQUE in str(error.orig) or "projects.slug" in str(error.orig)
            if not taken or attempt == _ATTEMPTS - 1:
                raise


async def project_id_for_slug(db: AsyncSession, principal: Principal, slug: str) -> UUID | None:
    """The project the caller means by ``slug``. Access is checked by the caller, as for an id.

    A slug is unique in one tenant only, so their own memberships are read first; otherwise the
    project of their tenant, whose refusal is then audited like a refusal by id.
    """
    member = await db.scalar(
        select(Project.id)
        .join(ProjectMembership, ProjectMembership.project_id == Project.id)
        .where(
            Project.slug == slug,
            ProjectMembership.user_id == principal.user.id,
            ProjectMembership.status == "active",
        )
        .order_by(Project.tenant_id != principal.user.tenant_id, Project.created_at, Project.id)
        .limit(1)
    )
    if member is not None:
        return member
    return await db.scalar(
        select(Project.id).where(
            Project.tenant_id == principal.user.tenant_id, Project.slug == slug
        )
    )
