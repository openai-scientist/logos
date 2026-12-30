"""The one way a route reaches a Workspace: the caller's right on the project, then the Workspace
in that project. A route of one kind checks the kind itself, with its own error code."""

from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import ensure_writable_project, require_project_access
from management.core.errors import APIError
from management.core.sessions import Principal
from management.workspace.models import Workspace


async def writable(db: AsyncSession, principal: Principal, project_id: UUID) -> None:
    """The caller may contribute to the project, and it takes changes."""
    project, _ = await require_project_access(db, principal, project_id, contribute=True)
    ensure_writable_project(project)


async def workspace_in(db: AsyncSession, project_id: UUID, workspace_id: UUID) -> Workspace:
    """The Workspace, once the caller's right on the project is checked."""
    row = await db.get(Workspace, workspace_id)
    if row is None or row.project_id != project_id:
        raise APIError(404, "NOT_FOUND", "Workspace was not found")
    return row


async def open_workspace(
    db: AsyncSession, principal: Principal, project_id: UUID, workspace_id: UUID, *, write: bool
) -> Workspace:
    """The Workspace for a member who may read the project or, with ``write``, contribute to it
    while it takes changes."""
    if write:
        await writable(db, principal, project_id)
    else:
        await require_project_access(db, principal, project_id)
    return await workspace_in(db, project_id, workspace_id)
