"""Bind a studio run only after the caller can access its workspace."""

from collections.abc import AsyncIterator
from uuid import UUID

from fastapi import Request

from management.access.service import require_project_access
from management.core.errors import APIError
from management.core.sessions import get_principal_without_touch, require_active_csrf
from management.workspace.models import Workspace
from management.workspace.run_scope import (
    asking_after,
    ensure_runs_it,
    finished_run,
    outside_read,
    requested_run,
    selected_run_id,
    studio_read,
)

#: what is of the Workspace and not of one Run: whoever it is given to runs all of them
WORKSPACE_VIEWS = {"runs", "inputs", "skills", "exposures", "events", "configuration", "assignee"}


async def bind_workspace_run(request: Request) -> AsyncIterator[None]:
    """``?run_id=<id>`` selects one Run; ``?run_id=none`` reads (GET only) what was made outside
    any Run, also while Runs are open."""
    parts = request.url.path.strip("/").split("/")
    if "workspaces" not in parts:
        yield
        return
    index = parts.index("workspaces")
    if (
        len(parts) <= index + 2
        or parts[index + 2] in WORKSPACE_VIEWS
        or (request.method == "GET" and parts[index + 2 :] == ["data", "schema"])
        # an assignment is of a question, whatever the Run: kept outside Runs, read across them
        or parts[index + 2 :] == ["design", "assignments"]
        # asked before the Run of the designs is opened
        or parts[index + 2 :] == ["design", "designs", "check"]
        # what was submitted is listed across Runs
        or (request.method == "GET" and parts[index + 2 :] == ["design", "reviews"])
    ):
        yield
        return
    try:
        project_id = UUID(str(request.path_params["project_id"]))
        workspace_id = UUID(str(request.path_params["workspace_id"]))
    except (KeyError, ValueError):
        yield  # Let the route handle invalid path parameters.
        return

    token = None
    read_token = None
    ask_token = None
    outside_token = None
    asks = request.method == "POST" and parts[index + 2 :] == ["ask"]
    try:
        async with request.app.state.session_factory() as db:
            principal = await get_principal_without_touch(request, db)
            if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
                await require_active_csrf(request, principal)
            _, membership = await require_project_access(db, principal, project_id)
            workspace = await db.get(Workspace, workspace_id)
            if workspace is None or workspace.project_id != project_id:
                raise APIError(404, "NOT_FOUND", "Workspace was not found")
            run_id = request.query_params.get("run_id")
            if run_id == "":
                raise APIError(409, "RUN_MISMATCH", "Run id cannot be empty")
            if run_id == "none":
                if request.method != "GET":
                    raise APIError(
                        409, "RUN_MISMATCH", "What was made outside a Run can only be read"
                    )
                token = requested_run.set((workspace_id, ""))
                outside_token = outside_read.set(workspace_id)
            else:
                token = requested_run.set((workspace_id, run_id) if run_id is not None else None)
                if (
                    (request.method == "GET" or asks)
                    and run_id
                    and await finished_run(db, workspace_id, run_id)
                ):
                    read_token = studio_read.set((workspace_id, run_id))
                    if asks:
                        ask_token = asking_after.set((workspace_id, run_id))
                selected = await selected_run_id(db, workspace_id)
                requested_run.set((workspace_id, selected or ""))
                if request.method != "GET" and selected and not asks:
                    await ensure_runs_it(db, workspace, selected, principal.user.id, membership)
        yield
    finally:
        if outside_token is not None:
            outside_read.reset(outside_token)
        if ask_token is not None:
            asking_after.reset(ask_token)
        if read_token is not None:
            studio_read.reset(read_token)
        if token is not None:
            requested_run.reset(token)
