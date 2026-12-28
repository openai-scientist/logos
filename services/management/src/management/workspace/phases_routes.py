"""The routes of the phases, the same for every kind of Workspace that has them."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from management.audit.service import record_audit
from management.core.errors import APIError
from management.core.responses import ApiResponse, ok
from management.core.sessions import Principal, require_active_csrf, require_active_principal
from management.datasets.service import require_dataset_reader
from management.db.session import get_db
from management.infra.file_store import attachment_headers
from management.workspace import kinds, phases, results, waiting
from management.workspace.access import open_workspace
from management.workspace.record import Actor, RecordMoved

router = APIRouter(
    prefix="/{project_id}/workspaces/{workspace_id}/phases", tags=["workspace phases"]
)
Item = ApiResponse[dict[str, Any]]


class PhaseMove(BaseModel):
    to: str = Field(min_length=1, max_length=40)
    summary: str = Field(min_length=1, max_length=4000)
    reason: str | None = Field(default=None, max_length=4000)


def _actor(principal: Principal) -> Actor:
    return Actor("user", principal.user.id)


async def _served(call):
    try:
        return await call
    except phases.NoPhases as error:
        raise APIError(404, "NO_PHASES", str(error)) from error
    except RecordMoved as error:
        raise APIError(409, "RECORD_MOVED", str(error)) from error
    except ValueError as error:
        raise APIError(422, "PHASE_REFUSED", str(error)) from error


@router.get("", response_model=Item)
async def read_phases(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Item:
    """Every phase with what it is worth, its outputs, its exit conditions and its state; the
    current phase, the summaries of the moves and the limitations they carried. ``waiting``: who
    the study waits for now (``on``: you, me or nobody), in one ``line`` worked out by code, with
    what comes next and, for you, what answers it (``answer``)."""
    workspace = await open_workspace(db, principal, project_id, workspace_id, write=False)
    now = await _served(phases.progress(request.app.state, workspace, _actor(principal)))
    return ok({**now, "waiting": await waiting.stands(request.app.state, workspace, now["phases"])})


@router.get("/preview", response_model=Item)
async def preview_move(
    project_id: UUID,
    workspace_id: UUID,
    to: str,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Item:
    """What moving to ``to`` would record, written nowhere: the phase left, the direction and
    the exit conditions not met (carried to the handoff when going forward)."""
    workspace = await open_workspace(db, principal, project_id, workspace_id, write=False)
    return ok(await _served(phases.preview(request.app.state, workspace, _actor(principal), to)))


@router.post("", status_code=201, response_model=Item)
async def move_phase(
    project_id: UUID,
    workspace_id: UUID,
    body: PhaseMove,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Item:
    """Move the Workspace to another phase with a summary of the phase left; going back needs a
    reason. Refused (409) when its record moved on since this state was read."""
    workspace = await open_workspace(db, principal, project_id, workspace_id, write=True)
    moved = phases.move(
        request.app.state, workspace, _actor(principal), body.to,
        by=str(principal.user.id), summary=body.summary, reason=body.reason,
    )  # fmt: skip
    return ok(await _served(moved))


#: the longest a reader waits for an overview still being made, in seconds
WAIT = 45.0
#: what the phases ran and gathered: the Workspace package (``results``)
results_router = APIRouter(
    prefix="/{project_id}/workspaces/{workspace_id}/results", tags=["workspace results"]
)


@results_router.get("", response_model=Item)
async def read_results(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    version: int | None = None,
    rows: bool = True,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Item:
    """Every phase with what it ran and all it gathered, as it stands now (``working`` true: the
    overview is still being made, read again in a moment), or as it was kept when a
    Run ended (``version``). ``kept`` lists the versions kept, newest first. ``rows=false`` leaves
    out the numbers of each analysis and says how many it holds: a wide table gives many
    megabytes, and ``analyses/{key}`` gives them one at a time."""
    workspace = await open_workspace(db, principal, project_id, workspace_id, write=False)
    kept = await results.kept(db, workspace.id)
    state = request.app.state
    if version is not None:
        found = await results.read_kept(state, db, workspace.id, version)
    else:
        found = await _served(results.gather(state, workspace, _actor(principal), WAIT))
    if not rows and found["overview"]:
        light = [{**a, "rows": [], "rows_held": len(a["rows"])}
                 for a in found["overview"]["analyses"]]  # fmt: skip
        found = {**found, "overview": {**found["overview"], "analyses": light}}
    return ok({**found, "version": version, "kept": kept})


@results_router.post("/keep", response_model=Item)
async def keep_results(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Item:
    """Keep the results as they stand now as a new version, such as after a Run whose results
    could not be kept (``kept`` false: it could not be kept now either)."""
    workspace = await open_workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    state = request.app.state
    done = await results.keep(state, workspace, None, principal.user.id, "kept by a person")
    return ok({"kept": done, "versions": await results.kept(db, workspace.id)})


@results_router.get("/analyses/{key:path}", response_model=Item)
async def read_analysis(
    project_id: UUID,
    workspace_id: UUID,
    key: str,
    request: Request,
    outcome: str | None = None,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Item:
    """One analysis by its key. In a data Workspace ``pair:a:b`` reads any two columns in detail
    and ``outcome_pair:a:b`` the outcome across the two; ``outcome`` names which declared outcome,
    when there are several (the main one when not given)."""
    workspace = await open_workspace(db, principal, project_id, workspace_id, write=False)
    given = kinds.kind_of(workspace.kind).results
    state, actor = request.app.state, _actor(principal)
    more = {"outcome": outcome} if outcome and workspace.kind == "data" else {}
    found = None if given is None else await given.analysis(state, workspace, actor, key, **more)
    if found is None:
        raise APIError(404, "NOT_FOUND", "This Workspace has no such analysis")
    return ok(found)


@results_router.get("/files/{name}", response_class=Response)
async def read_file(
    project_id: UUID,
    workspace_id: UUID,
    name: str,
    request: Request,
    version: int | None = None,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Response:
    """One file of ``overview.take_away``, made from the results as they stand, or from the
    version kept (``version``), checked against its hash. A file that holds rows of the data goes
    only to someone who may read the project's raw data, and the delivery is audited."""
    workspace = await open_workspace(db, principal, project_id, workspace_id, write=False)
    given = kinds.kind_of(workspace.kind).results
    about = next((f for f in (given.files() if given else []) if f["name"] == name), None)
    if about is None:
        raise APIError(404, "NOT_FOUND", "This Workspace has no such file")
    if about["holds_rows"]:
        await require_dataset_reader(db, principal, project_id)
        record_audit(
            db, actor_user_id=principal.user.id, action="data.delivered",
            resource_type="workspace", resource_id=workspace.id, project_id=project_id,
            details={"what": name},
        )  # fmt: skip
        await db.commit()
    state, actor = request.app.state, _actor(principal)
    if version is not None:
        made = await results.read_kept(state, db, workspace.id, version)
    else:
        made = await _served(results.gather(state, workspace, actor))
    content = await given.file(state, workspace, actor, name, made)
    if content is None:
        raise APIError(404, "NOT_FOUND", "This file cannot be made from what the Workspace holds")
    return Response(
        content,
        media_type=about["media_type"],
        headers={**attachment_headers(name), "Cache-Control": "private, no-store"},
    )
