"""The writing frame a researcher picks for a run (logos spec 11, WB-101 to WB-108): what the
writing bank offers, read only, and the frame a run is written to."""

from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Depends, Path, Request
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import (
    ensure_writable_project,
    lock_project_scope,
    require_project_access,
)
from management.audit.service import record_audit
from management.core.errors import APIError
from management.core.responses import ok
from management.core.sessions import Principal, require_active_csrf, require_active_principal
from management.db.session import get_db
from management.research import orchestrator
from management.research.models import WRITING_BANK_ID_LENGTH, StageRun
from management.research.pi.service import run_active
from management.research.service import get_run
from management.research.stage_runs import append_run_event
from management.research.writing_bank import frame as frames
from management.research.writing_bank.client import library_path

router = APIRouter(tags=["writing frame"])

ID_PATTERN = rf"^[A-Za-z0-9][A-Za-z0-9._-]{{0,{WRITING_BANK_ID_LENGTH - 1}}}$"
BankId = Annotated[str, Path(pattern=ID_PATTERN)]


class DesignIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    design: str = Field(pattern=r"^rd\.[a-z0-9.-]{1,80}$")
    evidence_type: str | None = Field(default=None, pattern=r"^evt\.[a-z0-9.-]{1,80}$")


class FrameIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    journal_id: str = Field(pattern=ID_PATTERN)
    context_id: str = Field(pattern=ID_PATTERN)
    #: The bank design for each ERP method the record does not fix (WB-453), by method.
    designs: dict[str, DesignIn] = Field(default_factory=dict)


def _bank(request: Request):
    return request.app.state.writing_bank


@router.get(
    "/writing-bank/journals",
    summary="The journals and research contexts a researcher may write to",
    description="Only what an admin enabled (WB-101), from the writing bank's current release.",
)
async def list_offered(
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db),
):
    return ok(await frames.offered_journals(_bank(request), db))


@router.get(
    "/writing-bank/journals/{journal_id}/contexts/{context_id}",
    summary="One offered research context in full, with its blueprint",
)
async def get_offered_context(
    journal_id: BankId,
    context_id: BankId,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db),
):
    return ok(await frames.offered_context(_bank(request), db, journal_id, context_id))


CollectionName = Annotated[str, Path(pattern=r"^[a-z][a-z-]{0,39}$")]


@router.get(
    "/writing-bank/library/{collection}",
    summary="Every entry of one bank, read only, to read an offered context's cards",
)
async def get_library_bank(
    collection: CollectionName,
    request: Request,
    principal: Principal = Depends(require_active_principal),
):
    read = await _bank(request).read(library_path(collection))
    return ok(
        {
            "release": read.release,
            "stale": read.stale,
            "collection": collection,
            "items": read.body.get("items", []),
        }
    )


@router.get(
    "/writing-bank/library/{collection}/{entry_id}",
    summary="One bank entry in full, with its links, read only",
)
async def get_library_entry(
    collection: CollectionName,
    entry_id: BankId,
    request: Request,
    principal: Principal = Depends(require_active_principal),
):
    read = await _bank(request).read(library_path(collection, entry_id))
    return ok(
        {
            "release": read.release,
            "stale": read.stale,
            "collection": collection,
            "entry": read.body.get("entry"),
            "links": read.body.get("links", []),
        }
    )


async def _frame_stage_keys(request: Request, run) -> set[str]:
    """The stages of the run's pipeline whose engine is written to a frame."""
    app_state = request.app.state
    keys = set()
    for config in app_state.settings.pipelines[run.pipeline_key]:
        caps = await orchestrator.engine_capabilities(app_state, config.engine)
        if orchestrator._takes_frame(caps):
            keys.add(config.stage_key)
    return keys


async def _state(db, request: Request, run) -> dict[str, Any]:
    waiting = await orchestrator.stage_awaiting_frame(db, run)
    frame = frames.frame_view(await frames.run_frame(db, run.id))
    return {
        "required": frames.frame_required(request.app.state.settings, _bank(request)),
        "awaiting": waiting is not None,
        "frame": frame,
        # Asked only while a frame is still to be chosen.
        "open_methods": await frames.open_methods(
            _bank(request), db, request.app.state.file_store, run.id
        )
        if waiting is not None
        else [],
    }


@router.get(
    "/projects/{project_id}/runs/{run_id}/writing-frame",
    summary="The run's writing frame, and whether its writing waits for one",
)
async def get_run_frame(
    project_id: UUID,
    run_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db),
):
    await require_project_access(db, principal, project_id)
    run = await get_run(db, project_id, run_id)
    return ok(await _state(db, request, run))


@router.put(
    "/projects/{project_id}/runs/{run_id}/writing-frame",
    summary="Confirm the journal and research context the run is written to",
    description=(
        "Takes a snapshot of the writing bank's current release for the chosen context and keeps "
        "it with the run (WB-105, WB-201). A writing stage that waited for the frame starts. "
        "Answers 409 WRITING_BANK_NOT_ENABLED for a context no admin offers, 409 "
        "WRITING_BANK_RELEASE_UNCHECKED for a release logos has not checked, and 409 "
        "WRITING_FRAME_LOCKED once the writing has started: the run keeps the frame it started on."
    ),
)
async def put_run_frame(
    project_id: UUID,
    run_id: UUID,
    body: FrameIn,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db),
):
    await lock_project_scope(db, project_id)
    project, _ = await require_project_access(db, principal, project_id, contribute=True, lock=True)
    ensure_writable_project(project)
    run = await get_run(db, project_id, run_id, lock=True)
    if not run_active(run):
        raise APIError(409, "RUN_FINISHED", "This run has already finished")
    keys = await _frame_stage_keys(request, run)
    # A stage that takes a frame but ran before any was chosen did not start on one: the frame
    # stays open until the first stage that starts on it.
    started = await frames.run_frame(db, run.id) is not None and await db.scalar(
        select(StageRun.id).where(
            StageRun.research_run_id == run.id,
            StageRun.stage_key.in_(keys),
            StageRun.engine_run_id.is_not(None),
        )
    )
    if started:
        raise APIError(
            409,
            "WRITING_FRAME_LOCKED",
            "The writing has started on its frame; a run keeps the frame it started on. Start a "
            "new run to write to another journal.",
        )
    frame = await frames.capture(
        _bank(request),
        db,
        body.journal_id,
        body.context_id,
        {k: v.model_dump() for k, v in body.designs.items()},
    )
    artifact = await frames.store(db, request.app.state.file_store, run, frame)
    append_run_event(
        db,
        run,
        None,
        "writing.frame_confirmed",
        frames.frame_view(artifact),
        actor="user",
    )
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="run.writing_frame_confirmed",
        resource_type="run",
        resource_id=run.id,
        project_id=project_id,
        request_id=getattr(request.state, "request_id", None),
        details={
            "journal_id": body.journal_id,
            "context_id": body.context_id,
            "bank_release": frame.release.release,
            "bank_commit": frame.release.bank_commit,
        },
    )
    await db.flush()
    started_row = await orchestrator.begin_after_frame(db, request.app.state, run)
    return ok(
        {
            **await _state(db, request, run),
            "started_stage_run_id": str(started_row.id) if started_row is not None else None,
        },
        "Writing frame confirmed",
    )
