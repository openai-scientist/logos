"""The writing of a Writing Workspace, followed and answered as the writing studio reads it
(``/writing/run/...``): a run of one stage, its events, its files and its questions. The writing
engine is in this process (``workspace.writing.host``); what it writes from is the package an
approved link handed on, or several approved studies (``writing_studies``)."""

from __future__ import annotations

import asyncio
import json
import mimetypes
from pathlib import PurePath
from typing import Any, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request, Response
from fastapi.responses import StreamingResponse
from logos_contract.artifacts.writing_bank import PLATFORM_WRITING_BANK_FRAME
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.ext.asyncio import AsyncSession

from management.composition import writing_studies
from management.core.errors import APIError
from management.core.responses import ApiResponse, ok
from management.core.sessions import (
    Principal,
    get_principal_without_touch,
    require_active_csrf,
    require_active_principal,
    require_origin,
)
from management.db.session import get_db
from management.research.writing_bank import frame as frames
from management.workspace import run_scope
from management.workspace.access import open_workspace
from management.workspace.models import Workspace
from management.workspace.record import append_record, study_reads, study_writes
from management.workspace.request_scope import bind_workspace_run
from management.workspace.writing import bridge, host, service, sources
from management.workspace.writing.routes import _view, _workspace

router = APIRouter(
    prefix="/projects/{project_id}/workspaces/{workspace_id}/writing", tags=["workspace writing"],
    dependencies=[Depends(bind_workspace_run)],
)  # fmt: skip
#: the same choice of a journal, by the writing's own id: the studio's chooser asks it there
frame_router = APIRouter(
    prefix="/projects/{project_id}/runs/{run_id}/writing-frame", tags=["workspace writing"]
)
Json = dict[str, Any]
#: how the studio names where a writing stands: of the run, of its stage
STANDS = {
    "waiting": ("running", "PENDING"), "writing": ("running", "RUNNING"),
    "paused": ("paused", "RUNNING"), "written": ("completed", "COMPLETED"),
    "stopped": ("stopped", "STOPPED"), "failed": ("failed", "FAILED"),
}  # fmt: skip
OVER = ("written", "stopped", "failed")
#: files a person downloads rather than reads on screen: never in the bundle
BINARY = (".pdf", ".zip", ".png", ".jpg", ".jpeg", ".doc", ".docx")
KINDS = {".pdf": "paper_pdf", ".tex": "paper_tex", ".png": "figure", ".svg": "figure"}
#: seconds between two looks for new events, and looks between two checks of who reads them
LOOK, CHECK_ACCESS = 1.0, 15


class DesignIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    design: str = Field(pattern=r"^rd\.[a-z0-9.-]{1,80}$")
    evidence_type: str | None = Field(default=None, pattern=r"^evt\.[a-z0-9.-]{1,80}$")


class FrameIn(BaseModel):
    """``designs``: the bank's design for each method the study's record leaves open."""

    model_config = ConfigDict(extra="forbid")
    journal_id: str = Field(min_length=1, max_length=64)
    context_id: str = Field(min_length=1, max_length=64)
    designs: dict[str, DesignIn] = Field(default_factory=dict)


class AnswerIn(BaseModel):
    """An answer to the question open now: one of its options, or, where the paper is shown for
    approval, ``approve`` or ``comment`` with what is to change."""

    model_config = ConfigDict(extra="forbid")
    action: Literal["answer", "approve", "comment"]
    option_id: str | None = Field(default=None, max_length=200)
    text: str | None = Field(default=None, max_length=8000)
    params: dict[str, Any] = Field(default_factory=dict)


class AcceptIn(BaseModel):
    selection: dict[str, list[str]] = Field(default_factory=dict)
    note: str | None = Field(default=None, max_length=2000)


async def _now(request: Request, workspace: Workspace) -> Json:
    """The writing of the Workspace (``host.view``); 404 when it started none."""
    async with study_reads(request.app.state, workspace.id) as reads:
        now = await host.view(request.app.state, reads, workspace)
    if now is None:
        raise APIError(404, "NOT_FOUND", "This Writing Workspace has not started writing")
    return now


async def read(
    project_id: UUID, workspace_id: UUID, request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> tuple[Workspace, Json]:  # fmt: skip
    workspace = await _workspace(db, principal, project_id, workspace_id, write=False)
    return workspace, await _now(request, workspace)


async def write(
    project_id: UUID, workspace_id: UUID, request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> tuple[Workspace, Json]:  # fmt: skip
    workspace = await _workspace(db, principal, project_id, workspace_id, write=True)
    return workspace, await _now(request, workspace)


Read, Write = Depends(read), Depends(write)


def _stage(now: Json) -> Json:
    key, gate = now["manuscript"], now["question"]
    return {
        "stage_run_id": key, "stage_key": "writing", "engine_key": "writing", "iteration": 1,
        "status": STANDS[now["state"]][1], "phase": now["phase"], "step_key": now["step"],
        "waiting_input": gate is not None, "open_gate": gate, "tokens_used": now["tokens"],
        "prior_stage_run_id": None, "previous_artifact_id": None,
        "failure": now["problem"] and {"message": now["problem"]},
        "created_at": now["started_at"], "finished_at": now["ended_at"],
    }  # fmt: skip


def _run(workspace: Workspace, now: Json) -> Json:
    key, source = now["manuscript"], now["source"]
    chosen = now["studies"]
    title = chosen["question"] if chosen else (source.get("package") or {}).get("title") or ""
    return {
        "id": key, "project_id": str(workspace.project_id), "label": f"RUN-{key[:4].upper()}",
        "title": title,
        "case": {"version": 1, "status": "settled", "context": "", "constraints": [],
                 "references": [], "domains": [], "dataset_version_id": None,
                 "intent": {"kind": "test_hypothesis", "text": title},
                 "problem": {"text": title, "source": "researcher"}},
        "status": STANDS[now["state"]][0], "pipeline_key": "writing_workspace",
        "interaction_mode": "light", "review_mode": "light", "auto_review": False, "iteration": 1,
        "current_stage": _stage(now), "last_seq": now["last_seq"], "created_by_user_id": now["by"],
        "dataset_id": None, "dataset_version_id": None, "dataset_version_number": None,
        "budget_usd": "0", "cost_usd": "0", "tokens_used": now["tokens"],
        "token_budget": host.MOST_TOKENS, "failure_message": now["problem"], "recovery": None,
        "created_at": now["asked_at"] or now["started_at"], "started_at": now["started_at"],
        "finished_at": now["ended_at"], "updated_at": now["ended_at"] or now["started_at"],
    }  # fmt: skip


def _file(now: Json, f: Json) -> Json:
    name = f["filename"]
    return {
        "id": f["file_id"], "run_id": now["manuscript"], "stage_run_id": now["manuscript"],
        "kind": KINDS.get(PurePath(name).suffix.lower(), "other"), "filename": name,
        "content_type": f["media_type"], "size_bytes": f["size_bytes"], "sha256": f["sha256"],
        "created_at": f["created_at"], "schema_id": f["schema"], "version": f["version"],
        "primary": f["primary"], "review_round": None,
    }  # fmt: skip


async def _handed_on(reads: AsyncSession, workspace: Workspace):
    """(the three documents, the locked plans, where they come from) of the package handed on."""
    package = await service.received(reads, workspace)
    if package is None:
        raise APIError(409, "NO_PACKAGE", "Accept an approved link from Execution first: the "
                       "paper is written from the package it hands on")  # fmt: skip
    found = await sources.package_at(
        reads, workspace.project_id, package["object_id"], package["version"]
    )
    known = await sources.recorded(reads, workspace.project_id, found)
    try:
        documents = await asyncio.to_thread(bridge.build, found["files"], **known)
    except bridge.BridgeRefused as error:
        raise APIError(422, "PACKAGE_NOT_WRITABLE", str(error)) from error
    return documents, bridge.locked_plans(found["files"]), {"package": service.source(package)}


async def _material(request: Request, principal: Principal, workspace: Workspace, studies):
    """(documents, plans, source, summary) of the studies chosen, or of the package handed on."""
    async with study_reads(request.app.state, workspace.id) as reads:
        if studies is None:
            documents, plans, source = await _handed_on(reads, workspace)
            return documents, plans, source, f"Writing a paper from “{source['package']['title']}”."
        documents, plans, source = await writing_studies.documents(
            reads, principal, workspace, studies
        )
    names = ", ".join(x.name for x in studies.studies)
    source = {**source, "studies": studies.model_dump(mode="json")}
    return documents, plans, source, f"Writing one paper from {len(studies.studies)} studies: " \
        f"{names}."  # fmt: skip


@router.post("/manuscript", status_code=202, response_model=ApiResponse[dict[str, Any]])
async def start_manuscript(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    body: writing_studies.StudiesIn | None = None,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Write a paper from the package handed on or, with ``body``, from the approved studies it
    names. Where the Platform has a Writing Bank it first waits for the journal
    (``/run/writing-frame``); then its steps go on by themselves and stop at its questions."""
    workspace = await _workspace(db, principal, project_id, workspace_id, write=True)
    documents, plans, source, summary = await _material(request, principal, workspace, body)
    user = principal.user.id
    if request.app.state.writing_bank.configured:
        spec = (documents[0].get("protocol") or {}).get("specification") or {}
        methods = (spec.get("classification") or {}).get("methods") or []
        await host.ask_journal(
            request.app.state, workspace, user, source=source, summary=summary,
            methods=list(dict.fromkeys(methods)),
            studies=None if body is None else body.model_dump(mode="json"),
        )  # fmt: skip
    else:
        await host.start(request.app.state, workspace, user, documents=documents, plans=plans,
                         source=source, summary=summary)  # fmt: skip
    return ok(await _view(request, workspace))


@router.get("/run", response_model=ApiResponse[dict[str, Any]])
async def get_writing(found=Read):
    """The writing of the Workspace, as a run."""
    return ok(_run(*found))


@router.get("/run/stages", response_model=ApiResponse[list[dict[str, Any]]])
async def list_writing_stages(found=Read):
    """Its one stage."""
    return ok([_stage(found[1])])


@router.post("/run/stages/{stage_run_id}/gates/{gate_id}", response_model=ApiResponse[dict])
async def answer_writing_question(
    stage_run_id: str, gate_id: str, body: AnswerIn, request: Request, found=Write,
    principal: Principal = Depends(require_active_csrf),
):  # fmt: skip
    """Answer the question the writing asks."""
    await host.answer(request.app.state, found[0], principal.user.id, gate_id, body.model_dump())
    return ok({"gate_id": gate_id, "status": "answered"})


@router.post("/run/stages/{stage_run_id}/accept", response_model=ApiResponse[dict[str, Any]])
async def accept_writing(
    stage_run_id: str, body: AcceptIn, request: Request, found=Write,
    principal: Principal = Depends(require_active_csrf),
):  # fmt: skip
    """The researcher takes the finished paper: kept on the record."""
    workspace, now = found
    if now["state"] != "written":
        raise APIError(409, "NOT_WRITTEN", "The paper is not written yet")
    async with study_writes(request.app.state, workspace.id) as writes:
        await append_record(
            writes, workspace.id, kind="writing.accepted", actor_kind="user",
            actor_user_id=principal.user.id,
            payload={"summary": "The researcher accepted the paper.", "note": body.note,
                     "manuscript": now["manuscript"]},
        )  # fmt: skip
    return ok(_stage(now))


@router.get("/run/artifacts", response_model=ApiResponse[list[dict[str, Any]]])
async def list_writing_files(
    schema_id: str | None = Query(default=None, alias="schema"),
    version: int | None = Query(default=None, ge=1),
    found=Read,
):
    """The files the writing made, every version."""
    now = found[1]
    asked = [f for f in now["files"] if schema_id in (None, f["schema"])]
    return ok([_file(now, f) for f in asked if version in (None, f["version"])])


async def _bytes(request: Request, f: Json) -> bytes:
    return b"".join([x async for x in request.app.state.file_store.open(f["storage_key"])])


@router.get("/run/artifacts/bundle", response_model=ApiResponse[list[dict[str, Any]]])
async def writing_files_bundle(
    request: Request,
    every: str = Query(default="", description="Names of which every version is sent"),
    found=Read,
):
    """The newest version of each text file with its content, in one answer: the studio opens a
    writing that has run for an hour without a hundred downloads."""
    now = found[1]
    wanted, picked = {n.strip() for n in every.split(",") if n.strip()}, {}
    for f in now["files"]:
        if not f["filename"].lower().endswith(BINARY):
            newest = f["filename"] if f["filename"] not in wanted else f["file_id"]
            picked[newest] = f
    return ok([{**_file(now, f), "content": (await _bytes(request, f)).decode("utf-8", "replace")}
               for f in picked.values()])  # fmt: skip


@router.get("/run/artifacts/{artifact_id}/download", response_class=Response)
async def download_writing_file(artifact_id: UUID, request: Request, found=Read) -> Response:
    """One file of the writing."""
    f = next((f for f in found[1]["files"] if f["file_id"] == str(artifact_id)), None)
    if f is None:
        raise APIError(404, "NOT_FOUND", "The paper has no such file")
    return Response(
        content=await _bytes(request, f),
        media_type=f["media_type"] or mimetypes.guess_type(f["filename"])[0],
        headers={"Content-Disposition": f'attachment; filename="{f["filename"]}"'},
    )


@router.get("/run/events", response_model=ApiResponse[list[dict[str, Any]]])
async def list_writing_events(
    request: Request,
    after: int = Query(default=0, ge=0),
    limit: int = Query(default=500, ge=1, le=1000),
    found=Read,
):
    """What the writing did, by its own numbering."""
    return ok(await host.events(request.app.state, found[1], after, limit))


@router.get("/run/events/stream", summary="The writing's events, live")
async def stream_writing_events(
    project_id: UUID, workspace_id: UUID, request: Request,
    after: int = Query(default=0, ge=0),
) -> StreamingResponse:  # fmt: skip
    if request.headers.get("Origin") is not None:
        require_origin(request)
    header = request.headers.get("Last-Event-ID") or ""
    start = int(header) if header.isdigit() else after

    async def opened() -> Workspace:
        async with study_reads(request.app.state, workspace_id) as db:
            principal = await get_principal_without_touch(request, db)
            found = await open_workspace(db, principal, project_id, workspace_id, write=False)
            service.ensure_writing(found)
            await db.commit()
            return found

    workspace = await opened()
    await _now(request, workspace)  # 404 before the stream opens

    async def sent():
        yield "retry: 3000\n\n"
        seq, looks = start, 0
        while True:
            looks += 1
            try:
                if looks % CHECK_ACCESS == 0:  # a member removed meanwhile receives nothing more
                    await opened()
                    yield ": keep-alive\n\n"
                now = await _now(request, workspace)
            except APIError as error:
                yield f'event: session-ended\ndata: {{"code":"{error.code}"}}\n\n'
                return
            page = await host.events(request.app.state, now, seq, 500)
            for e in page:
                seq = e["seq"]
                yield f"event: run-event\nid: {seq}\ndata: {json.dumps(e, default=_iso)}\n\n"
            if page:
                continue
            if now["state"] in OVER:
                yield f'event: run-ended\ndata: {{"status":"{STANDS[now["state"]][0]}"}}\n\n'
                return
            await asyncio.sleep(LOOK)

    return StreamingResponse(
        sent(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )  # fmt: skip


def _iso(value: Any) -> str:
    return value.isoformat()


@router.get("/run/pi/consultations", response_model=ApiResponse[list[dict[str, Any]]])
async def writing_consultations(found=Read):
    """None: a Workspace has no PI, its researcher answers every question."""
    return ok([])


@router.post("/run/pause", response_model=ApiResponse[dict[str, Any]])
async def pause_writing(request: Request, found=Write):
    """Pause the writing until ``resume``."""
    await host.pause(request.app.state, found[0])
    return ok(_run(found[0], await _now(request, found[0])))


@router.post("/run/resume", response_model=ApiResponse[dict[str, Any]])
async def resume_writing(
    request: Request, found=Write, principal: Principal = Depends(require_active_csrf)
):
    """Go on, from the step it was at, with a paper that was paused or that an outage ended."""
    workspace, now = found
    if now["state"] != "writing":
        async with study_reads(request.app.state, workspace.id) as reads:
            last = await host.last_of(reads, workspace)
        if last.kind == host.WAITS:
            raise APIError(409, "JOURNAL_NEEDED", "Choose the journal first")
        await host.go_on(request.app.state, workspace, principal.user.id, last.payload)
    return ok(_run(workspace, await _now(request, workspace)))


@router.post("/run/stop", response_model=ApiResponse[dict[str, Any]])
async def stop_writing(
    request: Request, found=Write, principal: Principal = Depends(require_active_csrf)
):
    """End the writing without a paper."""
    if found[1]["state"] not in OVER:
        await host.stop(request.app.state, found[0], principal.user.id)
    return ok(_run(found[0], await _now(request, found[0])))


@router.post("/run/sync", response_model=ApiResponse[dict[str, Any]])
async def sync_writing(found=Write):
    """Where the writing is: read from the engine on every request."""
    return ok(_run(*found))


# ---- the journal the paper is written to -------------------------------------------------------


async def _frame(request: Request, db: AsyncSession, now: Json) -> Json:
    bank, waits = request.app.state.writing_bank, now["state"] == "waiting"
    return {
        "required": bank.configured, "awaiting": waits, "frame": now["source"].get("journal"),
        # asked only while the journal is still to be chosen
        "open_methods": await frames.open_methods(bank, now["methods"]) if waits else [],
    }  # fmt: skip


async def _choose(request, principal, db: AsyncSession, workspace: Workspace, body: FrameIn):
    """Take the bank's snapshot for the journal chosen and start the writing on it."""
    async with study_reads(request.app.state, workspace.id) as reads:
        last = await host.last_of(reads, workspace)
    now = await _now(request, workspace)
    if now["state"] != "waiting":
        raise APIError(409, "WRITING_FRAME_LOCKED", "A paper keeps the journal it was started "
                       "with. Start a new one to write to another journal")  # fmt: skip
    frame = await frames.capture(
        request.app.state.writing_bank, db, body.journal_id, body.context_id,
        {k: v.model_dump() for k, v in body.designs.items()},
    )  # fmt: skip
    await db.commit()
    studies = last.payload["studies"]
    documents, plans, source, summary = await _material(
        request, principal, workspace,
        studies and writing_studies.StudiesIn.model_validate(studies),
    )  # fmt: skip
    source["journal"] = frames.frame_view(frame, now["manuscript"])
    await host.start(
        request.app.state, workspace, principal.user.id, documents=documents, plans=plans,
        source=source, summary=summary, key=now["manuscript"],
        extra={PLATFORM_WRITING_BANK_FRAME: frame.model_dump(mode="json", by_alias=True)},
    )  # fmt: skip
    after = await _frame(request, db, await _now(request, workspace))
    return ok({**after, "started_stage_run_id": now["manuscript"]})


@router.get("/run/writing-frame", response_model=ApiResponse[dict[str, Any]])
async def get_writing_journal(
    request: Request, found=Read, db: AsyncSession = Depends(get_db, scope="function")
):
    """The journal the paper is written to, and whether the writing waits for one."""
    return ok(await _frame(request, db, found[1]))


@router.put("/run/writing-frame", response_model=ApiResponse[dict[str, Any]])
async def put_writing_journal(
    body: FrameIn, request: Request, found=Write,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
):  # fmt: skip
    """Choose the journal and research context: the writing that waited starts."""
    return await _choose(request, principal, db, found[0], body)


async def _by_run(
    request, principal, db: AsyncSession, project_id: UUID, run_id: UUID, write: bool
):
    async with study_reads(request.app.state) as reads:
        row = await host.waiting_of(reads, project_id, str(run_id))
    if row is None:
        raise APIError(404, "NOT_FOUND", "No writing of this project chose a journal here")
    run_scope.requested_run.set((row.workspace_id, row.payload["run_id"]))
    return await _workspace(db, principal, project_id, row.workspace_id, write=write)


@frame_router.get("", response_model=ApiResponse[dict[str, Any]])
async def get_run_frame(
    project_id: UUID, run_id: UUID, request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
):  # fmt: skip
    workspace = await _by_run(request, principal, db, project_id, run_id, False)
    return ok(await _frame(request, db, await _now(request, workspace)))


@frame_router.put("", response_model=ApiResponse[dict[str, Any]])
async def put_run_frame(
    project_id: UUID, run_id: UUID, body: FrameIn, request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
):  # fmt: skip
    workspace = await _by_run(request, principal, db, project_id, run_id, True)
    return await _choose(request, principal, db, workspace, body)


@router.get("/studies", response_model=ApiResponse[list[dict[str, Any]]])
async def list_studies(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[dict[str, Any]]]:
    """The approved studies a paper of this Workspace may be written from."""
    workspace = await _workspace(db, principal, project_id, workspace_id, write=False)
    async with study_reads(request.app.state, workspace.id) as reads:
        return ok(await writing_studies.listed(reads, principal, workspace))


@router.post("/studies/check", response_model=ApiResponse[dict[str, Any]])
async def check_studies(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    body: writing_studies.ChosenIn,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Whether the studies chosen make one paper, what they share, and which approved study of
    the same comparison is not among them. Nothing is started."""
    workspace = await _workspace(db, principal, project_id, workspace_id, write=False)
    async with study_reads(request.app.state, workspace.id) as reads:
        return ok(await writing_studies.checked(reads, principal, workspace, body))
