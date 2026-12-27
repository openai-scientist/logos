"""The writing of a Writing Workspace, read and answered through the Workspace.

The writing engine writes the paper as it writes a pipeline's writing stage; the Workspace holds
it. Its reads (the writing's state, its steps, the files each step published, its events, live
or by page) and its answers (to each question the writing asks) are routes of the Workspace, in
the shape the writing studio reads, so the studio follows a Workspace's writing as it followed a
run's: only the path differs. Who may read or answer is decided by the Workspace; the writing it
reads is the one the Workspace started (its last ``writing.manuscript`` record), never one a
client names. Each question the writing asks and each answer given to it is written to the
Workspace's record (``writing.asked``, ``writing.answered``), as every Workspace keeps what its
researcher decided; the paper's completion is recorded once (``writing.finished``)."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import get_project
from management.composition import manuscript, writing_studies
from management.core.errors import APIError
from management.core.responses import ApiResponse, ok
from management.core.sessions import Principal, require_active_csrf, require_active_principal
from management.db.session import get_db
from management.infra.file_store import FileStore, get_file_store
from management.research.models import RunArtifact, StageRun
from management.research.platform_settings import load_platform_settings
from management.research.project_budget import ensure_can_start_run, ensure_within_budget
from management.research.router import run_artifacts, run_pi, run_stages, runs, writing_frames
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import append_record, study_reads, study_writes
from management.workspace.writing import bridge, service
from management.workspace.writing.routes import _view, _workspace

router = APIRouter(
    prefix="/projects/{project_id}/workspaces/{workspace_id}/writing", tags=["workspace writing"]
)

ASKED = "writing.asked"
ANSWERED = "writing.answered"
FINISHED = "writing.finished"
ACCEPTED = "writing.accepted"
#: The stage states that end a writing.
ENDED = ("COMPLETED", "ACCEPTED", "FAILED", "STOPPED")


async def _writing(
    request: Request, db: AsyncSession, principal: Principal, project_id: UUID,
    workspace_id: UUID, *, write: bool = False,
) -> tuple[Workspace, UUID]:  # fmt: skip
    """The Workspace and the writing it started; 404 when it started none."""
    workspace = await _workspace(db, principal, project_id, workspace_id, write=write)
    async with study_reads(request.app.state, workspace.id) as reads:
        state = await service.state_of(reads, workspace)
    started = state.get("manuscript") or {}
    if not started.get("run_id"):
        raise APIError(404, "NOT_FOUND", "This Writing Workspace has not started writing")
    return workspace, UUID(str(started["run_id"]))


async def sync(request: Request, db: AsyncSession, workspace: Workspace, run_id: UUID) -> None:
    """Write to the Workspace's record what the writing asks now and whether it ended, once each:
    the question open on its stage (``writing.asked``) and the end of the writing."""
    stage = await db.scalar(
        select(StageRun)
        .where(StageRun.research_run_id == run_id)
        .order_by(StageRun.created_at.desc())
        .limit(1)
    )
    if stage is None:
        return
    gate = stage.open_gate or None
    async with study_writes(request.app.state, workspace.id) as writes:
        held = list(
            await writes.scalars(
                select(StudyRecord).where(
                    StudyRecord.workspace_id == workspace.id,
                    StudyRecord.kind.in_((ASKED, FINISHED)),
                )
            )
        )
        asked = {
            (str((r.payload or {}).get("stage_run_id")), str((r.payload or {}).get("gate_id")))
            for r in held
            if r.kind == ASKED
        }
        finished = any(
            r.kind == FINISHED and (r.payload or {}).get("run_id") == str(run_id) for r in held
        )
        if gate and (str(stage.id), str(gate.get("gate_id"))) not in asked:
            await append_record(
                writes, workspace.id, kind=ASKED,
                payload={
                    "summary": _short(gate.get("prompt") or gate.get("header") or "A question"),
                    "run_id": str(run_id), "stage_run_id": str(stage.id),
                    "gate_id": gate.get("gate_id"), "kind": gate.get("kind"),
                    "step": gate.get("step_key"), "prompt": gate.get("prompt"),
                    "options": [
                        {"id": o.get("option_id"), "label": o.get("label")}
                        for o in gate.get("options") or []
                    ],
                    "recommended": gate.get("default_option_id"),
                },
                actor_kind="system", actor_user_id=None, actor_label="writing",
            )  # fmt: skip
        if stage.status in ENDED and not finished:
            await append_record(
                writes,
                workspace.id,
                kind=FINISHED,
                payload={
                    "summary": f"The writing ended: {stage.status.lower()}.",
                    "run_id": str(run_id),
                    "status": stage.status,
                    "failure": stage.failure,
                },  # fmt: skip
                actor_kind="system",
                actor_user_id=None,
                actor_label="writing",
            )


def _short(text: Any, limit: int = 300) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


@router.post("/manuscript", status_code=201, response_model=ApiResponse[dict[str, Any]])
async def start_manuscript(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    body: writing_studies.StudiesIn | None = None,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Write the paper with the writing engine: the pinned research package is turned into the
    engine's three inputs (``bridge``) and a manuscript run starts on them. With ``body``, the
    paper is written from the approved studies it names (``writing_studies``)."""
    workspace = await _workspace(db, principal, project_id, workspace_id, write=True)
    if body is not None:
        async with study_reads(request.app.state, workspace.id) as reads:
            (erp, case, evidence), plans, origin = await writing_studies.documents(
                reads, principal, workspace, body
            )
        summary = f"The writing engine started on {len(body.studies)} studies: " + (
            ", ".join(x.name for x in body.studies) + "."
        )
    else:
        async with study_reads(request.app.state, workspace.id) as reads:
            package = await service.package_of(reads, workspace)
            if package is not None:
                known = await service.recorded(reads, workspace.project_id, package)
        if package is None:
            raise APIError(409, "NO_PACKAGE", "Accept a research package from Execution first")
        try:
            erp, case, evidence = bridge.build(package["files"], **known)
        except bridge.BridgeRefused as error:
            raise APIError(422, "PACKAGE_NOT_WRITABLE", str(error)) from error
        plans = bridge.locked_plans(package["files"])
        origin = {"package_object_id": package["object_id"],
                  "package_version": package["version"],
                  "package_sha256": package["sha256"]}  # fmt: skip
        summary = "The writing engine started on the research package."
    project = await get_project(db, project_id)
    await ensure_within_budget(db, project_id)
    await ensure_can_start_run(db, principal.user.id)
    platform = await load_platform_settings(db)
    origin |= {"workspace_id": workspace.id}
    run = await manuscript.start(
        db, request.app.state, project=project, user_id=principal.user.id, erp=erp, case=case,
        evidence=evidence, token_budget=int(platform.run_max_token_budget),
        package=origin, plans=plans,
    )  # fmt: skip
    await db.commit()
    async with study_writes(request.app.state, workspace.id) as writes:
        await append_record(
            writes, workspace.id, kind=service.MANUSCRIPT,
            payload={"summary": summary, "run_id": str(run.id),
                     "package": {k: str(v) for k, v in origin.items()},
                     **({"studies": body.model_dump(mode="json")} if body is not None else {})},
            actor_kind="user", actor_user_id=principal.user.id,
        )  # fmt: skip
    return ok({"run_id": str(run.id), **(await _view(request, workspace))})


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


@router.get("/run", summary="The writing of the Workspace, as a run item")
async def get_writing(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
):
    workspace, run_id = await _writing(request, db, principal, project_id, workspace_id)
    await sync(request, db, workspace, run_id)
    return await runs.get_run_route(project_id, run_id, request, principal, db)


@router.get("/run/stages", summary="The steps of the writing, as stage runs")
async def list_writing_stages(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    iteration: int | None = Query(default=None, ge=1),
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
):
    _, run_id = await _writing(request, db, principal, project_id, workspace_id)
    return await run_stages.list_stages(project_id, run_id, request, iteration, principal, db)


@router.post(
    "/run/stages/{stage_run_id}/gates/{gate_id}", summary="Answer the question the writing asks"
)
async def answer_writing_question(
    project_id: UUID,
    workspace_id: UUID,
    stage_run_id: UUID,
    gate_id: str,
    body: run_stages.GateAnswerIn,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
):
    workspace, run_id = await _writing(request, db, principal, project_id, workspace_id, write=True)
    await sync(request, db, workspace, run_id)  # the question is on record before its answer
    answered = await run_stages.answer_stage_gate(
        project_id, run_id, stage_run_id, gate_id, body, request, principal, db
    )
    async with study_writes(request.app.state, workspace.id) as writes:
        await append_record(
            writes,
            workspace.id,
            kind=ANSWERED,
            payload={
                "summary": f"Answered: {body.option_id or body.action}",
                "run_id": str(run_id),
                "stage_run_id": str(stage_run_id),
                "gate_id": gate_id,
                "action": body.action,
                "option_id": body.option_id,
                "text": body.text,
            },  # fmt: skip
            actor_kind="user",
            actor_user_id=principal.user.id,
        )
    return answered


@router.post("/run/stages/{stage_run_id}/accept", summary="Accept the finished paper")
async def accept_writing(
    project_id: UUID,
    workspace_id: UUID,
    stage_run_id: UUID,
    body: run_stages.AcceptIn,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
):
    """The researcher takes the paper the writing finished: the writing ends, and the Workspace
    may start another on a newer package (a finished writing left unaccepted kept the project's
    run open, so no other could start)."""
    workspace, run_id = await _writing(request, db, principal, project_id, workspace_id, write=True)
    accepted = await run_stages.accept(
        project_id, run_id, stage_run_id, body, request, principal, db
    )
    async with study_writes(request.app.state, workspace.id) as writes:
        await append_record(
            writes,
            workspace.id,
            kind=ACCEPTED,
            payload={
                "summary": "The researcher accepted the paper.",
                "run_id": str(run_id),
                "stage_run_id": str(stage_run_id),
                "note": body.note,
            },
            actor_kind="user",
            actor_user_id=principal.user.id,
        )
    return accepted


@router.get("/run/artifacts", summary="The files the writing published")
async def list_writing_files(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    stage_run_id: UUID | None = None,
    schema_id: str | None = Query(default=None, alias="schema"),
    version: int | None = Query(default=None, ge=1),
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
):
    _, run_id = await _writing(request, db, principal, project_id, workspace_id)
    return await run_artifacts.list_run_artifacts(
        project_id, run_id, stage_run_id, schema_id, version, principal, db
    )


#: Files a person downloads rather than reads on screen: never sent in the bundle.
BINARY = (".pdf", ".zip", ".png", ".jpg", ".jpeg", ".doc", ".docx")


@router.get("/run/artifacts/bundle", summary="The text files of the writing, in one answer")
async def writing_files_bundle(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    every: str = Query(
        default="", description="File names, comma-separated, of which every version is sent"
    ),
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
    store: FileStore = Depends(get_file_store),
):
    """What the studio reads when it opens a writing, at once: the newest version of each text
    file (every version of the names in ``every``, which each hold one part of the paper), with
    its content. Opening a writing that has run for an hour then reads one answer, not a hundred
    downloads, and draws where the writing is instead of replaying it."""
    _, run_id = await _writing(request, db, principal, project_id, workspace_id)
    wanted = {n.strip() for n in every.split(",") if n.strip()}
    rows = list(
        await db.scalars(
            select(RunArtifact)
            .where(RunArtifact.run_id == run_id)
            .order_by(RunArtifact.filename, RunArtifact.version.desc().nullslast())
        )
    )
    picked, seen = [], set()
    for a in rows:
        if a.filename.lower().endswith(BINARY):
            continue
        if a.filename not in wanted and a.filename in seen:
            continue
        seen.add(a.filename)
        picked.append(a)
    out = []
    for a in picked:
        body = b"".join([chunk async for chunk in store.open(a.storage_key)])
        out.append(
            {
                "id": str(a.id), "run_id": str(a.run_id), "kind": a.kind, "filename": a.filename,
                "content_type": a.content_type, "size_bytes": a.size_bytes, "sha256": a.sha256,
                "created_at": a.created_at.isoformat(),
                "stage_run_id": str(a.stage_run_id) if a.stage_run_id else None,
                "schema_id": a.schema_id, "version": a.version, "primary": a.is_primary,
                "review_round": a.review_round, "content": body.decode("utf-8", "replace"),
            }
        )  # fmt: skip
    return ok(out)


@router.get("/run/artifacts/{artifact_id}/download", summary="One file the writing published")
async def download_writing_file(
    project_id: UUID,
    workspace_id: UUID,
    artifact_id: UUID,
    request: Request,
    original: bool = Query(False),
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
    store: FileStore = Depends(get_file_store),
):
    _, run_id = await _writing(request, db, principal, project_id, workspace_id)
    return await run_artifacts.download_run_artifact(
        project_id, run_id, artifact_id, request, original, principal, db, store
    )


@router.get("/run/events", summary="The writing's events, by page")
async def list_writing_events(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    after: int = Query(default=0, ge=0),
    limit: int = Query(default=500, ge=1, le=1000),
    stage_run_id: UUID | None = None,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
):
    workspace, run_id = await _writing(request, db, principal, project_id, workspace_id)
    await sync(request, db, workspace, run_id)
    return await runs.get_run_events(project_id, run_id, after, limit, stage_run_id, principal, db)


@router.get("/run/events/stream", summary="The writing's events, live")
async def stream_writing_events(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    after: int | None = Query(default=None, ge=0),
    stage_run_id: UUID | None = None,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
):
    _, run_id = await _writing(request, db, principal, project_id, workspace_id)
    await db.close()  # the stream opens its own sessions, page by page
    return await runs.stream_run_events(project_id, run_id, request, after, stage_run_id)


@router.get("/run/pi/consultations", summary="The PI's consultations during the writing")
async def writing_consultations(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
):
    _, run_id = await _writing(request, db, principal, project_id, workspace_id)
    return await run_pi.consultations(project_id, run_id, principal, db)


@router.get("/run/writing-frame", summary="The journal the paper is written for")
async def get_writing_journal(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
):
    _, run_id = await _writing(request, db, principal, project_id, workspace_id)
    return await writing_frames.get_run_frame(project_id, run_id, request, principal, db)


@router.put("/run/writing-frame", summary="Choose the journal the paper is written for")
async def put_writing_journal(
    project_id: UUID,
    workspace_id: UUID,
    body: writing_frames.FrameIn,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
):
    workspace, run_id = await _writing(request, db, principal, project_id, workspace_id, write=True)
    chosen = await writing_frames.put_run_frame(project_id, run_id, body, request, principal, db)
    async with study_writes(request.app.state, workspace.id) as writes:
        await append_record(
            writes,
            workspace.id,
            kind="writing.journal",
            payload={
                "summary": f"The paper is written for {body.journal_id}.",
                "run_id": str(run_id),
                "journal_id": body.journal_id,
                "context_id": body.context_id,
            },  # fmt: skip
            actor_kind="user",
            actor_user_id=principal.user.id,
        )
    return chosen


@router.post("/run/pause", summary="Pause the writing")
async def pause_writing(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
):
    _, run_id = await _writing(request, db, principal, project_id, workspace_id, write=True)
    return await runs.pause_run(project_id, run_id, request, principal, db)


@router.post("/run/resume", summary="Resume the writing")
async def resume_writing(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
):
    _, run_id = await _writing(request, db, principal, project_id, workspace_id, write=True)
    return await runs.resume_run(project_id, run_id, request, principal, db)


@router.post("/run/stop", summary="Stop the writing")
async def stop_writing(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    body: runs.StopIn | None = None,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
):
    workspace, run_id = await _writing(request, db, principal, project_id, workspace_id, write=True)
    stopped = await runs.stop_run(project_id, run_id, request, body, principal, db)
    await sync(request, db, workspace, run_id)
    return stopped


@router.post("/run/sync", summary="Ask the writing engine for the writing's current state")
async def sync_writing(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
):
    workspace, run_id = await _writing(request, db, principal, project_id, workspace_id, write=True)
    synced = await runs.sync_run(project_id, run_id, request, principal, db)
    await sync(request, db, workspace, run_id)
    return synced
