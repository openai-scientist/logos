import json
import logging
from uuid import UUID, uuid4

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from logos_contract import ArtifactMeta, EventBatch
from pydantic import ValidationError
from sqlalchemy import or_, select

from management.audit.service import record_audit
from management.core.engine_auth import require_engine_service
from management.core.errors import APIError
from management.datasets.dataset_ingest import dataset_is_local, media_type_for
from management.datasets.governance import ensure_data_use
from management.datasets.models import DatasetVersion
from management.db.session import get_db
from management.infra.file_store import attachment_headers, safe_filename
from management.projects.models import ProjectFile
from management.research import gateway
from management.research.healing import FAILURE_EVENT_CONFLICT
from management.research.models import ResearchRun, RunArtifact, RunEvent, StageRun
from management.research.orchestrator import (
    answer_gate_for_researcher,
    apply_engine_event,
    engine_action_safely,
    mark_engine_run_lost,
)
from management.research.pi.service import flush_consultations, pi_active
from management.research.stage_runs import append_run_event

# A stage run in one of these states is over: its engine no longer reads the run's inputs.
CLOSED_STAGE_STATUSES = ("ACCEPTED", "SUPERSEDED", "STOPPED", "FAILED")


logger = logging.getLogger("management.research")

router = APIRouter(
    prefix="/internal/engines",
    tags=["engine callbacks"],
    dependencies=[Depends(require_engine_service)],
)


CLOSED_STAGE = frozenset({"SUPERSEDED", "STOPPED", "FAILED"})
STAGE_CLOSED_BODY = {"code": "STAGE_CLOSED", "message": "Stage run is closed"}


async def locked_stage(db, engine_key, stage_run_id, *, allow_closed=False):
    stage = await db.scalar(
        select(StageRun).where(StageRun.id == stage_run_id, StageRun.engine_key == engine_key)
    )
    if stage is None:
        raise APIError(404, "NOT_FOUND", "Stage run was not found")
    run = await db.scalar(
        select(ResearchRun)
        .where(ResearchRun.id == stage.research_run_id)
        .with_for_update()
        .execution_options(populate_existing=True)
    )
    stage = await db.scalar(
        select(StageRun)
        .where(StageRun.id == stage_run_id)
        .with_for_update()
        .execution_options(populate_existing=True)
    )
    # the project may be deleted between the two reads: its run and stage rows are then gone
    if run is None or stage is None:
        raise APIError(404, "NOT_FOUND", "Stage run was not found")
    if stage.status in CLOSED_STAGE and not allow_closed:
        raise APIError(409, "STAGE_CLOSED", "Stage run is closed")
    return run, stage


async def _cancel_quietly(app_state, engine_key: str, engine_run_id: str | None) -> None:
    """Stop the engine run of a stage the Platform failed; an ended or unknown run is fine."""
    if not engine_run_id:
        return
    try:
        await gateway.cancel(app_state, engine_key, engine_run_id)
    except Exception:  # noqa: BLE001 - the stage is already failed; the sweep retries nothing
        logger.warning("Engine run %s could not be cancelled", engine_run_id, exc_info=True)


def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


async def _replay_differs(db, stage, event) -> bool:
    """A resent event must match the one stored under its sequence number."""
    stored = await db.scalar(
        select(RunEvent).where(
            RunEvent.stage_run_id == stage.id, RunEvent.source_seq == event.source_seq
        )
    )
    if stored is None:
        return False
    return stored.type != event.type or _canonical(stored.payload) != _canonical(event.payload)


@router.post("/{engine_key}/runs/{stage_run_id}/events")
async def events(
    engine_key: str,
    stage_run_id: UUID,
    body: EventBatch,
    request: Request,
    background: BackgroundTasks,
    db=Depends(get_db, scope="function"),
):
    run, stage = await locked_stage(db, engine_key, stage_run_id, allow_closed=True)
    # A closed stage still books the tokens its engine spent before it stopped: the cost events
    # at the head of a batch are taken, and the rest is refused as closed.
    closed = stage.status in CLOSED_STAGE
    refused_rest = False
    delivered = stage.last_source_seq
    accepted, skipped, actions = [], 0, []
    for event in body.events:
        if event.source_seq <= delivered:
            if closed and await _replay_differs(db, stage, event):
                return JSONResponse(status_code=409, content=STAGE_CLOSED_BODY)  # already ended
            if await _replay_differs(db, stage, event):
                # The same sequence number with other content: the stream is not trusted, so
                # nothing of the batch is taken and the difference is recorded.
                record_audit(
                    db,
                    actor_user_id=None,
                    action="engine.event_conflict",
                    resource_type="stage_run",
                    resource_id=stage.id,
                    project_id=run.project_id,
                    outcome="denied",
                    error_code="EVENT_CONFLICT",
                    details={"engine_key": engine_key, "source_seq": event.source_seq},
                )
                failure = {
                    "code": FAILURE_EVENT_CONFLICT,
                    "message": f"The engine sent event {event.source_seq} again with other "
                    "content, so this stage's record cannot be trusted. Start the stage again "
                    "with rerun.",
                }
                engine_run_id = stage.engine_run_id
                await mark_engine_run_lost(db, request.app.state, run.id, stage.id, failure=failure)
                background.add_task(_cancel_quietly, request.app.state, engine_key, engine_run_id)
                return JSONResponse(
                    status_code=409,
                    content={
                        "code": "EVENT_CONFLICT",
                        "message": "An event with this sequence number was delivered with "
                        "other content",
                        "delivered_seq": stage.last_source_seq,
                    },
                )
            skipped += 1
        elif event.source_seq != delivered + 1:
            return JSONResponse(
                status_code=409,
                content={
                    "code": "EVENT_GAP",
                    "message": "Event sequence has a gap",
                    "delivered_seq": stage.last_source_seq,
                },
            )
        elif closed and event.type != "run.cost":
            refused_rest = True
            break
        else:
            accepted.append(event)
            delivered = event.source_seq
    if closed and not accepted:
        return JSONResponse(status_code=409, content=STAGE_CLOSED_BODY)
    for event in accepted:
        append_run_event(
            db,
            run,
            stage,
            event.type,
            event.payload,
            actor=event.actor,
            source_seq=event.source_seq,
            envelope=event,
        )
        action = await apply_engine_event(db, stage, event, request.app.state)
        if action:
            actions.append(action)
        stage.last_source_seq = event.source_seq
    await db.flush()
    if closed:
        return (
            JSONResponse(status_code=409, content=STAGE_CLOSED_BODY)
            if refused_rest
            else {
                "accepted": len(accepted),
                "skipped": skipped,
            }
        )
    if accepted and pi_active(request.app.state, run):
        await flush_consultations(db, request.app.state, run.id)
    if "pause" in actions:
        background.add_task(engine_action_safely, request.app.state, stage.id, "pause")
    elif "resume" in actions:
        background.add_task(engine_action_safely, request.app.state, stage.id, "resume")
    elif "auto_answer" in actions and stage.open_gate:
        background.add_task(
            answer_gate_for_researcher,
            request.app.state,
            stage.id,
            stage.open_gate["gate_id"],
        )
    return {"accepted": len(accepted), "skipped": skipped}


@router.post("/{engine_key}/runs/{stage_run_id}/artifacts", status_code=201)
async def artifacts(
    engine_key: str,
    stage_run_id: UUID,
    request: Request,
    meta: str = Form(...),
    file: UploadFile = File(...),
    db=Depends(get_db, scope="function"),
):
    try:
        descriptor = ArtifactMeta.model_validate_json(meta)
    except ValidationError:
        raise APIError(422, "VALIDATION_ERROR", "Invalid artifact metadata") from None
    run, stage = await locked_stage(db, engine_key, stage_run_id)
    existing = await db.scalar(
        select(RunArtifact).where(
            RunArtifact.stage_run_id == stage.id,
            RunArtifact.schema_id == descriptor.schema_id,
            RunArtifact.version == descriptor.version,
        )
    )
    if existing is None and (
        stage.phase == "published" or stage.status in {"COMPLETED", "ACCEPTED"}
    ):
        raise APIError(409, "STAGE_CLOSED", "Stage run is published")
    filename = safe_filename(descriptor.filename, "artifact")
    key = f"runs/{run.id}/stages/{stage.id}/{uuid4().hex}/{filename}"

    async def chunks():
        while chunk := await file.read(64 * 1024):
            yield chunk

    store = request.app.state.file_store
    try:
        stored = await store.put(key, chunks())
    finally:
        await file.close()
    if stored.sha256.lower() != descriptor.sha256.lower():
        await store.delete(key)
        raise APIError(422, "SHA256_MISMATCH", "Artifact hash does not match")
    if existing is not None:
        await store.delete(key)
        if existing.sha256 != stored.sha256:
            raise APIError(409, "ARTIFACT_CONFLICT", "Artifact version is immutable")
        return {"artifact_id": str(existing.id)}
    artifact = RunArtifact(
        run_id=run.id,
        stage_run_id=stage.id,
        schema_id=descriptor.schema_id,
        version=descriptor.version,
        is_primary=descriptor.primary,
        review_round=descriptor.review_round,
        artifact_metadata=descriptor.metadata,
        kind="other",
        filename=filename,
        content_type=descriptor.media_type,
        storage_key=key,
        size_bytes=stored.size_bytes,
        sha256=stored.sha256,
    )
    db.add(artifact)
    await db.flush()
    return {"artifact_id": str(artifact.id)}


@router.get("/{engine_key}/artifacts/{artifact_id}")
async def download(
    engine_key: str, artifact_id: UUID, request: Request, db=Depends(get_db, scope="function")
):
    artifact = await db.get(RunArtifact, artifact_id)
    if (
        artifact is None
        or await db.scalar(
            select(StageRun.id)
            .where(StageRun.research_run_id == artifact.run_id, StageRun.engine_key == engine_key)
            .limit(1)
        )
        is None
    ):
        raise APIError(404, "NOT_FOUND", "Artifact was not found")
    store = request.app.state.file_store
    if not await store.exists(artifact.storage_key):
        raise APIError(404, "NOT_FOUND", "Artifact was not found")
    await db.commit()
    return StreamingResponse(
        store.open(artifact.storage_key),
        media_type=artifact.content_type,
        headers={
            **attachment_headers(artifact.filename),
            "Content-Length": str(artifact.size_bytes),
        },
    )


@router.get("/{engine_key}/files/{file_id}")
async def download_documentation(
    engine_key: str, file_id: UUID, request: Request, db=Depends(get_db, scope="function")
):
    """A project file, for an engine with an open stage in a run that names it as documentation."""
    row = await db.get(ProjectFile, file_id)
    open_runs = (
        await db.scalars(
            select(ResearchRun)
            .join(StageRun, StageRun.research_run_id == ResearchRun.id)
            .where(
                ResearchRun.project_id == row.project_id,
                StageRun.engine_key == engine_key,
                StageRun.status.not_in(CLOSED_STAGE_STATUSES),
            )
        )
        if row is not None
        else ()
    )
    store = request.app.state.file_store
    if (
        row is None
        or not any(str(file_id) in run.documentation_file_ids for run in open_runs)
        or not await store.exists(row.storage_key)
    ):
        raise APIError(404, "NOT_FOUND", "File was not found")
    await db.commit()
    return StreamingResponse(
        store.open(row.storage_key),
        media_type=row.content_type,
        headers={
            **attachment_headers(row.original_filename),
            "Content-Length": str(row.size_bytes),
        },
    )


@router.get("/{engine_key}/datasets/{version_id}")
async def download_dataset(
    engine_key: str, version_id: UUID, request: Request, db=Depends(get_db, scope="function")
):
    """The stored file of a dataset version, for an engine with an open stage in a run that uses
    it as its dataset or as its validation file."""
    version = await db.get(DatasetVersion, version_id)
    project_id = None
    if version is not None:
        project_id = await db.scalar(
            select(ResearchRun.project_id)
            .join(StageRun, StageRun.research_run_id == ResearchRun.id)
            .where(
                or_(
                    ResearchRun.dataset_version_id == version_id,
                    ResearchRun.validation_dataset_version_id == version_id,
                ),
                StageRun.engine_key == engine_key,
                StageRun.status.not_in(CLOSED_STAGE_STATUSES),
            )
            .limit(1)
        )
    if project_id is None:
        raise APIError(404, "NOT_FOUND", "Dataset version was not found")
    await ensure_data_use(db, project_id, version.dataset_id)
    if version.storage == "local":
        raise dataset_is_local()
    store = request.app.state.file_store
    if not await store.exists(version.storage_key):
        raise APIError(404, "NOT_FOUND", "Dataset version was not found")
    await db.commit()
    return StreamingResponse(
        store.open(version.storage_key),
        media_type=media_type_for(version.original_filename),
        headers={
            **attachment_headers(version.original_filename),
            "Content-Length": str(version.size_bytes),
        },
    )
