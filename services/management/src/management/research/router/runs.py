import asyncio
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import StreamingResponse
from logos_contract import Intent, InteractionMode, Reference, ResearchCase
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import (
    ensure_writable_project,
    lock_project_scope,
    require_project_access,
)
from management.audit.service import record_audit
from management.configuration.store import head, snapshot_of
from management.core.config import Settings
from management.core.errors import APIError
from management.core.responses import ApiResponse, ErrorResponse, ok, paginated
from management.core.sessions import (
    Principal,
    get_principal,
    require_active_csrf,
    require_active_principal,
    require_origin,
)
from management.datasets.governance import ensure_data_use
from management.datasets.models import Dataset, DatasetVersion
from management.datasets.service import require_dataset_reader
from management.db.session import get_db
from management.projects.models import Project, ProjectFile
from management.projects.settings_service import get_snapshot
from management.research import gateway
from management.research.admission import resolve
from management.research.case import CONFIRMATORY_INTENTS, new_case
from management.research.case import title as case_title
from management.research.engines.client import EngineRejected, EngineUnavailable
from management.research.healing import recoveries_for, recovery_for
from management.research.models import (
    ACTIVE_RUN_STATUSES,
    FINISHED_RUN_STATUSES,
    ResearchRun,
    RunEvent,
    RunGate,
    StageRun,
)
from management.research.orchestrator import (
    build_resume_request,
    current_stage,
    engine_capabilities,
    engine_pause_resume,
    raise_run_budget,
    run_advice,
    start_research_run,
    stop_research_run,
    sync_stage_with_engine,
    transition,
)
from management.research.pi.service import flush_consultations, mark_overridden, run_active
from management.research.platform_settings import load_platform_settings
from management.research.project_budget import ensure_can_start_run, ensure_within_budget
from management.research.quality import run_quality
from management.research.run_event_stream import RunEventHub, event_item, run_events_changed
from management.research.sample_input import sample_artifacts, sample_case, starts_from_results
from management.research.schemas.runs import (
    RUN_ERRORS,
    ConfigSnapshotItem,
    GateAnswer,
    RunCreate,
    RunEventItem,
    RunItem,
    RunStatus,
)
from management.research.service import (
    _item as _base_item,
)
from management.research.service import (
    _run_item,
    _run_query,
    apply_run_status,
    gate_answer_summary,
    get_run,
)
from management.research.stage_runs import append_run_event, sync_run_status

logger = logging.getLogger(__name__)


router = APIRouter(prefix="/projects/{project_id}/runs", tags=["runs"])


async def _item(db: AsyncSession, run: ResearchRun, app_state) -> RunItem:
    item = await _base_item(db, run)
    item.sample_input = bool(await sample_artifacts(db, run))
    item.quality = await run_quality(db, app_state, run)
    item.recovery = await recovery_for(db, run)
    item.recovery.advice = await run_advice(db, run)
    return item


def _lost_or(item: RunItem, lost: bool, message: str) -> ApiResponse[RunItem]:
    """The engine lost the run: it is failed, or (when the Platform heals it) started again."""
    if not lost:
        return ok(item, message)
    if item.status == "failed":
        return ok(item, "Run marked failed")
    return ok(item, "The engine lost the run; the Platform starts the stage again")


KEEP_ALIVE_SECONDS = 15


class StopIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reason: str | None = Field(default=None, max_length=2000)


class BudgetIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    token_budget: int = Field(gt=0, description="The run's new total token budget.")


@router.get(
    "",
    response_model=ApiResponse[list[RunItem]],
    summary="List the project's runs, newest first",
    responses={404: RUN_ERRORS[404]},
)
async def list_runs(
    project_id: UUID,
    status: RunStatus | None = None,
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[RunItem]]:
    await require_project_access(db, principal, project_id)
    filters = [ResearchRun.project_id == project_id]
    if status is not None:
        filters.append(ResearchRun.status == status)
    total = int(await db.scalar(select(func.count()).select_from(ResearchRun).where(*filters)) or 0)
    rows = (
        await db.execute(
            _run_query()
            .where(*filters)
            .order_by(ResearchRun.created_at.desc(), ResearchRun.id)
            .limit(limit)
            .offset(offset)
        )
    ).all()
    items = [
        _run_item(run, version, context_version, dataset_name)
        for run, version, context_version, dataset_name in rows
    ]
    recoveries = await recoveries_for(db, [run for run, *_ in rows])
    for item, (run, *_) in zip(items, rows, strict=True):
        item.recovery = recoveries[run.id]
        item.recovery.advice = await run_advice(db, run)
    return paginated(
        items,
        total=total,
        limit=limit,
        offset=offset,
    )


@dataclass(slots=True)
class _Admission:
    project: Project
    case: ResearchCase
    budget: int
    sample_input: bool
    cleaned_domains: list[str]
    dataset_version: DatasetVersion | None
    dataset: Dataset | None
    validation_version: DatasetVersion | None
    documentation_files: list


async def _admit(
    db: AsyncSession, request: Request, principal: Principal, project_id: UUID, body, *, lock: bool
) -> _Admission:
    """Every check a run must pass before it starts, in the order `create_run` applies them.
    Writes nothing; the first check that fails raises its APIError."""
    settings: Settings = request.app.state.settings
    if not settings.engines:
        raise APIError(
            503, "ENGINE_NOT_CONFIGURED", "No research engine is configured on this server"
        )

    if lock:
        await lock_project_scope(db, project_id)
    project, _ = await require_project_access(db, principal, project_id, contribute=True, lock=lock)
    ensure_writable_project(project)
    if project.status == "completed":
        raise APIError(409, "PROJECT_COMPLETED", "Reopen the project before starting a run")
    await ensure_within_budget(db, project_id)
    await ensure_can_start_run(db, principal.user.id)

    platform = await load_platform_settings(db)
    # Without a budget of its own the run takes the one its project saved, under the Platform's
    # ceiling; a project that saved none takes the Platform's default.
    sections, _ = resolve(platform, (await get_snapshot(db, project_id)).sections)
    saved = await head(db, "project", str(project_id))
    budget = body.token_budget
    if budget is None:
        budget = (
            sections["runs"]["token_budget"]
            if saved and "token_budget" in saved.values.get("runs", {})
            else platform.run_default_token_budget
        )
    if not 0 < budget <= platform.run_max_token_budget:
        raise APIError(
            422,
            "BUDGET_OUT_OF_RANGE",
            f"The budget must be above 0 and at most {platform.run_max_token_budget} tokens",
        )

    sample_input = False
    if body.pipeline is not None:
        pipeline = settings.pipelines.get(body.pipeline)
        if not pipeline:
            raise APIError(422, "PIPELINE_NOT_FOUND", "Unknown pipeline")
        caps = await engine_capabilities(request.app.state, pipeline[0].engine)
        if starts_from_results(caps):
            # No upload of results exists yet: the run takes the sample's, where allowed.
            if not settings.writing_sample_input:
                raise APIError(
                    422,
                    "ERP_REQUIRED",
                    "This pipeline starts from an experiment's results, and none were given",
                )
            if body.dataset_version_id is not None:
                raise APIError(
                    422, "VALIDATION_ERROR", "A run from sample results takes no dataset"
                )
            sample_input = True
    if sample_input:
        case = sample_case()
        cleaned_domains = list(case.domains)
    else:
        if body.intent is None:
            raise APIError(422, "VALIDATION_ERROR", "State what the run is for (intent)")
        cleaned_domains = []
        for domain in body.domains:
            domain = domain.strip()
            if domain and domain.lower() not in {d.lower() for d in cleaned_domains}:
                cleaned_domains.append(domain)
        case = new_case(
            intent=Intent(kind=body.intent.kind, text=body.intent.text),
            problem=body.problem,
            context=body.context,
            constraints=body.constraints,
            references=[Reference(citation=r.citation, note=r.note) for r in body.references],
            domains=cleaned_domains,
            dataset_version_id=body.dataset_version_id,
        )
        if not cleaned_domains and body.dataset_version_id is None:
            raise APIError(422, "VALIDATION_ERROR", "At least one research domain is required")

    dataset_version = dataset = None
    if body.dataset_version_id is not None:
        await require_dataset_reader(db, principal, project_id)
        found = (
            await db.execute(
                select(DatasetVersion, Dataset)
                .join(Dataset, Dataset.id == DatasetVersion.dataset_id)
                .where(
                    DatasetVersion.id == body.dataset_version_id, Dataset.project_id == project_id
                )
            )
        ).first()
        if found is None:
            raise APIError(404, "NOT_FOUND", "Dataset version was not found")
        dataset_version, dataset = found

    validation_version = None
    if body.validation_dataset_version_id is not None:
        if dataset_version is None:
            raise APIError(
                422,
                "VALIDATION_SOURCE_NEEDS_DATASET",
                "Name the dataset version to analyse (dataset_version_id) as well as the "
                "validation version.",
            )
        if body.validation_dataset_version_id == dataset_version.id:
            raise APIError(
                422,
                "VALIDATION_SOURCE_SAME_FILE",
                "The validation version must be another file than the dataset version. Upload "
                "the second file as a new dataset and use its version.",
            )
        validation_version = await db.scalar(
            select(DatasetVersion)
            .join(Dataset, Dataset.id == DatasetVersion.dataset_id)
            .where(
                DatasetVersion.id == body.validation_dataset_version_id,
                Dataset.project_id == project_id,
            )
        )
        if validation_version is None:
            raise APIError(404, "NOT_FOUND", "Validation dataset version was not found")
        if validation_version.storage != "platform" or dataset_version.storage != "platform":
            raise APIError(
                422,
                "VALIDATION_SOURCE_NOT_UPLOADED",
                "Both files must be uploaded to the Platform: a file that stays on a local "
                "runner cannot be a validation source.",
            )
    for version in (dataset_version, validation_version):
        if version is not None:
            await ensure_data_use(db, project_id, version.dataset_id)

    documentation_files = []
    if body.documentation_file_ids:
        if dataset_version is None:
            raise APIError(
                422,
                "DOCUMENTATION_NEEDS_DATASET",
                "Name the dataset version (dataset_version_id) that these files document.",
            )
        for file_id in dict.fromkeys(body.documentation_file_ids):
            found_file = await db.scalar(
                select(ProjectFile).where(
                    ProjectFile.id == file_id, ProjectFile.project_id == project_id
                )
            )
            if found_file is None:
                raise APIError(404, "NOT_FOUND", "Documentation file was not found")
            if found_file.kind != "pdf":
                raise APIError(
                    422,
                    "DOCUMENTATION_NOT_PDF",
                    f"{found_file.original_filename} is not a PDF, and a table may hold data "
                    "rows. Send a codebook table inside the .zip of the dataset instead.",
                )
            documentation_files.append(found_file)
    return _Admission(
        project=project,
        case=case,
        budget=budget,
        sample_input=sample_input,
        cleaned_domains=cleaned_domains,
        dataset_version=dataset_version,
        dataset=dataset,
        validation_version=validation_version,
        documentation_files=documentation_files,
    )


class RunPreviewBlock(BaseModel):
    status: int
    code: str
    reason: str | None
    message: str


class RunPreview(BaseModel):
    ready: bool = Field(description="True when the same body sent to POST .../runs would start.")
    blocked: RunPreviewBlock | None = Field(
        description="The first check that would refuse the run, as POST .../runs would answer."
    )
    token_budget: int | None = Field(description="The budget the run would take.")
    run_mode: str | None = Field(description="exploratory or confirmatory, from the intent.")


@router.post(
    "/preview",
    response_model=ApiResponse[RunPreview],
    summary="Check a run before starting it",
    description="Runs every check of POST .../runs on the same body and writes nothing.",
)
async def preview_run(
    project_id: UUID,
    body: RunCreate,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[RunPreview]:
    await require_project_access(db, principal, project_id)
    try:
        admitted = await _admit(db, request, principal, project_id, body, lock=False)
    except APIError as exc:
        await db.rollback()
        block = RunPreviewBlock(
            status=exc.status_code, code=exc.code, reason=exc.reason, message=exc.message
        )
        return ok(RunPreview(ready=False, blocked=block, token_budget=None, run_mode=None))
    await db.rollback()
    kind = admitted.case.intent.kind
    mode = "confirmatory" if kind in CONFIRMATORY_INTENTS else "exploratory"
    return ok(RunPreview(ready=True, blocked=None, token_budget=admitted.budget, run_mode=mode))


@router.post(
    "",
    response_model=ApiResponse[RunItem],
    status_code=201,
    summary="Start a run",
    description=(
        "Starts a research run from a research case on the configured engines. Answers "
        "503 ENGINE_NOT_CONFIGURED when the server has none, 422 CASE_PROBLEM_REQUIRED when "
        "the case has no problem and the intent is not explore_dataset, and 422 "
        "CASE_DATASET_REQUIRED when the intent is explore_dataset without a dataset. "
        "validation_dataset_version_id names a second uploaded file of the project as the "
        "validation source; 422 VALIDATION_SOURCE_NEEDS_DATASET, VALIDATION_SOURCE_SAME_FILE or "
        "VALIDATION_SOURCE_NOT_UPLOADED say what to change. documentation_file_ids names PDF "
        "files of the project that document the dataset; 422 DOCUMENTATION_NEEDS_DATASET or "
        "DOCUMENTATION_NOT_PDF say what to change."
    ),
    responses=RUN_ERRORS,
)
async def create_run(
    project_id: UUID,
    body: RunCreate,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[RunItem]:
    request_id = getattr(request.state, "request_id", None)
    admitted = await _admit(db, request, principal, project_id, body, lock=True)
    project, case, budget = admitted.project, admitted.case, admitted.budget
    sample_input, cleaned_domains = admitted.sample_input, admitted.cleaned_domains
    dataset_version, dataset = admitted.dataset_version, admitted.dataset
    validation_version = admitted.validation_version
    documentation_files = admitted.documentation_files

    interaction_mode = body.interaction_mode or InteractionMode(body.review_mode)
    run = await start_research_run(
        db,
        request.app.state,
        project=project,
        principal=principal,
        case=case,
        dataset_version=dataset_version,
        validation_version=validation_version,
        documentation_files=documentation_files,
        interaction_mode=interaction_mode,
        token_budget=budget,
        pipeline_key=body.pipeline,
        sample_input=sample_input,
    )
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="run.created",
        resource_type="run",
        resource_id=run.id,
        project_id=project_id,
        request_id=request_id,
        details={
            "title": case_title(case, dataset.name if dataset else None),
            "intent": case.intent.kind,
            "case_status": run.research_case["status"],
            "dataset_version_id": str(run.dataset_version_id) if run.dataset_version_id else None,
            "validation_dataset_version_id": (
                str(run.validation_dataset_version_id)
                if run.validation_dataset_version_id
                else None
            ),
            "documentation_file_ids": run.documentation_file_ids,
            "domains": cleaned_domains,
            "interaction_mode": str(interaction_mode),
            "token_budget": budget,
        },
    )
    if run.charter_status == "pending":
        await flush_consultations(db, request.app.state, run.id)
    return ok(await _item(db, run, request.app.state), "Run started")


@router.get(
    "/{run_id}",
    response_model=ApiResponse[RunItem],
    summary="Get a run",
    responses={404: RUN_ERRORS[404]},
)
async def get_run_route(
    project_id: UUID,
    run_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[RunItem]:
    await require_project_access(db, principal, project_id)
    return ok(await _item(db, await get_run(db, project_id, run_id), request.app.state))


@router.get(
    "/{run_id}/config-snapshot",
    response_model=ApiResponse[ConfigSnapshotItem],
    summary="Get the configuration a run was admitted with",
    responses={404: RUN_ERRORS[404]},
)
async def get_config_snapshot(
    project_id: UUID,
    run_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[ConfigSnapshotItem]:
    await require_project_access(db, principal, project_id)
    run = await get_run(db, project_id, run_id)
    snapshot = await snapshot_of(db, run.id)
    if snapshot is None:
        raise APIError(404, "NOT_FOUND", "This run was admitted before snapshots were kept")
    return ok(
        ConfigSnapshotItem(
            id=str(snapshot.id),
            run_id=str(run.id),
            versions=snapshot.versions,
            values=snapshot.values,
            capped=snapshot.capped,
            digest=snapshot.digest,
            created_at=snapshot.created_at,
        )
    )


@router.get(
    "/{run_id}/events",
    response_model=ApiResponse[list[RunEventItem]],
    summary="Get paginated run events",
    responses={404: RUN_ERRORS[404]},
)
async def get_run_events(
    project_id: UUID,
    run_id: UUID,
    after: int = Query(default=0, ge=0),
    limit: int = Query(default=500, ge=1, le=1000),
    stage_run_id: UUID | None = None,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[RunEventItem]]:
    await require_project_access(db, principal, project_id)
    run = await get_run(db, project_id, run_id)
    filters = [RunEvent.run_id == run.id, RunEvent.seq > after]
    if stage_run_id is not None:
        filters.append(RunEvent.stage_run_id == stage_run_id)
    total = int(await db.scalar(select(func.count()).select_from(RunEvent).where(*filters)) or 0)
    rows = (
        (
            await db.execute(
                select(RunEvent).where(*filters).order_by(RunEvent.seq.asc()).limit(limit)
            )
        )
        .scalars()
        .all()
    )
    items = [event_item(event) for event in rows]
    return paginated(items, total=total, limit=limit, offset=0)


@router.get(
    "/{run_id}/events/stream",
    summary="SSE stream for run events",
)
async def stream_run_events(
    project_id: UUID,
    run_id: UUID,
    request: Request,
    after: int | None = Query(default=None, ge=0),
    stage_run_id: UUID | None = None,
) -> StreamingResponse:
    if request.headers.get("Origin") is not None:
        require_origin(request)

    last_event_id_header = request.headers.get("Last-Event-ID")
    start_seq = 0
    if last_event_id_header is not None:
        try:
            start_seq = max(0, int(last_event_id_header))
        except ValueError:
            pass
    elif after is not None:
        start_seq = after

    factory = request.app.state.session_factory
    async with factory() as db:
        principal = await get_principal(request, db)
        await require_project_access(db, principal, project_id)
        await get_run(db, project_id, run_id)
        await db.commit()

    hub: RunEventHub | None = getattr(request.app.state, "run_event_hub", None)

    async def event_generator():
        yield "retry: 3000\n\n"
        current_seq = start_seq

        def event_query():
            query = select(RunEvent).where(RunEvent.run_id == run_id, RunEvent.seq > current_seq)
            if stage_run_id is not None:
                query = query.where(RunEvent.stage_run_id == stage_run_id)
            return query.order_by(RunEvent.seq.asc())

        # Historical events stream without pacing
        # Read the status first: a terminal status then means the query saw every event.
        async with factory() as db:
            run_status = await db.scalar(select(ResearchRun.status).where(ResearchRun.id == run_id))
            historical = (await db.execute(event_query())).scalars().all()
            for evt in historical:
                current_seq = evt.seq
                item = event_item(evt)
                data = item.model_dump_json(by_alias=True)
                yield f"event: run-event\nid: {evt.seq}\ndata: {data}\n\n"

            if run_status in ("completed", "failed", "budget_exceeded", "stopped"):
                yield f'event: run-ended\ndata: {{"status":"{run_status}"}}\n\n'
                return

        queue = None
        queue_ctx = None
        if hub:
            try:
                queue_ctx = hub.subscribe(run_id)
                queue = await queue_ctx.__aenter__()
            except Exception as exc:
                logger.warning("Could not subscribe to RunEventHub: %s", exc)

        try:
            while True:
                had_new_events = False
                try:
                    async with factory() as db:
                        # Access is checked again on every turn: a member removed from the
                        # project receives nothing more from an open stream.
                        principal = await get_principal(request, db)
                        await require_project_access(db, principal, project_id)
                        run_status = await db.scalar(
                            select(ResearchRun.status).where(ResearchRun.id == run_id)
                        )
                        new_events = (await db.execute(event_query())).scalars().all()
                        for evt in new_events:
                            current_seq = evt.seq
                            had_new_events = True
                            item = event_item(evt)
                            data = item.model_dump_json(by_alias=True)
                            yield f"event: run-event\nid: {evt.seq}\ndata: {data}\n\n"

                        if run_status in ("completed", "failed", "budget_exceeded", "stopped"):
                            yield f'event: run-ended\ndata: {{"status":"{run_status}"}}\n\n'
                            return
                except APIError as exc:
                    yield f'event: session-ended\ndata: {{"code":"{exc.code}"}}\n\n'
                    return

                if not had_new_events:
                    yield ": keep-alive\n\n"

                if queue:
                    try:
                        await asyncio.wait_for(queue.get(), timeout=KEEP_ALIVE_SECONDS)
                    except TimeoutError:
                        pass
                else:
                    await asyncio.sleep(3)
        finally:
            if queue_ctx:
                await queue_ctx.__aexit__(None, None, None)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@router.post(
    "/{run_id}/gates/{gate_id}",
    summary="Answer an open gate",
    responses=RUN_ERRORS,
)
async def answer_gate(
    project_id: UUID,
    run_id: UUID,
    gate_id: str,
    body: GateAnswer,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
):
    request_id = getattr(request.state, "request_id", None)
    await lock_project_scope(db, project_id)
    project, _ = await require_project_access(db, principal, project_id, contribute=True, lock=True)
    ensure_writable_project(project)

    run = await get_run(db, project_id, run_id, lock=True)
    if run.status in FINISHED_RUN_STATUSES:
        raise APIError(409, "RUN_FINISHED", "Run is already finished")

    gate = await db.scalar(
        select(RunGate)
        .where(RunGate.run_id == run.id, RunGate.gate_key == gate_id)
        .with_for_update()
    )
    if gate is None:
        raise APIError(404, "NOT_FOUND", "Gate was not found")

    if gate.answer is not None:
        if (
            gate.answer.get("option_id") == body.option_id
            and gate.answer.get("dropped") == body.dropped
            and (gate.answer.get("kept") or []) == body.kept
        ):
            return ok(
                {"gate_id": gate.gate_key, "resolved_seq": gate.resolved_seq},
                "Answer recorded",
            )
        raise APIError(409, "GATE_ALREADY_RESOLVED", "Gate was already answered")

    spec = gate.spec or {}
    options = spec.get("options", [])
    matched_option = next((opt for opt in options if opt.get("id") == body.option_id), None)
    if not matched_option or matched_option.get("disabled", False):
        raise APIError(422, "INVALID_GATE_OPTION", f"Invalid or disabled option {body.option_id}")

    droppable = spec.get("droppable", [])
    if body.dropped:
        if not droppable:
            raise APIError(422, "INVALID_DROP", "This gate does not allow dropping items")
        droppable_set = set(droppable)
        for d in body.dropped:
            if d not in droppable_set:
                raise APIError(422, "INVALID_DROP", f"Item {d} is not in droppable list")
        if len(set(body.dropped)) != len(body.dropped):
            raise APIError(422, "INVALID_DROP", "Duplicate items in dropped list")
        if len(body.dropped) >= len(droppable) and len(droppable) > 0 and not body.kept:
            item = (spec.get("selection") or {}).get("noun_singular", "item")
            raise APIError(422, "DROP_ALL_NOT_ALLOWED", f"Keep at least one {item}")
    if body.option_id == "drop" and not (body.dropped or body.kept):
        raise APIError(422, "INVALID_DROP", "Choose at least one item to drop or keep")
    if body.kept:
        keepable = set(spec.get("keepable", []))
        if not keepable:
            raise APIError(422, "INVALID_KEEP", "This gate does not hold anything back")
        for k in body.kept:
            if k not in keepable:
                raise APIError(422, "INVALID_KEEP", f"Item {k} was not set aside")
        if len(set(body.kept)) != len(body.kept):
            raise APIError(422, "INVALID_KEEP", "Duplicate items in kept list")

    clean_note = body.note.strip() if body.note else None
    now = datetime.now(UTC)
    gate.answer = {
        "option_id": body.option_id,
        "dropped": body.dropped,
        "kept": body.kept,
        "note": clean_note,
    }
    gate.answered_by_user_id = principal.user.id
    gate.answered_at = now

    resolved_seq = run.last_seq + 1
    run.last_seq = resolved_seq
    gate.resolved_seq = resolved_seq

    gate_event = RunEvent(
        run_id=run.id,
        seq=resolved_seq,
        source_seq=None,
        type="gate.resolved",
        # The screen and scope gates belong to the UI groups of the same name.
        stage_key=spec.get("stage_key") or gate.kind,
        actor="pi",
        payload={
            "gate_id": gate.gate_key,
            "kind": gate.kind,
            "option_id": body.option_id,
            "dropped": body.dropped,
            "kept": body.kept,
            "note": clean_note,
            "answer": dict(gate.answer),
            "summary": gate_answer_summary(spec.get("selection"), body.option_id, body.dropped),
        },
        created_at=now,
    )
    db.add(gate_event)

    new_status = "paused" if run.status == "paused" else "running"
    run.status = new_status
    status_seq = run.last_seq + 1
    run.last_seq = status_seq
    status_event = RunEvent(
        run_id=run.id,
        seq=status_seq,
        source_seq=None,
        type="run.status",
        payload={"status": new_status},
        created_at=now,
    )
    db.add(status_event)

    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="run.gate_answered",
        resource_type="run",
        resource_id=run.id,
        project_id=project_id,
        request_id=request_id,
        details={"gate_id": gate.gate_key, "option_id": body.option_id},
    )
    run_events_changed(db, run.id)
    await db.commit()

    return ok({"gate_id": gate.gate_key, "resolved_seq": resolved_seq}, "Answer recorded")


@router.post(
    "/{run_id}/pause",
    summary="Pause a running run",
    responses=RUN_ERRORS,
)
async def pause_run(
    project_id: UUID,
    run_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[RunItem]:
    request_id = getattr(request.state, "request_id", None)
    await lock_project_scope(db, project_id)
    project, _ = await require_project_access(db, principal, project_id, contribute=True, lock=True)
    # pausing or stopping only lowers activity: allowed on an archived project too
    run = await get_run(db, project_id, run_id, lock=True)
    if run.status in FINISHED_RUN_STATUSES:
        raise APIError(409, "RUN_FINISHED", "This run has already finished")
    stage = await current_stage(db, run)

    if run.status == "paused":
        return ok(await _item(db, run, request.app.state), "Run already paused")
    if stage is not None and (
        stage.status not in {"PENDING", "RUNNING"} or not stage.engine_run_id
    ):
        raise APIError(409, "STAGE_STATE_CONFLICT", "The stage is not running on an engine")
    previous_status = run.status

    now = datetime.now(UTC)
    run.status = "paused"
    seq = run.last_seq + 1
    run.last_seq = seq
    db.add(
        RunEvent(
            run_id=run.id,
            seq=seq,
            source_seq=None,
            type="run.status",
            payload={"status": "paused"},
            created_at=now,
        )
    )
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="run.paused",
        resource_type="run",
        resource_id=run.id,
        project_id=project_id,
        request_id=request_id,
    )
    run_events_changed(db, run.id)
    if stage is not None:
        lost = await engine_pause_resume(
            db, request.app.state, run, stage, "pause", previous_status=previous_status
        )
        run = await get_run(db, project_id, run_id)
        return _lost_or(await _item(db, run, request.app.state), lost, "Run paused")
    await db.commit()

    return ok(await _item(db, run, request.app.state), "Run paused")


@router.post(
    "/{run_id}/resume",
    summary="Resume a paused run",
    responses=RUN_ERRORS,
)
async def resume_run(
    project_id: UUID,
    run_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[RunItem]:
    request_id = getattr(request.state, "request_id", None)
    await lock_project_scope(db, project_id)
    project, _ = await require_project_access(db, principal, project_id, contribute=True, lock=True)
    ensure_writable_project(project)
    run = await get_run(db, project_id, run_id, lock=True)
    if run.status in FINISHED_RUN_STATUSES:
        raise APIError(409, "RUN_FINISHED", "This run has already finished")
    stage = await current_stage(db, run)

    if run.status != "paused":
        return ok(await _item(db, run, request.app.state), "Run not paused")
    resume_request = None
    if stage is not None:
        if stage.status not in {"PENDING", "RUNNING"} or not stage.engine_run_id:
            raise APIError(409, "STAGE_STATE_CONFLICT", "The stage is not running on an engine")
        # Keys first: when they are missing, nothing has changed yet.
        resume_request = await build_resume_request(db, request.app.state, stage, run=run)
    await ensure_within_budget(db, project_id)

    open_gate = await db.scalar(
        select(RunGate).where(RunGate.run_id == run.id, RunGate.answer.is_(None))
    )
    new_status = "awaiting_review" if open_gate else "running"

    now = datetime.now(UTC)
    run.status = new_status
    seq = run.last_seq + 1
    run.last_seq = seq
    db.add(
        RunEvent(
            run_id=run.id,
            seq=seq,
            source_seq=None,
            type="run.status",
            payload={"status": new_status},
            created_at=now,
        )
    )
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="run.resumed",
        resource_type="run",
        resource_id=run.id,
        project_id=project_id,
        request_id=request_id,
    )
    run_events_changed(db, run.id)
    if stage is not None:
        await engine_pause_resume(
            db,
            request.app.state,
            run,
            stage,
            "resume",
            previous_status="paused",
            resume_request=resume_request,
        )
        run = await get_run(db, project_id, run_id)
        return ok(await _item(db, run, request.app.state), "Run resumed")
    await db.commit()

    return ok(await _item(db, run, request.app.state), "Run resumed")


@router.post(
    "/{run_id}/stop",
    response_model=ApiResponse[RunItem],
    summary="Stop a pipeline run",
    description="Cancels the open stage on its engine. The run ends as stopped.",
    responses=RUN_ERRORS,
)
async def stop_run(
    project_id: UUID,
    run_id: UUID,
    request: Request,
    body: StopIn | None = None,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[RunItem]:
    await lock_project_scope(db, project_id)
    project, _ = await require_project_access(db, principal, project_id, contribute=True, lock=True)
    # pausing or stopping only lowers activity: allowed on an archived project too
    run = await get_run(db, project_id, run_id, lock=True)
    await stop_research_run(
        db,
        request.app.state,
        run,
        actor="user",
        user_id=principal.user.id,
        reason=body.reason if body else None,
    )
    await mark_overridden(
        db,
        request.app.state,
        run,
        kinds=(
            "charter",
            "stage_outcome",
            "failure",
        ),
        what="stopped the run",
        reason=body.reason if body else None,
    )
    return ok(await _item(db, run, request.app.state), "Run stopped")


@router.post(
    "/{run_id}/budget",
    response_model=ApiResponse[RunItem],
    summary="Raise the run's budget",
    description=(
        "The new budget must be above the current one and at most the maximum run budget. "
        "A run that stopped on budget (`budget_exceeded`) goes on."
    ),
    responses=RUN_ERRORS,
)
async def raise_budget(
    project_id: UUID,
    run_id: UUID,
    body: BudgetIn,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[RunItem]:
    await lock_project_scope(db, project_id)
    project, _ = await require_project_access(db, principal, project_id, contribute=True, lock=True)
    ensure_writable_project(project)
    run = await get_run(db, project_id, run_id, lock=True)
    previous = run.token_budget
    await raise_run_budget(db, request.app.state, run, body.token_budget)
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="run.budget_raised",
        resource_type="run",
        resource_id=run.id,
        project_id=project_id,
        request_id=getattr(request.state, "request_id", None),
        details={"from": previous, "to": body.token_budget},
    )
    run_events_changed(db, run.id)
    return ok(await _item(db, run, request.app.state), "Budget raised")


@router.post(
    "/{run_id}/sync",
    response_model=ApiResponse[RunItem],
    summary="Ask the run's engine for its current state",
    description=(
        "Use when a run looks stuck. A pipeline run asks the engine of its current stage; "
        "a stage the engine no longer knows is marked failed with code `engine_run_lost`, "
        "and rerun starts it again. A run without stage runs is returned unchanged."
    ),
    responses=RUN_ERRORS,
)
async def sync_run(
    project_id: UUID,
    run_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[RunItem]:
    await require_project_access(db, principal, project_id, contribute=True)
    run = await get_run(db, project_id, run_id)
    if run.status not in ACTIVE_RUN_STATUSES:
        return ok(await _item(db, run, request.app.state))
    stage = await db.scalar(
        select(StageRun)
        .where(StageRun.research_run_id == run.id)
        .order_by(StageRun.iteration.desc(), StageRun.created_at.desc())
        .limit(1)
    )
    if stage is not None:
        lost = await sync_stage_with_engine(db, request.app.state, run, stage)
        run = await get_run(db, project_id, run_id)
        return _lost_or(await _item(db, run, request.app.state), lost, "Run synchronized")
    return ok(await _item(db, run, request.app.state))


@router.post(
    "/{run_id}/abandon",
    response_model=ApiResponse[RunItem],
    summary="Give up on a run that cannot finish",
    description=(
        "Project Manager only. Marks a run that blocks the project (in progress, or stopped on "
        "its budget) as failed so the project can start another. Its open stage run is failed "
        "with code `ABANDONED` (rerun can start it again), and the engine is asked to cancel it."
    ),
    responses={**RUN_ERRORS, 403: {"model": ErrorResponse, "description": "Project Manager only"}},
)
async def abandon_run(
    project_id: UUID,
    run_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[RunItem]:
    await lock_project_scope(db, project_id)
    project, _ = await require_project_access(db, principal, project_id, manage=True)
    ensure_writable_project(project)
    run = await get_run(db, project_id, run_id, lock=True)
    if not run_active(run):
        raise APIError(409, "RUN_FINISHED", "This run has already finished")
    if run.status == "budget_exceeded":
        run.status = "running"  # a finished status cannot change; the run ends failed below
    request_id = getattr(request.state, "request_id", None)
    await apply_run_status(
        db,
        run,
        "failed",
        message="Abandoned by a project manager",
        actor_user_id=principal.user.id,
        request_id=request_id,
    )
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="run.abandoned",
        resource_type="run",
        resource_id=run.id,
        project_id=project_id,
        request_id=request_id,
    )
    stage = await db.scalar(
        select(StageRun)
        .where(
            StageRun.research_run_id == run.id,
            StageRun.status.in_(("PENDING", "RUNNING", "COMPLETED")),
        )
        .order_by(StageRun.iteration.desc(), StageRun.created_at.desc())
        .limit(1)
    )
    cancel = None
    if stage is not None:
        if stage.engine_run_id and stage.status in {"PENDING", "RUNNING"}:
            cancel = (stage.engine_key, stage.engine_run_id)
        transition(stage, "fail")
        stage.failure = {"code": "ABANDONED", "message": "Abandoned by a project manager"}
        append_run_event(db, run, stage, "stage.status_changed", {"status": "FAILED"})
        await sync_run_status(db, run, stage=stage)
    run_events_changed(db, run.id)
    await db.commit()
    if cancel is not None:
        # The engine calls back while it cancels; the stage is closed, so the callbacks are refused.
        try:
            await gateway.cancel(request.app.state, cancel[0], cancel[1])
        except EngineUnavailable:
            logger.warning("Engine could not be told to cancel abandoned run %s", run_id)
        except EngineRejected as exc:
            if exc.status_code not in {404, 409}:
                logger.warning("Engine refused to cancel abandoned run %s: %s", run_id, exc)

    return ok(await _item(db, run, request.app.state), "Run abandoned")
