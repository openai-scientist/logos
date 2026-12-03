import asyncio
import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal
from uuid import UUID, uuid4

from logos_contract import (
    CONTRACT_VERSION,
    EXECUTION_RESEARCH_TREE,
    EXTRA_SOURCES_PARAM,
    FAILURE_ENGINE_RUN_LOST,
    FAILURE_STAGE_TIME_LIMIT,
    PLATFORM_DATASET,
    PLATFORM_EXPERIMENT_RESULT,
    TERMINAL_PHASES,
    Anchor,
    ArtifactRef,
    CaseDataset,
    Decisions,
    ExtraSource,
    Finding,
    Gate,
    GateAnswer,
    Inputs,
    PauseReason,
    Phase,
    PipelineFeedback,
    ResearchCase,
    ResearchProfile,
    RunCreateRequest,
    RunResumeRequest,
    RunUsage,
    parse_schema_id,
    paths,
)
from logos_contract.artifacts import (
    ANSWER_KEPT,
    BLIND_END_ACCEPTED_PARAM,
    PRIOR_CONFIRMATIONS_PARAM,
    REQUEST_RAISED,
    InfoTier,
    KeptAnswer,
    ProjectRequest,
    Signal,
    SignalKind,
    SignalRefs,
    SignalSeverity,
    signal_id,
)
from logos_contract.artifacts.writing_bank import PLATFORM_WRITING_BANK_FRAME
from logos_contract.tree import ChosenFinding
from sqlalchemy import func, or_, select, text, update

from management.access.service import ensure_writable_project, lock_project_scope
from management.audit.service import record_audit
from management.authority.service import digest_of, lock_needs_review
from management.authority.service import record_decision as record_authority
from management.core.errors import APIError
from management.core.roles import ProjectRole
from management.datasets.approval_state import ensure_dataset_approved
from management.datasets.dataset_ingest import dataset_download_path
from management.datasets.governance import versions_allowed
from management.datasets.models import Dataset, DatasetVersion
from management.notifications.service import notify_project_members
from management.projects.models import ProjectFile
from management.projects.project_status import refresh_project_status
from management.research import credits, gateway
from management.research.admission import (
    admit,
    engine_overrides_of_run,
    loops_exhausted,
    run_language,
    run_settings,
)
from management.research.case import (
    add_snapshot_reference,
    connection_provenance,
    explores_dataset,
    load,
    pin_problem,
    pinned_question,
    problem_from_brief,
    public_provenance,
    restate_problem,
    set_dataset,
    settle,
    settled_from_start,
    snapshot_source,
    with_case,
    with_seal,
)
from management.research.cost_ledger import record_stage_usage
from management.research.engines.client import (
    EngineContractMismatch,
    EngineError,
    EngineRejected,
    EngineUnavailable,
)
from management.research.explorations import notes_for_stage
from management.research.healing import (
    FAILURE_ENGINE_EVENTS_LOST,
    FAILURE_ENGINE_UNREACHABLE,
    FAILURE_EVENT_REFUSED,
    after_stage_failed,
    aware,
)
from management.research.jobs.earlier_results import earlier_results
from management.research.jobs.prior_confirmations import (
    DATASET_ENGINE_KEY,
    prior_confirmations,
)
from management.research.jobs.prior_unseals import (
    HYPOTHESIS_ENGINE_KEY,
    LABELLED_ENGINES,
    prior_unseals,
)
from management.research.jobs.stage_models import stage_models
from management.research.model_gateway import lease_models
from management.research.model_profiles import load_integrations, load_models
from management.research.models import (
    FINISHED_RUN_STATUSES,
    EngineCommand,
    ModelLease,
    ResearchRun,
    RunArtifact,
    RunEvent,
    RunGate,
    StageDecision,
    StageRun,
    active_run_filter,
)
from management.research.pi.authority import authority_for, engine_mode, run_mode
from management.research.pi.findings import ReviewUnreadable, latest_review
from management.research.pi.guidance import build_guidance, open_requests, with_guidance
from management.research.pi.obligations import carry_forward
from management.research.pi.service import (
    add_note,
    emit_attention,
    flush_consultations,
    info_attention,
    pi_active,
    request_consultation,
    run_active,
)
from management.research.platform_settings import (
    effective_engine_settings,
    load_platform_settings,
)
from management.research.project_artifact import (
    build_project_views,
    store_project_views,
    without_views,
)
from management.research.project_budget import (
    ensure_token_limits,
    hold_tokens,
)
from management.research.project_record import (
    QUESTION_KEYS,
    gate_question,
    record_decision,
    record_kept_answer,
    record_object_pin,
    record_premises,
    record_request,
    record_stage_tests,
)
from management.research.reviews import validate_gate_action
from management.research.seal import (
    data_card,
    latest_seal,
    plan_explores,
    seal_confirmatory,
    seals_on_accept,
    to_contract,
    write_seal,
)
from management.research.signal_loops import (
    accepted_blind_end_reason,
    close_on_accept,
)
from management.research.stage_runs import (
    append_run_event,
    has_evidence_records,
    pause_running_stage_over_budget,
    recompute_run_tokens,
    sync_run_status,
)
from management.research.writing_bank.frame import frame_required, run_frame
from management.runners.models import Runner
from management.runners.service import cloud_worker_online, is_online

logger = logging.getLogger(__name__)

Actor = Literal["user", "pi", "system"]

#: Stage runs the sweep asks their engine about in one pass.
LOST_RUN_CHECKS_PER_SWEEP = 50

#: How long a stage may wait for an engine that cannot be reached before it fails.
ENGINE_UNREACHABLE_LIMIT = timedelta(hours=1)
#: When the create of a stage whose outcome is unknown is sent again, measured from the first
#: try: five tries within the hour, always with the same stage run id, which the engine dedupes.
DISPATCH_RETRY_AFTER = (
    timedelta(0),
    timedelta(minutes=2),
    timedelta(minutes=8),
    timedelta(minutes=20),
    timedelta(minutes=40),
)

#: A running stage with no run event for this long is looked at by the watchdog.
STALL_AFTER = timedelta(minutes=20)
#: Engine events fetched per request when the watchdog replays a run (the engine caps it at this).
EVENT_PAGE = 500

#: `config_snapshot` key of a PENDING row that waits for the charter of its run.
AWAITS_CHARTER = "awaits_charter"
#: `config_snapshot` key of a PENDING row that waits for a free slot of its engine.
QUEUED = "queued_for_engine"
#: `config_snapshot` key of a PENDING row that waits for its run's writing frame (logos spec 11,
#: WB-106): the researcher picks a journal and a research context of the writing bank first.
AWAITS_FRAME = "awaits_frame"

DECISION_ACTION = {"answer": "answer_gate", "approve": "approve", "comment": "comment"}

ALLOWED = {
    ("RUNNING", "publish"): "COMPLETED",
    ("RUNNING", "fail"): "FAILED",
    ("PENDING", "fail"): "FAILED",
    ("COMPLETED", "fail"): "FAILED",  # abandon closes a stage that waits for the review
    ("RUNNING", "cancel"): "STOPPED",
    ("PENDING", "cancel"): "STOPPED",
    ("COMPLETED", "accept"): "ACCEPTED",
    ("COMPLETED", "supersede"): "SUPERSEDED",
    ("ACCEPTED", "supersede"): "SUPERSEDED",
}


def transition(stage, action):
    target = ALLOWED.get((stage.status, action))
    if target is None:
        raise APIError(409, "STAGE_STATE_CONFLICT", "Stage does not allow this action")
    stage.status = target
    if target in {"COMPLETED", "FAILED", "STOPPED"}:
        stage.finished_at = datetime.now(UTC)


async def engine_capabilities(app_state, engine_key):
    try:
        return await gateway.capabilities(app_state, engine_key)
    except EngineContractMismatch:
        raise APIError(
            409, "ENGINE_CONTRACT_MISMATCH", "Engine contract major version does not match"
        ) from None
    except EngineUnavailable:
        raise APIError(503, "ENGINE_UNAVAILABLE", "Engine could not be reached") from None


async def start_research_run(
    db,
    app_state,
    *,
    project,
    principal,
    case: ResearchCase,
    interaction_mode,
    token_budget,
    pipeline_key=None,
    dataset_version=None,
    validation_version=None,
    documentation_files=(),
):
    """Start a run from its draft research case. Without a dataset there is nothing to wait
    for, so the case is settled here.

    No charter is requested and nothing waits for one: the first stage starts at once."""
    settings = app_state.settings
    pipeline_key = pipeline_key or (
        settings.dataset_pipeline if dataset_version is not None else settings.default_pipeline
    )
    pipeline = settings.pipelines.get(pipeline_key)
    if not pipeline:
        raise APIError(422, "PIPELINE_NOT_FOUND", "Unknown pipeline")
    ensure_writable_project(project)
    for version in (dataset_version, validation_version):
        if version is not None:
            await ensure_dataset_approved(db, version.dataset_id)
    await lock_project_scope(db, project.id)
    if await db.scalar(
        select(ResearchRun.id).where(ResearchRun.project_id == project.id, active_run_filter())
    ):
        raise APIError(409, "RUN_ACTIVE", "Wait for the run in progress to finish first")
    for config in pipeline:
        caps = await engine_capabilities(app_state, config.engine)
        if config.stage_key not in caps.stage_keys:
            raise APIError(
                409, "ENGINE_CONTRACT_MISMATCH", "Engine does not support the pipeline stage"
            )
    await load_models(db, app_state.secret_box)
    if dataset_version is None:
        case = settled_from_start(case)
    run = ResearchRun(
        project_id=project.id,
        created_by_user_id=principal.user.id,
        research_case=case.model_dump(mode="json"),
        dataset_version_id=dataset_version.id if dataset_version is not None else None,
        validation_dataset_version_id=(
            validation_version.id if validation_version is not None else None
        ),
        documentation_file_ids=[str(item.id) for item in documentation_files],
        status="running",
        pipeline_key=pipeline_key,
        interaction_mode=interaction_mode,
        iteration=1,
        token_budget=token_budget,
        started_at=datetime.now(UTC),
        review_mode="auto" if interaction_mode == "auto" else "light",
        charter_status="skipped" if settings.pi_service else "none",
    )
    db.add(run)
    await db.flush()
    await admit(db, run)
    await start_stage(
        db,
        app_state,
        run,
        pipeline[0],
        inputs=await first_stage_inputs(db, app_state, run),
    )
    await refresh_project_status(db, project)
    return run


async def first_stage_inputs(db, app_state, run) -> Inputs:
    """What the first stage gets besides the case (`start_stage` adds that): the dataset."""
    if run.dataset_version_id is None:
        return Inputs()
    version = await db.get(DatasetVersion, run.dataset_version_id)
    dataset = await db.get(Dataset, version.dataset_id)
    engine_key = app_state.settings.pipelines[run.pipeline_key][0].engine
    params = {
        "dataset": {
            "dataset_version_id": str(version.id),
            "version_number": version.version_number,
            "original_filename": version.original_filename,
            "sha256": version.sha256,
            "size_bytes": version.size_bytes,
            "row_count": version.row_count,
            "source_type": version.source_type,
            "name": dataset.name,
            "description": dataset.description,
            "storage": version.storage,
            "disclosure": version.disclosure,
            **connection_provenance(version.source_type, version.source_details),
            **public_provenance(version.source_type, version.source_details),
        },
    }
    validation = (
        await db.get(DatasetVersion, run.validation_dataset_version_id)
        if run.validation_dataset_version_id is not None
        else None
    )
    documents = [await db.get(ProjectFile, UUID(file_id)) for file_id in run.documentation_file_ids]
    extras = [
        ExtraSource(artifact_id=str(d.id), role="documentation", filename=d.original_filename)
        for d in documents
    ]
    if validation is not None:
        extras.insert(
            0,
            ExtraSource(
                artifact_id=str(validation.id),
                role="validation",
                filename=validation.original_filename,
            ),
        )
    if extras:
        params[EXTRA_SOURCES_PARAM] = [extra.model_dump(mode="json") for extra in extras]
    document_refs = [_document_ref(app_state, engine_key, d) for d in documents]
    if version.storage == "local":  # the data file stays on the runner's machine
        return Inputs(params=params, artifacts=document_refs)
    refs = [dataset_ref(app_state, engine_key, version, primary=True)]
    if validation is not None:
        refs.append(dataset_ref(app_state, engine_key, validation, primary=False))
    return Inputs(params=params, artifacts=[*refs, *document_refs])


async def _settle_from_accepted_dataset(db, app_state, run, first_key) -> None:
    """Settle a run that accepted its dataset stage before research cases existed: the
    migration could not read the brief that names its problem (migration 20261022_0048)."""
    accepted = await db.scalar(
        select(StageRun)
        .where(
            StageRun.research_run_id == run.id,
            StageRun.stage_key == first_key,
            StageRun.status == "ACCEPTED",
        )
        .order_by(StageRun.iteration.desc(), StageRun.created_at.desc())
        .limit(1)
    )
    if accepted is not None:
        own = load(run).problem
        problem = await problem_from_brief(db, app_state, accepted) if explores_dataset(run) and (
            own is None or own.source == "dataset_proposed"
        ) else None
        settle(run, problem=problem)


def _engine_profile(run, caps) -> ResearchProfile:
    """The first case domain the engine supports exactly, and the charter's research type when the
    engine supports it; an axis it does not support stays empty (engines declare one axis per
    profile)."""
    domain = next(
        (
            d.strip().lower()
            for d in run.research_case["domains"]
            if caps.exact_support(ResearchProfile(domain=d.strip().lower()))
        ),
        None,
    )
    charter = run.research_case.get("charter") or {}
    research_type = (charter.get("profile") or {}).get("research_type")
    if research_type is not None and not caps.exact_support(
        ResearchProfile(research_type=research_type)
    ):
        research_type = None
    return ResearchProfile(domain=domain, research_type=research_type)


async def _engine_keys(db, app_state, caps):
    """Models and integrations an engine gets: the same for a new stage and for a resume."""
    models = await load_models(db, app_state.secret_box)
    if any(model.provider not in caps.providers for model in (models.stage, models.review)):
        raise APIError(
            422, "PROVIDER_NOT_SUPPORTED", "Engine does not support a configured model provider"
        )
    integrations = await load_integrations(db, app_state.secret_box)
    if set(caps.integrations) - integrations.keys():
        raise APIError(
            422, "INTEGRATION_MISSING", "A required engine integration is not configured"
        )
    integrations = {
        name: value
        for name, value in integrations.items()
        if name in {*caps.integrations, *caps.optional_integrations}
    }
    return models, integrations


def tokens_left(run) -> int:
    """The tokens the run may still spend; below zero when its last call went past the budget."""
    return run.token_budget - run.tokens_used


async def build_resume_request(db, app_state, stage, *, run, token_budget=None) -> RunResumeRequest:
    """`token_budget` is the tokens the run has left now (the run's own remainder by default).

    The stage holds what the engine is given, which may be less than the run has left when the
    project or the Platform has fewer tokens free; with none free it raises 409."""
    if not await _data_still_allowed(db, run):
        raise APIError(
            403,
            "DATA_USE_DENIED",
            "This run's dataset may be used only under a data-use grant in force, and there is "
            "none now. A Project Manager can approve a new grant; then resume the run.",
            reason="M04.NO_ACTIVE_GRANT",
        )
    caps = await engine_capabilities(app_state, stage.engine_key)
    models, integrations = await _engine_keys(db, app_state, caps)
    left = tokens_left(run) if token_budget is None else token_budget
    if left > 0:
        left, limit = await hold_tokens(db, stage, run.project_id, left)
        if limit:
            raise _held_back(limit)
    models = await lease_models(db, app_state.settings, stage, run, models)
    return RunResumeRequest(
        models=models, integrations=integrations, token_budget=left if left > 0 else None
    )


async def live_runs(db, *, project_id=None, dataset_id=None) -> list:
    """Runs whose current stage is on an engine now, optionally of one project or one dataset."""
    query = select(ResearchRun.id).where(
        ResearchRun.status.not_in((*FINISHED_RUN_STATUSES, "paused"))
    )
    if project_id is not None:
        query = query.where(ResearchRun.project_id == project_id)
    if dataset_id is not None:
        versions = select(DatasetVersion.id).where(DatasetVersion.dataset_id == dataset_id)
        query = query.where(
            or_(
                ResearchRun.dataset_version_id.in_(versions),
                ResearchRun.validation_dataset_version_id.in_(versions),
            )
        )
    return list(await db.scalars(query))


async def pause_for_withdrawal(app_state, run_ids, code: str, message: str) -> int:
    """Pause each live run because something it runs on was withdrawn (a model key revoked, a
    data-use grant revoked). Pausing keeps the stage as it is, so the researcher decides what
    follows; a resume is refused until the key or the grant is in force again. Returns how many
    runs were paused. Each run is its own transaction: one failure does not keep the others."""
    paused = 0
    for run_id in run_ids:
        async with app_state.session_factory() as db:
            app_state.notification_hub.bind(db)
            app_state.run_event_hub.bind(db)
            run = await _relock(db, ResearchRun, run_id)
            if run is None or run.status in (*FINISHED_RUN_STATUSES, "paused"):
                continue
            stage = await current_stage(db, run)
            if stage is None or stage.status not in {"PENDING", "RUNNING"}:
                continue
            if code == "DATA_USE_DENIED" and await _data_still_allowed(db, run):
                continue  # another grant still covers it
            run.status = "paused"
            append_run_event(db, run, None, "run.status", {"status": "paused"}, actor="system")
            append_run_event(
                db,
                run,
                stage,
                "attention.required",
                {
                    "stage_run_id": str(stage.id),
                    "kind": "paused_by_platform",
                    "reason": code,
                    "message": message,
                },
            )
            await notify_project_members(
                db,
                run.project_id,
                "run_awaiting_review",
                run_id=run.id,
                roles=(ProjectRole.MANAGER, ProjectRole.RESEARCHER),
            )
            engine_key, engine_run_id = stage.engine_key, stage.engine_run_id
            await db.commit()
            paused += 1
        if not engine_run_id:
            continue
        try:
            await gateway.pause(app_state, engine_key, engine_run_id)
        except Exception:  # noqa: BLE001 - the run is paused here; a resume is refused anyway
            logger.warning("Engine run %s could not be paused", engine_run_id, exc_info=True)
    return paused


async def _data_still_allowed(db, run: ResearchRun) -> bool:
    """Checked again just before a stage is sent: a grant revoked since admission stops it."""
    return await versions_allowed(
        db, run.project_id, (run.dataset_version_id, run.validation_dataset_version_id)
    )


async def start_stage(
    db,
    app_state,
    run,
    stage,
    *,
    inputs: Inputs,
    prior_stage_run_id=None,
    origin_decision_id=None,
    pending_row=None,
    start_after: datetime | None = None,
    await_charter: bool = False,
):
    """Start a stage. `pending_row` stopped on budget before it reached the engine.

    With `start_after` the row is only created (PENDING, no engine call); the sweep starts it
    once that moment has passed (`start_scheduled_stages`).

    With `await_charter` the row is only created too, and it keeps the stage's inputs until the
    charter settles or is skipped (`begin_after_charter`). No sweep starts it.

    Every stage that really starts gets the run's current case at `params.case`. Only the
    pipeline's first stage may start while the case is a draft."""
    settings = app_state.settings
    first_key = settings.pipelines[run.pipeline_key][0].stage_key
    later = run.research_case["status"] == "draft" and not await_charter
    later = later and stage.stage_key != first_key
    if later and run.dataset_version_id is not None and run.charter_status != "pending":
        await _settle_from_accepted_dataset(db, app_state, run, first_key)
    if later and run.research_case["status"] == "draft":
        raise APIError(
            409,
            "CASE_NOT_SETTLED",
            "The research case is not settled yet. Accept the first stage to settle it.",
        )
    queued = start_after is None and not await_charter
    # A RUNNING row without an engine run id is a create whose reply was lost while the engine
    # already called back: it holds its slot, so it is sent again, never queued.
    resent = pending_row is not None and pending_row.status == "RUNNING"
    queued = queued and not resent and await _engine_is_full(db, stage.engine, pending_row)
    if queued:
        # The engine runs all it may: the row waits PENDING, and the sweep starts it in the order
        # of creation once a slot opens (`start_scheduled_stages`). The sweep starts the stages
        # of running runs only, and a run whose earlier stage was just accepted is still awaiting
        # review: the run waits for a slot, not for a person.
        start_after = datetime.now(UTC)
        run.status = "running"
        if pending_row is not None:
            waiting = {k: v for k, v in (pending_row.config_snapshot or {}).items()}
            waiting.pop(AWAITS_CHARTER, None)
            pending_row.config_snapshot = waiting | {
                "start_after": start_after.isoformat(),
                QUEUED: True,
            }
            run.current_stage_key = stage.stage_key
            return pending_row
    if (start_after is not None or await_charter) and pending_row is None:
        # Nothing is asked of the engine now: it may be the reason for the rerun (it is down),
        # or the stage waits for the charter. The later start (`pending_row`) fills in the
        # case, models, profile and settings.
        row = StageRun(
            research_run_id=run.id,
            iteration=run.iteration,
            stage_key=stage.stage_key,
            engine_key=stage.engine,
            prior_stage_run_id=prior_stage_run_id,
            origin_decision_id=origin_decision_id,
            status="PENDING",
            config_snapshot={"inputs": inputs.model_dump(mode="json", by_alias=True)}
            | ({"start_after": start_after.isoformat()} if start_after is not None else {})
            | ({QUEUED: True} if queued else {})
            | ({AWAITS_CHARTER: True} if await_charter else {}),
        )
        run.current_stage_key = stage.stage_key
        db.add(row)
        await db.flush()
        append_run_event(
            db, run, row, "stage.status_changed", {"status": "PENDING", "stage_run_id": str(row.id)}
        )
        return row
    caps = await engine_capabilities(app_state, stage.engine)
    if _takes_frame(caps):
        inputs, missing = await _with_frame(db, app_state, run, stage, inputs)
        if missing:
            return await _hold_for_frame(
                db, run, stage, inputs, prior_stage_run_id, origin_decision_id, pending_row
            )
    inputs = with_case(inputs, run)
    inputs = await _with_run_seal(db, app_state, run, stage, inputs)
    if stage.engine in LABELLED_ENGINES:
        inputs = inputs.model_copy(
            update={"prior_unseals": await prior_unseals(db, app_state, run)}
        )
    if stage.engine == HYPOTHESIS_ENGINE_KEY:
        # the stage that chooses what to study reads what the owner's earlier runs found
        inputs = inputs.model_copy(
            update={
                "prior_unseals": await prior_unseals(db, app_state, run),
                "earlier_results": await earlier_results(db, app_state, run),
                "exploration_notes": await notes_for_stage(db, run),
            }
        )
    if stage.engine == DATASET_ENGINE_KEY and (
        earlier := await prior_confirmations(db, app_state, run)
    ):
        inputs = inputs.model_copy(
            update={"params": {**inputs.params, PRIOR_CONFIRMATIONS_PARAM: earlier}}
        )
    pi = pi_active(app_state, run)
    if pi:
        inputs = with_guidance(
            inputs,
            await build_guidance(db, run, stage.stage_key),
            open_requests(run, stage.stage_key),
        )
    models, integrations = await _engine_keys(db, app_state, caps)
    if stage.engine == "execution":
        if blind_reason := await accepted_blind_end_reason(db, run):
            inputs = inputs.model_copy(
                update={"params": {**inputs.params, BLIND_END_ACCEPTED_PARAM: blind_reason}}
            )
        inputs = inputs.model_copy(
            update={
                "stage_models": await stage_models(
                    db,
                    run,
                    current=(stage.stage_key, {r: getattr(models, r) for r in ("stage", "review")}),
                )
            }
        )
    platform = await load_platform_settings(db)
    remaining = tokens_left(run)
    engine_settings = {
        **await effective_engine_settings(
            db,
            stage.engine,
            caps.settings_schema,
            await engine_overrides_of_run(db, run.id, stage.engine),
        ),
        **stage.settings,
    }
    profile = _engine_profile(run, caps)
    language = await run_language(db, run)
    snapshot = {
        "models": {
            role: {
                "provider": getattr(models, role).provider,
                "model": getattr(models, role).model,
            }
            for role in ("stage", "review")
        },
        "inputs": inputs.model_dump(mode="json", by_alias=True),
        "profile": profile.model_dump(mode="json"),
        "settings": engine_settings,
    }
    row = pending_row or StageRun(
        research_run_id=run.id,
        iteration=run.iteration,
        stage_key=stage.stage_key,
        engine_key=stage.engine,
        prior_stage_run_id=prior_stage_run_id,
        origin_decision_id=origin_decision_id,
        status="PENDING",
        config_snapshot=snapshot,
    )
    run.current_stage_key = stage.stage_key
    if pending_row is None:
        db.add(row)
        await db.flush()
        append_run_event(
            db, run, row, "stage.status_changed", {"status": "PENDING", "stage_run_id": str(row.id)}
        )
    else:
        row.phase = None
        # A scheduled row was made without the engine; record what this start really uses. The
        # row stops waiting (`start_after`) before the commit below, so a researcher's rerun
        # cannot take it for a row that still waits.
        kept = {
            k: v
            for k, v in (row.config_snapshot or {}).items()
            if k not in ("start_after", AWAITS_CHARTER, QUEUED, AWAITS_FRAME)
        }
        row.config_snapshot = {**kept, **snapshot}
    if remaining <= 0:
        run.status, row.phase = "budget_exceeded", "paused"
        await db.commit()
        return row
    await db.flush()  # the hold names the stage row
    remaining, stop_reason = await hold_tokens(db, row, run.project_id, remaining)
    if not stop_reason and not await _data_still_allowed(db, run):
        stop_reason = "data_use_denied"
    if stop_reason:
        # Stop the run rather than hold it, so the project is free for a new run once the
        # limit is raised. Never raise here: an engine callback that leads to this stage
        # still commits what it reported.
        transition(row, "cancel")
        append_run_event(
            db,
            run,
            row,
            "stage.status_changed",
            {"status": "STOPPED", "reason": stop_reason},
        )
        await sync_run_status(db, run, stage=row)
        await db.commit()
        return row
    inputs = without_views(inputs)
    # a manuscript run sees the project as the run it writes up does: that run is not another run
    source = await package_source(db, run)
    views = await build_project_views(
        db, app_state, source or run, stage_key=row.stage_key if source is None else None
    )
    if views is not None:
        stored = await store_project_views(db, app_state, run, row, views)
        ref = artifact_ref(app_state, stage.engine, stored, primary=False)
        inputs = inputs.model_copy(update={"artifacts": [*inputs.artifacts, ref]})
    row.config_snapshot = {
        **row.config_snapshot,
        "inputs": inputs.model_dump(mode="json", by_alias=True),
        INPUT_MANIFEST: input_manifest(inputs),
    }
    models = await lease_models(db, settings, row, run, models)
    callback_base = (settings.engine_callback_base_url or settings.public_base_url).rstrip("/")
    req = RunCreateRequest(
        contract_version=CONTRACT_VERSION,
        platform_run_id=str(run.id),
        stage_run_id=str(row.id),
        stage_key=row.stage_key,
        iteration=run.iteration,
        round=run.round,
        interaction_mode=engine_mode(run) if pi else run.interaction_mode,
        models=models,
        integrations=integrations,
        inputs=inputs,
        profile=profile,
        review_policy={"max_auto_revisions": platform.max_auto_revisions},
        token_budget=remaining,
        settings=engine_settings,
        language=language,
        callback_url=callback_base
        + settings.api_prefix
        + paths.PLATFORM_ENGINE_RUN_BASE.format(engine_key=stage.engine, stage_run_id=row.id),
    )
    # The engine can call back during create. Its stage must exist in a committed transaction.
    # The row is committed as "outcome unknown" (`create_unconfirmed_since` set) until the engine
    # answers, so a crash or a lost answer after this commit leaves a row the sweep sends again
    # with the same stage run id, never a row nobody picks up.
    row.create_unconfirmed_since = row.create_unconfirmed_since or datetime.now(UTC)
    await sync_run_status(db, run, stage=row)  # `awaiting_review` is over; the sweeps need it
    await db.commit()
    try:
        response = await gateway.create_run(app_state, stage.engine, req)
    except EngineUnavailable:
        return row
    # Callbacks can still be committing when create returns. Lock the rows as callbacks do and
    # re-read them, so the seq and status below come from committed state.
    for model, key in ((ResearchRun, run.id), (StageRun, row.id)):
        await db.scalar(
            select(model)
            .where(model.id == key)
            .with_for_update()
            .execution_options(populate_existing=True)
        )
    row.engine_run_id = response.engine_run_id
    row.create_unconfirmed_since = None
    if row.status == "PENDING":
        row.status = "RUNNING"
        row.phase = response.phase
        append_run_event(
            db,
            run,
            row,
            "stage.status_changed",
            {"status": "RUNNING", INPUT_MANIFEST: row.config_snapshot.get(INPUT_MANIFEST, [])},
        )
    await sync_run_status(db, run, stage=row)
    await db.flush()
    return row


async def _attention(db, run, stage_run) -> None:
    failure = stage_run.failure or {}
    # a stage that failed for an input an earlier, accepted stage never made names that stage, so
    # the send-back that repairs it is offered as it is for any stage the next one cannot start from
    send_back = (
        {
            "kind": "stage_outcome",
            "reason": "next_stage_input_missing",
            "missing": [failure["missing"]],
            "text": failure.get("message"),
            "repair": "redo",
            "target_stage_key": failure["send_back_to"],
        }
        if stage_run.status == "FAILED" and failure.get("send_back_to") and failure.get("missing")
        else {}
    )
    append_run_event(
        db,
        run,
        stage_run,
        "attention.required",
        {
            "stage_run_id": str(stage_run.id),
            "gate_id": (stage_run.open_gate or {}).get("gate_id"),
        }
        | send_back,
    )
    await notify_project_members(
        db,
        run.project_id,
        "run_awaiting_review",
        run_id=run.id,
        roles=(ProjectRole.MANAGER, ProjectRole.RESEARCHER),
    )


#: What a gate may be named for the writing stage when the researcher alone decides it: the
#: claims and their wording, the outcome of an axis or debate question, the sign-off, the export.
WRITING_KEPT_ACTIONS = frozenset(
    {
        "lock_claims",
        "claim_wording",
        "axis_outcome",
        "debate_claim",
        "desk_decision",
        "signoff",
        "export",
        "hard_rule_failed",
    }
)
#: A gate without an action is matched by its step and by its options, apart from "other". The
#: `review` step asks only the editor's stop-or-send question.
_WRITING_KEPT_STEPS = frozenset({"evaluate", "draft_discussion", "review", "signoff", "export"})
_WRITING_KEPT_OPTIONS = (
    frozenset({"allowed", "weaker"}),
    frozenset({"finding", "limitation"}),
    frozenset({"narrow", "drop"}),
)


def _keeps(gate: Gate) -> bool:
    """True when the researcher alone answers this writing gate, so it is never answered for them:
    the claims, their wording or strength, the sign-off and the export. A gate with no options or
    no recommended option is kept too. The `action` the engine names is read first; a gate
    without one is matched by its step and its options."""
    if not gate.options or gate.default_option_id in (None, "other"):
        return True
    if gate.action is not None:
        return gate.action in WRITING_KEPT_ACTIONS
    if gate.step_key in _WRITING_KEPT_STEPS:
        return True
    ids = frozenset(option.option_id for option in gate.options) - {"other"}
    return ids in _WRITING_KEPT_OPTIONS


def _auto_answers_gate(app_state, run, stage_run, gate: Gate) -> bool:
    """A light run's ordinary question of the writing stage is answered with the option the stage
    recommends. The run carries no explicit permission policy, so light works as `milestones`."""
    return (
        app_state.settings.writing_auto_ordinary_gates
        and run.interaction_mode == "light"
        and stage_run.engine_key == "writing"
        and gate.kind == "question"
        and not _keeps(gate)
    )


async def answer_gate_for_researcher(app_state, stage_id, gate_id) -> None:
    """Answer an ordinary writing question with its recommended option, as `system` named `auto`,
    and write what was decided, why and how to reverse it. Any failure leaves the question open
    and tells the researcher, as if it had not been tried."""
    async with app_state.session_factory() as db:
        app_state.notification_hub.bind(db)
        app_state.run_event_hub.bind(db)
        stage = await db.get(StageRun, stage_id)
        run = await db.get(ResearchRun, stage.research_run_id) if stage else None
        if stage is None or stage.status != "RUNNING" or not stage.open_gate:
            return
        if stage.open_gate.get("gate_id") != gate_id:
            return  # answered or replaced meanwhile
        run_id = run.id
        try:
            gate = Gate.model_validate(stage.open_gate)
            if not _auto_answers_gate(app_state, run, stage, gate):
                raise ValueError("the gate is not for the Platform to answer")
            taken = next(o for o in gate.options if o.option_id == gate.default_option_id)
            why = gate.prompt.split("\n\n", 1)[1] if "\n\n" in gate.prompt else ""
            await answer_stage_gate(
                db,
                app_state,
                stage,
                GateAnswer(
                    action="answer",
                    option_id=taken.option_id,
                    actor="system",
                    decided_by="auto",
                ),
                actor="system",
                user_id=None,
                decided_by="auto",
                gate_id=gate_id,
                reason="Recommended option of an ordinary question in a light run",
            )
            run = await _relock(db, ResearchRun, run_id)
            stage = await _relock(db, StageRun, stage_id)
            append_run_event(
                db,
                run,
                stage,
                "writing.decided",
                {
                    "gate_id": gate_id,
                    "step_key": gate.step_key,
                    "question": gate.prompt.split("\n\n", 1)[0],
                    "option_id": taken.option_id,
                    "taken": taken.label,
                    "why": why or "It is the option the stage recommends.",
                    "decided_by": "auto",
                    "reverse": (
                        "Run the writing stage again from the run page and answer the question "
                        "that opens again differently."
                    ),
                },
                actor="system",
            )
            record_audit(
                db,
                actor_user_id=None,
                actor_kind="system",
                action="run.writing_gate_auto_answered",
                resource_type="run",
                resource_id=run.id,
                project_id=run.project_id,
                details={
                    "stage_run_id": str(stage_id),
                    "gate_id": gate_id,
                    "option_id": taken.option_id,
                    "event_seq": run.last_seq,
                    "event_type": "writing.decided",
                },
                source_event_id=f"writing.decided:{run.id}:{gate_id}",
            )
            await db.commit()
        except Exception:
            logger.exception("Could not answer gate %s of stage run %s", gate_id, stage_id)
            await db.rollback()
            run = await _relock(db, ResearchRun, run_id)
            stage = await _relock(db, StageRun, stage_id)
            if stage.open_gate and stage.open_gate.get("gate_id") == gate_id:
                await _attention(db, run, stage)
                await db.commit()


async def apply_engine_event(db, stage_run, event, app_state=None) -> str | None:
    """Apply one engine event. Returns what the caller must do after the commit, if anything:
    `resume` (an interrupted engine run) or `pause` (the run reached its budget)."""
    run = await db.get(ResearchRun, stage_run.research_run_id)
    old_status = stage_run.status
    old_run_status = run.status
    after_commit = None
    opened_gate = None
    if event.step_key is not None:
        stage_run.step_key = event.step_key
    if event.type == "run.phase_changed":
        stage_run.phase = event.phase
        if stage_run.status == "PENDING":
            stage_run.status = "RUNNING"
        if (
            event.phase == "paused"
            and event.payload.get("reason") == PauseReason.interrupted
            and old_run_status == "running"
        ):
            after_commit = "resume"  # the researcher did not pause it, and the budget did not
        elif (
            event.phase == "paused"
            and event.payload.get("reason") == PauseReason.budget
            and old_run_status in {"running", "awaiting_review"}
        ):
            if tokens_left(run) > 0:
                # The budget was raised while the engine ran: it stopped at the old limit.
                after_commit = "resume" if old_run_status == "running" else None
            else:
                run.status = "budget_exceeded"  # the engine stopped itself; a raise goes on
    elif event.type == "run.gate_opened":
        gate = Gate.model_validate(event.payload)
        opened_gate = gate
        stage_run.open_gate = gate.model_dump(mode="json", by_alias=True)
        stage_run.waiting_input = True
        if gate.selection is not None:  # the latest gate that offers a choice rules the accept
            stage_run.config_snapshot = stage_run.config_snapshot | {
                "selection": gate.selection.model_dump(mode="json")
            }
        stored = await db.scalar(
            select(RunGate).where(
                RunGate.stage_run_id == stage_run.id, RunGate.gate_key == gate.gate_id
            )
        )
        if stored is None:
            db.add(
                RunGate(
                    run_id=run.id,
                    stage_run_id=stage_run.id,
                    gate_key=gate.gate_id,
                    kind=gate.kind,
                    spec=stage_run.open_gate,
                    opened_seq=run.last_seq,
                )
            )
    elif event.type == "run.gate_closed":
        stored = await db.scalar(
            select(RunGate).where(
                RunGate.stage_run_id == stage_run.id, RunGate.gate_key == event.payload["gate_id"]
            )
        )
        if stored is not None:
            stored.answer = event.payload
            stored.answered_at = datetime.now(UTC)
            stored.resolved_seq = run.last_seq
        stage_run.open_gate = None
        stage_run.waiting_input = False
    elif event.type == "run.cost":
        usage = RunUsage.model_validate(event.payload)
        total = sum(item.input_tokens + item.output_tokens for item in usage.usage.values())
        stage_run.tokens_used = max(stage_run.tokens_used, total)  # the engine reports a total
        stage_run.config_snapshot = stage_run.config_snapshot | {
            "usage": {
                role: {"input": item.input_tokens, "output": item.output_tokens}
                for role, item in usage.usage.items()
            }
        }
        await recompute_run_tokens(db, run)
        await record_stage_usage(
            db,
            run,
            stage_run,
            source_seq=event.source_seq,
            usage={
                str(role): (item.input_tokens, item.output_tokens)
                for role, item in usage.usage.items()
            },
        )
    elif event.type == "run.published":
        artifact = await db.get(RunArtifact, UUID(event.payload["artifact_id"]))
        if artifact is None or artifact.stage_run_id != stage_run.id or not artifact.is_primary:
            raise APIError(
                409, "ARTIFACT_NOT_READY", "Published primary artifact has not been delivered"
            )
        transition(stage_run, "publish")
        stage_run.phase = event.phase
        stage_run.open_gate, stage_run.waiting_input = None, False
        stage_run.config_snapshot = stage_run.config_snapshot | {
            "published_artifact_id": str(artifact.id)
        }
        try:  # the project record pins the artifact with what it was built on
            async with db.begin_nested():
                await record_object_pin(db, run, stage_run, artifact)
        except Exception:
            logger.exception("object pin of stage run %s failed", stage_run.id)
        if event.payload.get("selection"):  # the final set replaces what the gates offered
            stage_run.config_snapshot = stage_run.config_snapshot | {
                "selection": event.payload["selection"]
            }
    elif event.type == "run.failed":
        transition(stage_run, "fail")
        stage_run.phase, stage_run.failure = event.phase, event.payload
    elif event.type == "run.cancelled":
        transition(stage_run, "cancel")
        stage_run.phase = event.phase
    elif event.type == f"{stage_run.engine_key}.{REQUEST_RAISED}":
        try:  # a request to the researcher or another scope: recorded, never scheduled
            async with db.begin_nested():
                await record_request(
                    db, run, stage_run, ProjectRequest.model_validate(event.payload)
                )
        except Exception:
            logger.exception("request of stage run %s failed", stage_run.id)
    elif event.type == f"{stage_run.engine_key}.{ANSWER_KEPT}":
        try:  # the project record: what the researcher's answer settled, kept as it is given
            async with db.begin_nested():
                await record_kept_answer(
                    db, run, stage_run, KeptAnswer.model_validate(event.payload)
                )
        except Exception:
            logger.exception("kept answer of stage run %s failed", stage_run.id)
    await sync_run_status(db, run, stage=stage_run)
    if old_status != stage_run.status:
        append_run_event(db, run, stage_run, "stage.status_changed", {"status": stage_run.status})
    changed = old_status != stage_run.status
    if changed and stage_run.status == "COMPLETED" and app_state is not None:
        try:  # the tests of the stage run join the project record; a backfill repeats this
            async with db.begin_nested():
                await record_stage_tests(db, app_state, run, stage_run)
        except Exception:
            logger.exception("project tests of stage run %s failed", stage_run.id)
        try:  # what the researcher settled on the file, for the later runs on it
            async with db.begin_nested():
                await record_premises(db, app_state, run, stage_run)
        except Exception:
            logger.exception("premises of stage run %s failed", stage_run.id)
    if (
        changed
        and stage_run.status == "COMPLETED"
        and stage_run.iteration > 1
        and app_state is not None
        and (stage_run.config_snapshot or {}).get("inputs", {}).get("feedback")
    ):
        try:  # display only: a storage error must never block the publish
            async with db.begin_nested():
                await append_iteration_summary(db, app_state, run, stage_run)
        except Exception:
            logger.warning("No iteration summary for stage run %s", stage_run.id, exc_info=True)
    if (
        event.type == "run.cost"
        and stage_run.status == "RUNNING"
        and app_state is not None
        and await pause_running_stage_over_budget(db, run) is not None
    ):
        after_commit = "pause"  # the engine stops; a budget top-up continues it
    if (
        event.type == "run.failed"
        and changed
        and app_state is not None
        and await after_stage_failed(db, app_state, run, stage_run, was=old_run_status)
    ):
        await db.flush()
        return after_commit  # the Platform repairs it: nobody is asked
    if changed and stage_run.status == "COMPLETED" and app_state is not None:
        # every completion, with or without the PI: a stage the next one cannot start from is
        # said so now, not when someone tries to accept it
        missing = await missing_next_input(db, app_state, run, stage_run)
        if missing is not None:
            await _end_on_missing_input(db, run, stage_run, missing)
            await db.flush()
            return after_commit
    if (
        app_state is not None
        and opened_gate is not None
        and _auto_answers_gate(app_state, run, stage_run, opened_gate)
    ):
        # Nobody is told yet: the answer follows the commit; a failed answer asks the researcher.
        after_commit = after_commit or "auto_answer"
    elif app_state is not None and pi_active(app_state, run):
        if opened_gate is not None:
            await _attention(db, run, stage_run)  # the researcher owns every gate
        elif changed and stage_run.status == "COMPLETED":
            await request_consultation(db, app_state, run, "stage_outcome", stage_run=stage_run)
            if authority_for(run, "stage_outcome") == "researcher":
                # The decision is the researcher's: say so now, with the findings still open.
                review = await _latest_review_or_none(db, app_state, stage_run)
                await emit_attention(
                    db,
                    run,
                    stage_run,
                    {
                        "kind": "stage_outcome",
                        "reason": "stage_completed",
                        "text": _completed_text(_open_counts(review) if review else None),
                    },
                )
        elif changed and stage_run.status == "FAILED":
            await _failed_stage_asks(db, app_state, run, stage_run)
    elif run.interaction_mode != "auto" and (
        event.type == "run.gate_opened" or (changed and stage_run.status in {"COMPLETED", "FAILED"})
    ):
        await _attention(db, run, stage_run)
    await db.flush()
    return after_commit


async def _engine_action_after_commit(app_state, stage_id, action) -> None:
    """The engine resume and pause calls, run after the callback committed in their own session."""
    async with app_state.session_factory() as db:
        app_state.notification_hub.bind(db)
        app_state.run_event_hub.bind(db)
        stage = await db.get(StageRun, stage_id)
        run = await db.get(ResearchRun, stage.research_run_id) if stage else None
        if stage is None or stage.status != "RUNNING" or not stage.engine_run_id:
            return
        if action == "resume" and (stage.phase != "paused" or run.status != "paused"):
            return  # the engine already went on, or the researcher paused it meanwhile
        if action == "pause" and run.status != "budget_exceeded":
            return
        run_id, engine_run_id = run.id, stage.engine_run_id
        resumed = False
        try:
            engine_key = stage.engine_key
            if action == "resume":
                req = await build_resume_request(db, app_state, stage, run=run)
                # The engine's first model call reaches the gateway before its own phase event
                # does, and the gateway refuses a paused run: the status is true from here on.
                run.status = "awaiting_review" if stage.open_gate else "running"
                append_run_event(
                    db, run, None, "run.status", {"status": run.status}, actor="system"
                )
                resumed = True
                await db.commit()  # the engine calls back while it resumes
                await gateway.resume(app_state, engine_key, engine_run_id, req)
            else:
                await db.commit()
                await gateway.pause(app_state, engine_key, engine_run_id)
        except EngineRejected as exc:
            if exc.status_code == 404:
                await mark_engine_run_lost(db, app_state, run_id, stage_id)
                await db.commit()
            else:
                logger.warning("Engine rejected %s: %s", action, exc)
                if resumed:
                    await _back_to_paused(db, run_id)
        except APIError as exc:
            logger.warning("Could not %s the engine run: %s", action, exc)
            if action == "resume":
                # The Platform refused its own resume (no tokens or credits to hold, data use or
                # model key withdrawn): the run stays paused, and the researcher is told why.
                await db.rollback()
                await _resume_refused(db, run_id, stage_id, exc)
                await db.commit()
        except (EngineUnavailable, EngineContractMismatch) as exc:
            # The engine stays paused. Resume it later by hand (a budget top-up or /sync).
            logger.warning("Could not %s the engine run: %s", action, exc)
            if resumed:
                await _back_to_paused(db, run_id)


async def _back_to_paused(db, run_id) -> None:
    """The engine did not take an automatic resume: the run is paused again, as it was."""
    await db.rollback()
    run = await _relock(db, ResearchRun, run_id)
    if run.status in {"running", "awaiting_review"}:
        run.status = "paused"
        append_run_event(db, run, None, "run.status", {"status": "paused"}, actor="system")
        await db.commit()


async def _resume_refused(db, run_id, stage_id, error: APIError) -> None:
    run = await _relock(db, ResearchRun, run_id)
    stage_run = await _relock(db, StageRun, stage_id)
    append_run_event(
        db,
        run,
        stage_run,
        "attention.required",
        {
            "stage_run_id": str(stage_run.id),
            "kind": "resume_refused",
            "reason": error.code,
            "message": error.message,
        },
    )
    await notify_project_members(
        db,
        run.project_id,
        "run_awaiting_review",
        run_id=run.id,
        roles=(ProjectRole.MANAGER, ProjectRole.RESEARCHER),
    )


async def engine_action_safely(app_state, stage_id, action) -> None:
    try:
        await _engine_action_after_commit(app_state, stage_id, action)
    except Exception:
        logger.exception("Engine %s failed for stage run %s", action, stage_id)


async def mark_engine_run_lost(db, app_state, run_id, stage_id, *, failure=None) -> None:
    """The engine has no record of an active stage run (it restarted without its state).
    `failure` replaces the default `engine_run_lost` failure when a stage is cut off otherwise."""
    run = await _relock(db, ResearchRun, run_id)
    stage_run = await _relock(db, StageRun, stage_id)
    if stage_run.status not in {"PENDING", "RUNNING"}:
        return
    was = run.status
    transition(stage_run, "fail")
    stage_run.phase = "failed"
    stage_run.failure = failure or {
        "code": FAILURE_ENGINE_RUN_LOST,
        "message": "The engine no longer has this run. Start the stage again with rerun.",
    }
    append_run_event(db, run, stage_run, "stage.status_changed", {"status": "FAILED"})
    await sync_run_status(db, run, stage=stage_run)
    if await after_stage_failed(db, app_state, run, stage_run, was=was):
        pass  # the Platform repairs it: nobody is asked
    else:
        await _failed_stage_asks(db, app_state, run, stage_run)
    await db.flush()


async def _failed_stage_asks(db, app_state, run, stage_run) -> None:
    """A stage failed and the Platform did not repair it. Auto mode asks the PI. In light mode the
    PI is not consulted: healing and the researcher handle a failure, and the researcher is told."""
    if pi_active(app_state, run) and run_mode(run) == "auto":
        await request_consultation(db, app_state, run, "failure", stage_run=stage_run)
    elif run.interaction_mode != "auto":
        await _attention(db, run, stage_run)


def wire_actor(actor: Actor, user_id, decided_by: str | None = None):
    """The engine knows `user` and `system`. The PI acts as `system` and names itself."""
    if actor == "user":
        return "user", decided_by or (str(user_id) if user_id else None)
    return "system", decided_by or ("pi" if actor == "pi" else None)


def _engine_api_base(app_state) -> str:
    settings = app_state.settings
    base = (settings.engine_callback_base_url or settings.public_base_url).rstrip("/")
    return f"{base}{settings.api_prefix}"


def dataset_ref(app_state, engine_key, version, *, primary) -> ArtifactRef:
    return ArtifactRef(
        artifact_id=str(version.id),
        schema=PLATFORM_DATASET,
        version=version.version_number,
        sha256=version.sha256,
        primary=primary,
        download_url=_engine_api_base(app_state) + dataset_download_path(engine_key, version.id),
    )


def _document_ref(app_state, engine_key, document) -> ArtifactRef:
    """A project file a run names as documentation: the input an extra source points at."""
    return ArtifactRef(
        artifact_id=str(document.id),
        schema=PLATFORM_DATASET,
        version=1,
        sha256=document.sha256,
        primary=False,
        download_url=f"{_engine_api_base(app_state)}/internal/engines/{engine_key}/files/{document.id}",
    )


def artifact_ref(app_state, engine_key, artifact, *, primary=True):
    return ArtifactRef(
        artifact_id=str(artifact.id),
        schema=artifact.schema_id,
        version=artifact.version,
        sha256=artifact.sha256,
        primary=primary,
        download_url=f"{_engine_api_base(app_state)}/internal/engines/{engine_key}/artifacts/{artifact.id}",
    )


#: The key of the stage run's snapshot (and of its RUNNING event) that pins the input artifacts.
INPUT_MANIFEST = "input_manifest"


def input_manifest(inputs: Inputs) -> list[dict]:
    """Which input artifact versions a stage run was handed: schema, artifact id, version and
    content hash of each, so a later reader can tell which bytes the stage read."""
    return [
        {
            "schema": ref.schema_id,
            "artifact_id": ref.artifact_id,
            "version": ref.version,
            "sha256": ref.sha256,
        }
        for ref in inputs.artifacts
    ]


async def _with_run_seal(db, app_state, run, stage, inputs: Inputs) -> Inputs:
    """The run's latest seal goes to every stage after the one that sealed."""
    seal = await latest_seal(db, run)
    if seal is None:
        return inputs
    keys = [config.stage_key for config in app_state.settings.pipelines.get(run.pipeline_key, [])]
    if (
        seal.stage_key not in keys
        or stage.stage_key not in keys
        or keys.index(stage.stage_key) <= keys.index(seal.stage_key)
    ):
        return inputs
    return with_seal(inputs, to_contract(seal))


#: The stage that forms and pins the question of a run that began without one.
HYPOTHESIS_STAGE_KEY = "hypothesis"


async def accept_stage(
    db,
    app_state,
    stage_run,
    *,
    selection,
    note,
    actor,
    user_id,
    reason=None,
    decided_by=None,
    consultation_id=None,
):
    if stage_run.status != "COMPLETED":
        raise APIError(409, "STAGE_STATE_CONFLICT", "Stage is not completed")
    run = await db.get(ResearchRun, stage_run.research_run_id)
    pipeline = app_state.settings.pipelines[run.pipeline_key]
    index = next(i for i, config in enumerate(pipeline) if config.stage_key == stage_run.stage_key)
    next_config = pipeline[index + 1] if index + 1 < len(pipeline) else None
    primary_id = stage_run.config_snapshot.get("published_artifact_id")
    artifact = await db.get(RunArtifact, UUID(primary_id)) if primary_id else None
    if artifact is None or artifact.stage_run_id != stage_run.id:
        raise APIError(409, "ARTIFACT_NOT_READY", "Published primary artifact is missing")
    extra_refs, missing = await _next_stage_inputs(
        db, app_state, run, stage_run, artifact, pipeline, index, next_config
    )
    if missing is not None:
        raise missing.error()
    # An exploration round's plan fixes nothing for the confirmation part: accepting it locks
    # nothing and needs neither the researcher's own hand nor a fresh sign-in.
    locks = await seals_on_accept(db, run, stage_run) and not await plan_explores(
        db, app_state, stage_run
    )
    if locks and actor != "user":
        # Locking the plan is the researcher's own act, in every interaction mode.
        raise APIError(
            403,
            "FORBIDDEN",
            "Locking the plan is the researcher's decision; it waits for them",
            reason="M05.LOCK_BY_PERSON",
        )
    if locks and (
        policy := await lock_needs_review(db, run.project_id, run.id, stage_run.finished_at)
    ):
        raise APIError(
            409,
            "INVALID_STATE",
            f"The project's approval policy ({policy}) asks for an approved independent review "
            "of this run before its plan is locked",
            reason="M05.REVIEW_REQUIRED",
        )
    if locks:
        # a plan that gave up its confirmation part is refused before anything changes when a
        # confirmation row was read
        await seal_confirmatory(db, app_state, run, stage_run)
    # A legacy brief can supply a case problem. An open case takes the question of its accepted
    # hypothesis set. Read both artifacts before changing the run.
    first_stage = (
        run.dataset_version_id is not None and stage_run.stage_key == pipeline[0].stage_key
    )
    exploring = explores_dataset(run)
    own = load(run).problem
    from_brief = first_stage and exploring and (own is None or own.source == "dataset_proposed")
    from_set = stage_run.stage_key == HYPOTHESIS_STAGE_KEY and (
        exploring or run.dataset_version_id is not None
    )
    settling = first_stage and run.research_case["status"] == "draft"
    redone = from_brief and not settling
    problem = await problem_from_brief(db, app_state, stage_run) if from_brief else None
    question, ignored = (
        await pinned_question(db, app_state, stage_run) if from_set else (None, None)
    )
    approval = None
    if question and question.refines and question.approval_gate_id:
        approval = await db.scalar(
            select(StageDecision).where(
                StageDecision.stage_run_id == stage_run.id,
                StageDecision.gate_id == question.approval_gate_id,
                StageDecision.actor == "user",
                StageDecision.decided_by_user_id.is_not(None),
                StageDecision.status == "applied",
            )
        )
        if approval and approval.action != "approve" and (
            approval.action != "answer_gate" or approval.payload.get("option_id") != "approve"
        ):
            approval = None
    card = await data_card(db, stage_run) if first_stage else None
    transition(stage_run, "accept")
    await close_on_accept(db, run, stage_run, reason)
    if settling:
        settle(run, problem=problem)
    elif redone and problem is not None and (amendment := restate_problem(run, problem)):
        append_run_event(
            db,
            run,
            stage_run,
            "case.amended",
            {"version": amendment.version, "fields": amendment.fields, "reason": amendment.reason},
            actor="system",
        )
    if from_set:
        amendment = pin_problem(run, question, approved_refinement=approval is not None)
        if question is not None and amendment is not None:
            append_run_event(
                db,
                run,
                stage_run,
                "case.problem_pinned",
                {
                    "proposed_by": question.proposed_by,
                    "refs": question.refs,
                    "version": amendment.version,
                    "decided_by": str(approval.decided_by_user_id) if approval else (
                        str(user_id) if user_id else actor
                    ),
                    **({"approval_gate_id": approval.gate_id} if approval else {}),
                },
                actor="system",
            )
        elif load(run).problem is None:  # nothing was pinned: the run answers the goal as stated
            append_run_event(
                db,
                run,
                stage_run,
                "case.problem_open",
                {"goal": load(run).intent.text, **({"ignored": ignored} if ignored else {})},
                actor="system",
            )
    if card is not None:
        version = await db.get(DatasetVersion, run.dataset_version_id)
        set_dataset(
            run,
            CaseDataset(
                dataset_version_id=str(version.id),
                snapshot_sha256=version.sha256,
                card_sha256=card.sha256,
                storage=version.storage,
                **connection_provenance(version.source_type, version.source_details),
            ),
        )
        gap = add_snapshot_reference(run, await snapshot_source(db, app_state, stage_run))
        if gap:  # the case cannot cite the data: the code is shown, never made up
            append_run_event(
                db, run, stage_run, "case.data_reference_missing", {"reason": gap}, actor="system"
            )
    await write_seal(
        db,
        app_state,
        run,
        stage_run,
        artifact,
        decided_by_user_id=user_id or run.created_by_user_id,
    )
    if pi_active(app_state, run):
        await carry_forward(db, app_state, run, stage_run, selection, next_config)
    decision = StageDecision(
        stage_run_id=stage_run.id,
        action="accept",
        actor=actor,
        decided_by_user_id=user_id,
        reason=reason,
        payload={"selection": selection, "note": note} | _consultation_payload(consultation_id),
    )
    db.add(decision)
    _audit_decision(db, run, stage_run, decision)
    append_run_event(
        db,
        run,
        stage_run,
        "decision.recorded",
        {"action": "accept", "selection": selection}
        | ({"note": note} if note else {})
        | ({"reason": reason} if reason else {})
        | _consultation_payload(consultation_id),
        actor=actor,
    )
    append_run_event(db, run, stage_run, "stage.status_changed", {"status": "ACCEPTED"})
    if next_config is None:
        await sync_run_status(db, run, stage=stage_run)
        await db.flush()
        if pi_active(app_state, run) and run_mode(run) == "auto":
            # Only auto mode has the PI close the run; a researcher's run closes without it.
            await request_consultation(db, app_state, run, "close", stage_run=stage_run)
        return None
    ref = artifact_ref(app_state, next_config.engine, artifact)
    wire, by = wire_actor(actor, user_id, decided_by)
    return await start_stage(
        db,
        app_state,
        run,
        next_config,
        inputs=Inputs(
            artifacts=[ref, *extra_refs],
            decisions=Decisions(selection=selection, note=note, actor=wire, decided_by=by),
        ),
    )


#: `artifact_metadata.origin` of a file a manuscript run copied from its source run's package.
PACKAGE_ORIGIN = "research_package"
#: The stage whose acceptance completes the research package.
PACKAGE_STAGE = "execution"


async def _copy_input(db, app_state, run, source_artifact, metadata, primary) -> RunArtifact:
    """Store a copy of `source_artifact` as an input artifact of `run` (no stage made it);
    `primary` marks the first stage's primary input."""
    store = app_state.file_store
    key = f"runs/{run.id}/inputs/{uuid4().hex}/{source_artifact.filename}"
    stored = await store.put(key, store.open(source_artifact.storage_key))
    if stored.sha256 != source_artifact.sha256:
        await store.delete(key)
        raise APIError(
            409, "ARTIFACT_CONFLICT", "A file of the research package changed while it was copied"
        )
    copy = RunArtifact(
        run_id=run.id,
        stage_run_id=None,
        schema_id=source_artifact.schema_id,
        version=source_artifact.version,
        is_primary=primary,
        artifact_metadata=metadata | {"source_artifact_id": str(source_artifact.id)},
        kind=source_artifact.kind,
        filename=source_artifact.filename,
        content_type=source_artifact.content_type,
        storage_key=key,
        size_bytes=stored.size_bytes,
        sha256=stored.sha256,
    )
    db.add(copy)
    return copy


async def package_source(db, run) -> ResearchRun | None:
    """The run whose research package a manuscript run was started from; None for another run."""
    inputs = await db.scalars(
        select(RunArtifact).where(RunArtifact.run_id == run.id, RunArtifact.stage_run_id.is_(None))
    )
    source_id = next(
        (
            meta["source_run_id"]
            for a in inputs
            if (meta := a.artifact_metadata or {}).get("origin") == PACKAGE_ORIGIN
        ),
        None,
    )
    return await db.get(ResearchRun, UUID(source_id)) if source_id else None


async def start_manuscript_run(
    db, app_state, *, project, source, user_id, package_hash, token_budget
) -> ResearchRun:
    """Start a run of the manuscript pipeline from the research package of the completed run
    `source`, whose `package_hash` the caller checked under the project lock.

    The first stage gets what it gets in a pipeline that goes on from Execution: the Execution
    primary and the other artifacts of the run its engine accepts, the decision that accepted
    Execution, the run's case and its seal. The artifacts are copies stored under the new run, so
    the source run never changes and the manuscript keeps the files it was started from; each copy
    records the source run, the artifact it copies and the package hash."""
    settings = app_state.settings
    pipeline = settings.pipelines.get(settings.manuscript_pipeline)
    if not pipeline:
        raise APIError(422, "PIPELINE_NOT_FOUND", "No manuscript pipeline is configured")
    if source.status != "completed":
        raise APIError(409, "RUN_NOT_COMPLETED", "Only a completed run can have a manuscript")
    ensure_writable_project(project)
    if await db.scalar(
        select(ResearchRun.id).where(ResearchRun.project_id == project.id, active_run_filter())
    ):
        raise APIError(409, "RUN_ACTIVE", "Wait for the run in progress to finish first")
    for config in pipeline:
        caps = await engine_capabilities(app_state, config.engine)
        if config.stage_key not in caps.stage_keys:
            raise APIError(
                409, "ENGINE_CONTRACT_MISMATCH", "Engine does not support the pipeline stage"
            )
    first = pipeline[0]
    caps = await engine_capabilities(app_state, first.engine)
    execution = await db.scalar(
        select(StageRun)
        .where(
            StageRun.research_run_id == source.id,
            StageRun.stage_key == PACKAGE_STAGE,
            StageRun.status == "ACCEPTED",
        )
        .order_by(StageRun.iteration.desc(), StageRun.created_at.desc())
        .limit(1)
    )
    primary_id = (
        (execution.config_snapshot or {}).get("published_artifact_id") if execution else None
    )
    primary = await db.get(RunArtifact, UUID(primary_id)) if primary_id else None
    if primary is None:
        raise APIError(
            404, "NOT_FOUND", "The research package is not there: Execution is not accepted"
        )
    extra = await _extra_input_refs(db, app_state, source, execution, primary, first)
    originals = [primary] + [
        found for ref in extra if (found := await db.get(RunArtifact, UUID(ref.artifact_id)))
    ]
    await require_stage_inputs(
        db,
        app_state,
        caps,
        first.stage_key,
        [artifact_ref(app_state, first.engine, a, primary=a is primary) for a in originals],
        also=await _read_from_this_stage(app_state, execution.engine_key, caps),
    )
    accepted = await db.scalar(
        select(StageDecision)
        .where(
            StageDecision.stage_run_id == execution.id,
            StageDecision.action == "accept",
            StageDecision.status == "applied",
        )
        .order_by(StageDecision.decided_at.desc())
        .limit(1)
    )
    run = ResearchRun(
        project_id=project.id,
        created_by_user_id=user_id,
        research_case=dict(source.research_case),
        status="running",
        pipeline_key=settings.manuscript_pipeline,
        interaction_mode=source.interaction_mode,
        iteration=1,
        token_budget=token_budget,
        started_at=datetime.now(UTC),
        review_mode=source.review_mode,
        charter_status=source.charter_status,
    )
    db.add(run)
    await db.flush()
    await admit(db, run)
    origin = {
        "origin": PACKAGE_ORIGIN,
        "source_run_id": str(source.id),
        "package_hash": package_hash,
    }
    copies = [await _copy_input(db, app_state, run, a, origin, a is primary) for a in originals]
    await db.flush()
    refs = [artifact_ref(app_state, first.engine, c, primary=c.is_primary) for c in copies]
    payload = accepted.payload if accepted is not None else {}
    wire, by = (
        wire_actor(accepted.actor, accepted.decided_by_user_id)
        if accepted is not None
        else ("system", None)
    )
    inputs = Inputs(
        artifacts=refs,
        decisions=Decisions(
            selection=payload.get("selection") or {},
            note=payload.get("note"),
            actor=wire,
            decided_by=by,
        ),
    )
    seal = await latest_seal(db, source)
    if seal is not None:
        inputs = with_seal(inputs, to_contract(seal))
    record_audit(
        db,
        actor_user_id=user_id,
        action="run.manuscript_started",
        resource_type="run",
        resource_id=run.id,
        project_id=project.id,
        details={"source_run_id": str(source.id), "package_hash": package_hash},
    )
    await start_stage(db, app_state, run, first, inputs=inputs)
    await refresh_project_status(db, project)
    return run


def _takes_frame(caps) -> bool:
    return parse_schema_id(PLATFORM_WRITING_BANK_FRAME) in {
        parse_schema_id(schema) for schema in caps.input_schemas
    }


async def _with_frame(db, app_state, run, stage, inputs: Inputs) -> tuple[Inputs, bool]:
    """The stage's inputs with the run's writing frame, and whether a frame it needs is missing.
    A stage that already has one (a rerun, a revision) keeps it: the run is written to the
    snapshot it started on, never to a newer read of the bank (WB-107, WB-108)."""
    if any(ref.schema_id == PLATFORM_WRITING_BANK_FRAME for ref in inputs.artifacts):
        return inputs, False
    frame = await run_frame(db, run.id)
    if frame is None:
        missing = stage.stage_key == "writing" and frame_required(
            app_state.settings, getattr(app_state, "writing_bank", None)
        )
        return inputs, missing
    ref = artifact_ref(app_state, stage.engine, frame, primary=False)
    return inputs.model_copy(update={"artifacts": [*inputs.artifacts, ref]}), False


async def _hold_for_frame(
    db, run, stage, inputs, prior_stage_run_id, origin_decision_id, pending_row
) -> StageRun:
    """Keep the stage waiting, with its inputs, until the researcher confirms a frame."""
    row = pending_row or StageRun(
        research_run_id=run.id,
        iteration=run.iteration,
        stage_key=stage.stage_key,
        engine_key=stage.engine,
        prior_stage_run_id=prior_stage_run_id,
        origin_decision_id=origin_decision_id,
        status="PENDING",
        config_snapshot={},
    )
    # A row the engine queue started waits for a person now, not for a slot: without its queue
    # keys the sweep never starts it again, and it takes no place ahead of others in the queue.
    kept = {
        k: v for k, v in (row.config_snapshot or {}).items() if k not in ("start_after", QUEUED)
    }
    row.config_snapshot = {
        **kept,
        "inputs": inputs.model_dump(mode="json", by_alias=True),
        AWAITS_FRAME: True,
    }
    run.current_stage_key = stage.stage_key
    if pending_row is None:
        db.add(row)
        await db.flush()
        append_run_event(
            db, run, row, "stage.status_changed", {"status": "PENDING", "stage_run_id": str(row.id)}
        )
    append_run_event(
        db, run, row, "writing.frame_needed", {"stage_run_id": str(row.id)}, actor="system"
    )
    await db.flush()
    return row


def awaits_frame(row) -> bool:
    return (
        row.status == "PENDING"
        and row.engine_run_id is None
        and bool((row.config_snapshot or {}).get(AWAITS_FRAME))
    )


async def stage_awaiting_frame(db, run) -> StageRun | None:
    """The stage row that waits for the run's writing frame, if any."""
    rows = await db.scalars(
        select(StageRun).where(StageRun.research_run_id == run.id, StageRun.status == "PENDING")
    )
    return next((row for row in rows if awaits_frame(row)), None)


async def begin_after_frame(db, app_state, run) -> StageRun | None:
    """The researcher confirmed a frame: start the stage that waited for it, if one did."""
    waiting = await stage_awaiting_frame(db, run)
    if waiting is None:
        return None
    config, _, _ = _pipeline_config(app_state, run, waiting.stage_key)
    inputs = Inputs.model_validate(waiting.config_snapshot["inputs"])
    return await start_stage(db, app_state, run, config, inputs=inputs, pending_row=waiting)


def _awaits_charter(row) -> bool:
    return (
        row.status == "PENDING"
        and row.engine_run_id is None
        and bool((row.config_snapshot or {}).get(AWAITS_CHARTER))
    )


async def stage_awaiting_charter(db, run) -> StageRun | None:
    """The stage row that waits for the run's charter, if any."""
    rows = await db.scalars(
        select(StageRun).where(StageRun.research_run_id == run.id, StageRun.status == "PENDING")
    )
    return next((row for row in rows if _awaits_charter(row)), None)


async def begin_after_charter(db, app_state, run, waiting=None) -> None:
    """The charter settled or was skipped: start what waited for it. That is the stage held in
    `accept_stage`, or the first stage when the charter came before it. The case must be settled
    first when a later stage starts. `waiting` is `stage_awaiting_charter`, when the caller read
    it already."""
    waiting = waiting or await stage_awaiting_charter(db, run)
    if waiting is None:
        first = app_state.settings.pipelines[run.pipeline_key][0]
        await start_stage(
            db, app_state, run, first, inputs=await first_stage_inputs(db, app_state, run)
        )
        return
    config, _, _ = _pipeline_config(app_state, run, waiting.stage_key)
    inputs = Inputs.model_validate(waiting.config_snapshot["inputs"])
    await start_stage(db, app_state, run, config, inputs=inputs, pending_row=waiting)


@dataclass(frozen=True)
class MissingInput:
    """What the next stage lacks: the schemas, and the sentence that tells the user what to do."""

    schemas: tuple[str, ...]
    message: str
    #: The send-back that can repair it: `revise` (go on from where it stopped), `redo` (start
    #: again: a revise already ended the same way, or the engine cannot revise), or None when no
    #: send-back of this stage is the repair.
    repair: str | None = None
    #: The stage a send-back goes to when another stage makes what is missing (an explore round
    #: whose chosen findings the design stage locks before a confirm round), else None.
    target: str | None = None
    #: An explore round whose researcher chose findings: the researcher locks and confirms them
    #: next, so even an automatic run stops here and asks.
    explore_round: bool = False

    def error(self) -> APIError:
        return APIError(
            409, "NEXT_STAGE_INPUT_MISSING", self.message, reason="next_stage_input_missing"
        )


def _repair_offer(resumes: bool, revise_failed: bool) -> tuple[str, str]:
    """The send-back that can repair a stage's missing hand-off, and the sentence that offers it."""
    if resumes and not revise_failed:
        return "revise", (
            "Send this stage back with a note: it goes on from where it stopped, keeps the "
            "answers already given and reads your note. If it ends the same way, send it "
            "back again: it then starts afresh"
        )
    return "redo", (
        "Going on from where it stopped already ended the same way, so send this stage "
        "back to start again (redo): it rebuilds its work and asks its questions again"
        if revise_failed
        else "Send this stage back to start again (redo)"
    )


async def find_missing_input(
    db,
    app_state,
    caps,
    stage_key,
    refs,
    *,
    accepting: str | None = None,
    also: Sequence[str] = (),
    why: str = "",
    resumes: bool = False,
    revise_failed: bool = False,
) -> MissingInput | None:
    """What keeps `stage_key` from starting: an input its engine requires that `refs` do not hold,
    or a stored file that is gone; None when it can start. `accepting` is the stage being accepted;
    without it the refs are the stored inputs of a stage that starts again (send back, rerun).
    `also` lists more schemas the refs must hold, beyond the engine's required inputs. For the
    stage being accepted, `why` is the cause its engine gave, and `resumes` says that a send-back
    goes on from where it stopped; `revise_failed` that it already went on from where it stopped
    for this cause and ended the same way, so only starting it again can repair it."""
    store = app_state.file_store
    by_schema: dict[tuple[str, int], list[ArtifactRef]] = {}
    for ref in refs:
        by_schema.setdefault(parse_schema_id(ref.schema_id), []).append(ref)
    needed = [
        *caps.required_input_schemas,
        *(s for s in also if s not in caps.required_input_schemas),
    ]
    missing = [s for s in needed if parse_schema_id(s) not in by_schema]
    if missing and accepting is not None:
        cause = f" Why: {why.strip()}" if why.strip() else ""
        repair, todo = _repair_offer(resumes, revise_failed)
        held = "; ".join(f"{r.schema_id} {r.artifact_id} v{r.version}" for r in refs)
        handed = f" It would be handed: {held}." if held else ""
        return MissingInput(
            tuple(missing),
            f"The {stage_key} stage cannot start: this stage did not produce "
            f"{', '.join(missing)}.{cause}{handed} {todo}; accepting it now would only stop the "
            "next stage at once. If the cause is the data itself (too few rows, say), no "
            "send-back repairs it: start a run on a table that has what the cause names.",
            repair,
        )
    if missing:
        return MissingInput(
            tuple(missing),
            f"The {stage_key} stage cannot start again: its inputs hold no {', '.join(missing)}. "
            "Send back the stage that makes it, then try again.",
        )
    for schema in needed:
        producer = accepting
        gone = ""
        for ref in by_schema[parse_schema_id(schema)]:
            gone = f" ({ref.artifact_id} v{ref.version})"
            artifact = await db.get(RunArtifact, UUID(ref.artifact_id))
            if artifact is not None and await store.exists(artifact.storage_key):
                break
            if artifact is not None and artifact.stage_run_id is not None:
                made_by = await db.get(StageRun, artifact.stage_run_id)
                producer = made_by.stage_key if made_by else producer
        else:
            made = f", made by the {producer} stage," if producer else ""
            back = f"the {producer} stage" if producer else "the stage that made it"
            return MissingInput(
                (schema,),
                f"The {stage_key} stage cannot start: {schema}{gone}{made} is no longer stored. "
                f"Send {back} back so it makes the file again.",
            )
    return None


async def require_stage_inputs(
    db,
    app_state,
    caps,
    stage_key,
    refs,
    *,
    accepting: str | None = None,
    also: Sequence[str] = (),
) -> None:
    """Refuse to start `stage_key` unless `refs` hold every input it needs."""
    found = await find_missing_input(
        db, app_state, caps, stage_key, refs, accepting=accepting, also=also
    )
    if found is not None:
        raise found.error()


async def _next_stage_inputs(
    db, app_state, run, stage_run, artifact, pipeline, index, next_config
) -> tuple[list[ArtifactRef], MissingInput | None]:
    """The extra input refs of the next stage and what it would lack if this stage were accepted.
    Raises when the next engine cannot be asked or takes no artifact of this stage."""
    if not next_config:
        return [], None
    caps = await engine_capabilities(app_state, next_config.engine)
    takes = {parse_schema_id(schema) for schema in caps.input_schemas}
    # The next engine may read another artifact of this stage instead of its primary: the
    # execution stage publishes its evidence bundle as primary and the result package that
    # the writing stage reads beside it.
    others = await _latest_by_schema(db, stage_run.id, skip_id=artifact.id)
    if parse_schema_id(artifact.schema_id) not in takes and not any(
        parse_schema_id(schema) in takes for schema in others
    ):
        # an explore round hands the next stage nothing yet: the researcher chose findings, and
        # the stage goes back to the one that locks them, as it does when it ends the pipeline
        back = set(pipeline[index].loop_back_to)
        design = next(
            (c.stage_key for c in reversed(pipeline[:index]) if c.stage_key in back), None
        )
        chosen = (await _chosen_findings(db, app_state, stage_run) if design else None) or []
        if chosen:
            return [], MissingInput(
                (PLATFORM_EXPERIMENT_RESULT,),
                f"The {stage_run.stage_key} stage explored and the researcher chose "
                f"{len(chosen)} finding(s) to confirm; the {next_config.stage_key} stage starts "
                f"from the result of the round that tests them. Send this stage back to "
                f"{design}: it locks them with you, then the next round tests them on the "
                "sealed rows.",
                None,
                design,
                explore_round=True,
            )
        raise APIError(
            409,
            "SCHEMA_MISMATCH",
            "Next engine accepts neither the primary artifact schema nor any other artifact "
            "of this stage",
        )
    extra_refs = await _extra_input_refs(db, app_state, run, stage_run, artifact, next_config)
    missing = await find_missing_input(
        db,
        app_state,
        caps,
        next_config.stage_key,
        [artifact_ref(app_state, next_config.engine, artifact), *extra_refs],
        accepting=stage_run.stage_key,
        also=await _read_from_this_stage(app_state, pipeline[index].engine, caps),
        why=_handoff_cause(artifact),
        resumes=await _revises(app_state, pipeline[index].engine),
        revise_failed=await revise_already_failed(db, stage_run),
    )
    return extra_refs, missing


async def revise_already_failed(db, stage_run) -> bool:
    """This stage run came from a send-back that went on from where it stopped to repair a missing
    hand-off; if it ends without its hand-off again, going on cannot repair it."""
    if stage_run.origin_decision_id is None:
        return False
    decision = await db.get(StageDecision, stage_run.origin_decision_id)
    return (
        decision is not None
        and decision.action == "send_back"
        and decision.payload.get("mode") == "revise"
        and bool(decision.payload.get("repairs_missing"))
    )


async def _revises(app_state, engine) -> bool:
    """Whether a send-back of this engine's stage can revise it; False when it cannot be asked."""
    try:
        return (await engine_capabilities(app_state, engine)).revises
    except APIError:
        return False


#: The `refs.object` of the stage_gap signal that says a stage ended without what the next stage
#: needs; the stage's engine writes it with the cause, and the Platform writes it when it finds
#: the input missing, so the ledger keeps one.
NEXT_STAGE_INPUT = "next_stage_input"


#: Stands for a hand-off the engine's signal did not name by schema, so a repair is still counted.
_HANDOFF_UNNAMED = "next_stage_input"


def _handoff_signal_id(stage_key: str) -> str:
    return signal_id(SignalKind.stage_gap, stage_key, SignalRefs(object=NEXT_STAGE_INPUT))


def _handoff_cause(artifact) -> str:
    """The cause the stage's engine gave for ending without its hand-off, or empty."""
    signals = (artifact.artifact_metadata or {}).get("signals") or []
    return next(
        (
            str(s.get("detail") or "")
            for s in signals
            if isinstance(s, dict)
            and s.get("kind") == SignalKind.stage_gap.value
            and (s.get("refs") or {}).get("object") == NEXT_STAGE_INPUT
        ),
        "",
    )


async def missing_next_input(db, app_state, run, stage_run) -> MissingInput | None:
    """What the next stage would lack if this completed stage were accepted, by the check
    ``accept_stage`` makes. None when nothing is missing, and when the check cannot be made (the
    engine is down, say): the usual path then handles the stage."""
    pipeline = app_state.settings.pipelines[run.pipeline_key]
    index = next(i for i, config in enumerate(pipeline) if config.stage_key == stage_run.stage_key)
    next_config = pipeline[index + 1] if index + 1 < len(pipeline) else None
    primary_id = stage_run.config_snapshot.get("published_artifact_id")
    artifact = await db.get(RunArtifact, UUID(primary_id)) if primary_id else None
    if artifact is None:
        return None
    if next_config is None:
        # chosen findings go back to the nearest stage this one may loop back to: the one that
        # wrote the plan its next round tests
        back = set(pipeline[index].loop_back_to)
        earlier = reversed(pipeline[:index])
        design = next((c.stage_key for c in earlier if c.stage_key in back), None)
        return await _unhanded_result(
            db, app_state, pipeline[index].engine, stage_run, artifact, design
        )
    try:
        _, missing = await _next_stage_inputs(
            db, app_state, run, stage_run, artifact, pipeline, index, next_config
        )
    except APIError:
        return None
    if missing is None and (cause := _handoff_cause(artifact).strip()):
        # the engine says it made no hand-off its own contract declares for the next stage (the
        # lock of the design stage, say), though the next engine does not require it by schema:
        # accepting the stage would only stop the next one, so the researcher is told now
        repair, todo = _repair_offer(
            await _revises(app_state, pipeline[index].engine),
            await revise_already_failed(db, stage_run),
        )
        # the schemas the engine names as not made, so a revise that ends the same way is known
        made_not = tuple(dict.fromkeys(re.findall(r"(\S+/v\d+) was not made", cause)))
        return MissingInput(
            made_not or (_HANDOFF_UNNAMED,),
            f"The {stage_run.stage_key} stage ended without a hand-off the {next_config.stage_key} "
            f"stage needs. Why: {cause} {todo}; accepting it now would only stop the next stage.",
            repair,
        )
    return missing


async def _unhanded_result(
    db, app_state, engine, stage_run, artifact, design: str | None = None
) -> MissingInput | None:
    """The last stage of a pipeline ends without the result package its engine makes: nothing is
    handed over to the researcher or to a manuscript. Unlike a stage the next one cannot start
    from, this one can still be accepted (an inconclusive study is the researcher's to take); the
    gap stays on the stage as an open signal until they do. None when the engine makes no result
    package, when it was made, and when the engine cannot be asked."""
    try:
        caps = await engine_capabilities(app_state, engine)
    except APIError:
        return None
    wanted = parse_schema_id(PLATFORM_EXPERIMENT_RESULT)
    if not any(parse_schema_id(out.schema_id) == wanted for out in caps.output_schemas):
        return None
    made = {parse_schema_id(s) for s in await _latest_by_schema(db, stage_run.id)}
    if artifact.schema_id:
        made.add(parse_schema_id(artifact.schema_id))
    if wanted in made:
        return None
    chosen = (await _chosen_findings(db, app_state, stage_run) if design else None) or []
    if chosen:
        # an explore round: the researcher chose findings to confirm, and the package comes from
        # the round that tests them after the design stage locks them
        return MissingInput(
            (PLATFORM_EXPERIMENT_RESULT,),
            f"The {stage_run.stage_key} stage explored and the researcher chose "
            f"{len(chosen)} finding(s) to confirm; the result package comes from the round that "
            f"tests them. Send this stage back to {design}: it locks them with you, then the "
            "next round tests them on the sealed rows.",
            None,
            design,
            explore_round=True,
        )
    cause = _handoff_cause(artifact)
    repair, _ = _repair_offer(caps.revises, await revise_already_failed(db, stage_run))
    why = f" Why: {cause.strip()}" if cause.strip() else ""
    return MissingInput(
        (PLATFORM_EXPERIMENT_RESULT,),
        f"The {stage_run.stage_key} stage ended without {PLATFORM_EXPERIMENT_RESULT}: this run "
        f"hands over no result package.{why} Accept the stage as it stands to take it without "
        "a package, or send it back to try for one.",
        repair,
    )


async def _end_on_missing_input(db, run, stage_run, missing: MissingInput) -> None:
    """A completed stage the next one cannot start from: nobody can accept it, so the PI is not
    asked. The primary artifact carries a stage_gap signal. A researcher is told what is missing;
    an automatic run ends here as completed with the gap recorded, except after an explore round
    with chosen findings: locking and confirming them is the researcher's, so it asks too."""
    artifact = await db.get(RunArtifact, UUID(stage_run.config_snapshot["published_artifact_id"]))
    signal = Signal(
        kind=SignalKind.stage_gap,
        layer="L2",
        severity=SignalSeverity.major,
        stage=stage_run.stage_key,
        refs=SignalRefs(object=NEXT_STAGE_INPUT),
        info_tier=InfoTier.i0,
        detail=missing.message,
    )
    metadata = dict(artifact.artifact_metadata or {})
    # the engine's own signal on the same object is replaced: the message holds its cause
    kept = [
        s
        for s in metadata.get("signals") or []
        if not (isinstance(s, dict) and s.get("id") == _handoff_signal_id(stage_run.stage_key))
    ]
    metadata["signals"] = [*kept, signal.model_dump(mode="json")]
    artifact.artifact_metadata = metadata
    words = {"missing": list(missing.schemas), "text": missing.message, "repair": missing.repair}
    if missing.target:
        words["target_stage_key"] = missing.target
    reason = {"kind": "stage_outcome", "reason": "next_stage_input_missing"}
    if run.interaction_mode != "auto" or missing.explore_round:
        await emit_attention(db, run, stage_run, reason | words)
        return
    append_run_event(
        db,
        run,
        stage_run,
        "decision.recorded",
        {
            "action": "end",
            "policy": "missing_next_stage_input",
            "missing": list(missing.schemas),
            "gap": missing.message,
        },
        actor="system",
    )
    add_note(db, run, "observation", missing.message, "pi", stage_key=stage_run.stage_key)
    info_attention(db, run, stage_run, reason | words)
    before = run.status
    run.status, run.finished_at = "completed", datetime.now(UTC)
    record_audit(
        db,
        actor_user_id=None,
        action="run.status_changed",
        resource_type="run",
        resource_id=run.id,
        project_id=run.project_id,
        details={"before": before, "after": "completed"},
    )


async def _read_from_this_stage(app_state, engine, next_caps) -> list[str]:
    """What the next engine reads from the stage before it and the engine of this stage makes."""
    if not next_caps.reads_from_previous:
        return []
    made = {
        parse_schema_id(o.schema_id)
        for o in (await engine_capabilities(app_state, engine)).output_schemas
    }
    return [s for s in next_caps.reads_from_previous if parse_schema_id(s) in made]


async def _latest_by_schema(db, stage_run_id, skip_id=None) -> dict[str, RunArtifact]:
    rows = await db.scalars(
        select(RunArtifact)
        .where(RunArtifact.stage_run_id == stage_run_id, RunArtifact.schema_id.is_not(None))
        .order_by(RunArtifact.schema_id, RunArtifact.version)
    )
    return {a.schema_id: a for a in rows if a.id != skip_id}


async def _chosen_findings(db, app_state, stage_run) -> list[ChosenFinding] | None:
    """The findings the sending stage's artifacts name as chosen for confirmation: the first
    non-empty ``chosen_findings`` list among them that reads as findings. An empty list is the
    selection cleared (``[]``); an artifact that holds no such list sent nothing (None)."""
    cleared = False
    for artifact in (await _latest_by_schema(db, stage_run.id)).values():
        body = b"".join([chunk async for chunk in app_state.file_store.open(artifact.storage_key)])
        if b"chosen_findings" not in body:
            continue
        try:
            found = json.loads(body).get("chosen_findings")
            chosen = [ChosenFinding.model_validate(item) for item in found or []]
        except (ValueError, AttributeError):  # pydantic's ValidationError is a ValueError
            continue
        if chosen:
            return chosen
        cleared = cleared or found == []
    return [] if cleared else None


async def _explored_tree(db, run) -> dict[str, RunArtifact]:
    """The research tree of the explore round whose chosen findings the latest send-back carried,
    as an input of the round that confirms them; empty when no send-back chose findings. The
    explore round is superseded by that send-back, so the walk over accepted stages never
    reaches it."""
    sent = await db.scalars(
        select(StageDecision)
        .join(StageRun, StageDecision.stage_run_id == StageRun.id)
        .where(StageRun.research_run_id == run.id, StageDecision.action == "send_back")
        .order_by(StageDecision.decided_at.desc())
    )
    for decision in sent:
        if not decision.payload.get("chosen_findings"):
            continue
        found = await _latest_by_schema(db, decision.stage_run_id)
        if tree := {k: a for k, a in found.items() if k == EXECUTION_RESEARCH_TREE}:
            return tree
    return {}


async def _extra_input_refs(
    db, app_state, run, stage_run, primary, next_config
) -> list[ArtifactRef]:
    """What else the next engine gets, of the schemas it accepts: the latest version of each other
    artifact of the stage just accepted, then of each earlier accepted stage, nearest first. One
    artifact per schema: the nearest wins. The primary's schema is never repeated. A dataset run
    adds its dataset when the engine accepts it. The research tree of the explore round that
    chose the findings goes to an engine that accepts it."""
    if next_config is None:
        return []
    caps = await engine_capabilities(app_state, next_config.engine)
    accepted = {parse_schema_id(schema) for schema in caps.input_schemas}
    chosen: dict[str, RunArtifact] = {}

    def take(found):
        for schema_id, artifact in found.items():
            if (
                schema_id != primary.schema_id
                and schema_id not in chosen
                and parse_schema_id(schema_id) in accepted
            ):
                chosen[schema_id] = artifact

    take(await _latest_by_schema(db, stage_run.id, skip_id=primary.id))
    take(await _explored_tree(db, run))
    pipeline = app_state.settings.pipelines[run.pipeline_key]
    index = next(i for i, config in enumerate(pipeline) if config.stage_key == stage_run.stage_key)
    for config in reversed(pipeline[:index]):
        # The newest accepted run of the stage; a send-back supersedes the runs it replaces.
        earlier = await db.scalar(
            select(StageRun)
            .where(
                StageRun.research_run_id == run.id,
                StageRun.stage_key == config.stage_key,
                StageRun.status == "ACCEPTED",
                StageRun.iteration <= stage_run.iteration,
            )
            .order_by(StageRun.iteration.desc(), StageRun.created_at.desc())
            .limit(1)
        )
        if earlier is not None:
            take(await _latest_by_schema(db, earlier.id))
    refs = [
        artifact_ref(app_state, next_config.engine, artifact, primary=False)
        for artifact in chosen.values()
    ]
    if (
        run.dataset_version_id is not None
        and primary.schema_id != PLATFORM_DATASET
        and parse_schema_id(PLATFORM_DATASET) in accepted
    ):
        version = await db.get(DatasetVersion, run.dataset_version_id)
        if version.storage == "platform":
            refs.append(dataset_ref(app_state, next_config.engine, version, primary=False))
        if run.validation_dataset_version_id is not None:
            validation = await db.get(DatasetVersion, run.validation_dataset_version_id)
            refs.append(dataset_ref(app_state, next_config.engine, validation, primary=False))
    return refs


def validate_selection(stage_run, selection):
    """The stage's final selection (else its last gate's) names the ids it accepts. The Platform
    checks set membership only; it never opens the artifact."""
    offered = stage_run.config_snapshot.get("selection")
    if offered is None:
        return
    noun = offered["noun_singular"]
    ids = selection.get(offered["key"]) or []
    if not ids:
        raise APIError(422, "INVALID_SELECTION", f"Select at least one {noun}")
    if not set(ids) <= set(offered["valid_ids"]):
        raise APIError(422, "INVALID_SELECTION", f"Selection contains an unknown {noun} id")


async def _relock(db, model, key):
    """Re-read a row under lock after an engine call, so callbacks that committed are visible.
    Pending rows are flushed first: the refresh would otherwise reset `last_seq` under an
    unflushed run event and the next event would reuse its seq."""
    await db.flush()
    return await db.scalar(
        select(model)
        .where(model.id == key)
        .with_for_update()
        .execution_options(populate_existing=True)
    )


def _consultation_payload(consultation_id) -> dict:
    return {"consultation_id": str(consultation_id)} if consultation_id else {}


def _audit_decision(db, run, stage_run, decision) -> None:
    """Every decision on a stage, by a person, the AI PI or the system, for the activity feed and
    the project record."""
    record_decision(db, run, stage_run, decision)
    record_audit(
        db,
        actor_user_id=decision.decided_by_user_id,
        action="run.decision_recorded",
        resource_type="run",
        resource_id=run.id,
        project_id=run.project_id,
        details={
            "decision": decision.action,
            "stage_key": stage_run.stage_key,
            "decided_by": decision.actor,
        },
    )


def _decision_event(db, run, stage_run, decision, extra=None, *, actor):
    _audit_decision(db, run, stage_run, decision)
    payload = (
        {"action": decision.action}
        | (extra or {})
        | _consultation_payload(decision.payload.get("consultation_id"))
    )
    if decision.reason:
        payload["reason"] = decision.reason
    append_run_event(db, run, stage_run, "decision.recorded", payload, actor=actor)


async def answer_stage_gate(
    db,
    app_state,
    stage_run,
    answer: GateAnswer,
    *,
    actor: Actor,
    user_id,
    reason=None,
    decided_by=None,
    gate_id=None,
    consultation_id=None,
    event_extra=None,
    gate_digest=None,
):
    """Record a gate answer and send it to the engine. Researcher and PI share this path.

    A person's answer is bound to the digest of the gate as it stands (`gate_digest`, when the
    client sends the one it saw, must match: 409 RECEIPT_STALE otherwise) and, once the engine
    applied it, leaves an authority receipt.

    `answer.actor` and `answer.decided_by` are replaced: the engine hears `user`, or `system`
    with `decided_by` for the PI. `gate_id` defaults to the stage's open gate.
    """
    gate_id = gate_id or (stage_run.open_gate or {}).get("gate_id")
    if gate_id is None:
        raise APIError(409, "GATE_NOT_OPEN", "Gate is not open")
    wire, by = wire_actor(actor, user_id, decided_by)
    payload = answer.model_dump(mode="json", exclude={"actor", "decided_by"})
    answer = answer.model_copy(update={"actor": wire, "decided_by": by})
    decision = await db.scalar(
        select(StageDecision).where(
            StageDecision.stage_run_id == stage_run.id, StageDecision.gate_id == gate_id
        )
    )
    retry = decision is not None
    if decision is not None:
        # The same answer again is a retry; a different one cannot reopen the gate.
        if {
            k: v
            for k, v in decision.payload.items()
            if k not in ("consultation_id", "gate_digest", *QUESTION_KEYS)
        } != payload:
            raise APIError(409, "GATE_NOT_OPEN", "Gate was already answered")
        if decision.actor == "user":
            # A retry reaches the engine as the original decision maker: the same answer.
            answer = answer.model_copy(update={"decided_by": str(decision.decided_by_user_id)})
        if decision.status == "applied":
            return decision
    else:
        if not stage_run.open_gate or stage_run.open_gate.get("gate_id") != gate_id:
            raise APIError(409, "GATE_NOT_OPEN", "Gate is not open")
        validate_gate_action(stage_run.open_gate, answer)
        seen = digest_of(stage_run.open_gate)
        if gate_digest is not None and gate_digest != seen:
            raise APIError(
                409,
                "RECEIPT_STALE",
                "The question changed since you read it. Read it again, then answer.",
            )
        decision = StageDecision(
            stage_run_id=stage_run.id,
            gate_id=gate_id,
            action=DECISION_ACTION[answer.action],
            payload=payload
            | _consultation_payload(consultation_id)
            | gate_question(stage_run.open_gate)
            | {"gate_digest": seen},
            actor=actor,
            reason=reason,
            status="pending",
            decided_by_user_id=user_id,
        )
        db.add(decision)
        await db.flush()
    if not stage_run.engine_run_id:
        raise APIError(409, "STAGE_STATE_CONFLICT", "Stage has not started on the engine")
    decision_id, run_id, stage_id = decision.id, stage_run.research_run_id, stage_run.id
    engine_key, engine_run_id = stage_run.engine_key, stage_run.engine_run_id
    # The engine goes on with the model leases it was given at start: a gate answered after
    # they ran out would leave its agents only refusals. Give them their time again.
    await db.execute(
        update(ModelLease)
        .where(ModelLease.stage_run_id == stage_id, ModelLease.revoked_at.is_(None))
        .values(
            expires_at=datetime.now(UTC)
            + timedelta(seconds=app_state.settings.model_gateway_lease_ttl_seconds)
        )
    )
    # The engine calls back while it answers; commit first so the callback sees the stage.
    await db.commit()
    # A resend of the same answer after a lost reply is applied once: the engine answers it with
    # the run state, not GATE_NOT_OPEN.
    try:
        await gateway.answer_gate(
            app_state, engine_key, engine_run_id, gate_id, answer, stage_run_id=stage_id
        )
    except EngineUnavailable:
        raise APIError(503, "ENGINE_UNAVAILABLE", "Engine could not be reached") from None
    except EngineRejected as exc:
        # A retry may be refused because the engine applied the first send and moved on to the
        # next gate; the recorded decision is then the only trace of that answer, so it stays.
        if not retry:
            await db.delete(await db.get(StageDecision, decision_id))
            await db.commit()
        message = "Engine rejected the answer"
        raise APIError(
            409 if exc.status_code == 409 else 422,
            exc.code,
            f"{message}: {exc.detail}" if exc.detail else message,
        ) from None
    run = await _relock(db, ResearchRun, run_id)
    stage_run = await _relock(db, StageRun, stage_id)
    decision = await db.get(StageDecision, decision_id, populate_existing=True)
    decision.status = "applied"
    if decision.actor == "user":
        await record_authority(
            db,
            project_id=run.project_id,
            decision_ref=f"gate:{stage_id}:{gate_id}",
            subject_type="gate",
            subject_id=gate_id[:64],
            # A decision recorded before answers were bound to a digest is bound to itself.
            subject_digest=decision.payload.get("gate_digest") or digest_of(decision.payload),
            decided_by_user_id=decision.decided_by_user_id,
        )
    # The choice itself, so a client replaying the run can show what was decided.
    choice = {
        key: decision.payload[key]
        for key in ("option_id", "text", "params", "findings")
        if decision.payload.get(key)
    }
    _decision_event(
        db,
        run,
        stage_run,
        decision,
        {"gate_id": gate_id} | choice | (event_extra or {}),
        actor=actor,
    )
    return decision


def _pipeline_config(app_state, run, stage_key):
    pipeline = app_state.settings.pipelines[run.pipeline_key]
    index = next(i for i, config in enumerate(pipeline) if config.stage_key == stage_key)
    return pipeline[index], index, pipeline


async def _stage_runs(db, run):
    return list(
        await db.scalars(
            select(StageRun)
            .where(StageRun.research_run_id == run.id)
            .order_by(StageRun.iteration, StageRun.created_at)
        )
    )


def _open_counts(review) -> dict[str, int]:
    """Open findings of a review by severity; a closed (fixed or resolved) one is not counted."""
    counts = {"blocking": 0, "major": 0, "minor": 0}
    for finding in review.findings:
        if finding.open:
            counts[f"{finding.severity}"] += 1
    return counts


def _completed_text(open_counts: dict[str, int] | None) -> str:
    """What the researcher reads when a stage completes: that it did, and how many blocking and
    major findings of its review are still open, since a completed stage may hold some."""
    text = "The stage is complete."
    blocking, major = (open_counts or {}).get("blocking", 0), (open_counts or {}).get("major", 0)
    if blocking or major:
        text += f" It is complete with {blocking} blocking and {major} major findings still open."
    return text


async def _latest_review_or_none(db, app_state, stage_run):
    try:
        return await latest_review(db, app_state, stage_run)
    except ReviewUnreadable:
        return None


async def append_iteration_summary(db, app_state, run, stage_run) -> None:
    """Record how a revised or redone stage stands: its open findings (from its last review) and
    the same open counts for the stage's previous completion. No engine answers a finding the
    researcher sent, so `answered` and `needs_redo_ids` stay at zero and empty; the keys stay for
    the wire. Display only: it decides nothing."""
    review = await _latest_review_or_none(db, app_state, stage_run)
    previous_open = None
    earlier = await db.scalars(
        select(StageRun)
        .where(
            StageRun.research_run_id == run.id,
            StageRun.stage_key == stage_run.stage_key,
            StageRun.id != stage_run.id,
            StageRun.iteration < stage_run.iteration,
            StageRun.status.in_(("COMPLETED", "ACCEPTED", "SUPERSEDED")),
        )
        .order_by(StageRun.iteration.desc(), StageRun.created_at.desc())
    )
    previous = next((r for r in earlier if r.config_snapshot.get("published_artifact_id")), None)
    if previous is not None and (before := await _latest_review_or_none(db, app_state, previous)):
        previous_open = _open_counts(before)
    append_run_event(
        db,
        run,
        stage_run,
        "iteration.summary",
        {
            "iteration": stage_run.iteration,
            "stage_key": stage_run.stage_key,
            "open": _open_counts(review) if review else None,  # no review: nothing to judge
            "answered": {"fixed": 0, "declined": 0, "needs_redo": 0},
            "needs_redo_ids": [],
            "previous": {"open": previous_open} if previous_open else None,
        },
    )


def advice_from_summary(summary: dict) -> str | None:
    """One line for the researcher, by the first rule that applies (display only)."""
    if summary.get("needs_redo_ids"):
        return "A redo is needed: " + ", ".join(summary["needs_redo_ids"])
    now = summary.get("open")
    if now is None:
        return None
    if now["blocking"] + now["major"] == 0:
        return "Converged: no major findings remain"
    before = (summary.get("previous") or {}).get("open")
    if before and now["blocking"] + now["major"] >= before["blocking"] + before["major"]:
        return "This iteration did not reduce the major findings; consider stopping or a redo"
    return None


async def run_advice(db, run) -> str | None:
    """The advice for the run's latest stage row, when it is completed and was iterated."""
    if run.iteration < 2:
        return None
    stage = await db.scalar(
        select(StageRun)
        .where(StageRun.research_run_id == run.id)
        .order_by(StageRun.iteration.desc(), StageRun.created_at.desc())
        .limit(1)
    )
    if stage is None or stage.status not in {"COMPLETED", "ACCEPTED"}:
        return None
    payload = await db.scalar(
        select(RunEvent.payload)
        .where(
            RunEvent.run_id == run.id,
            RunEvent.stage_run_id == stage.id,
            RunEvent.type == "iteration.summary",
        )
        .order_by(RunEvent.seq.desc())
        .limit(1)
    )
    return advice_from_summary(payload) if payload else None


async def _require_no_other_active_run(db, run):
    if await db.scalar(
        select(ResearchRun.id).where(
            ResearchRun.project_id == run.project_id,
            ResearchRun.id != run.id,
            active_run_filter(),
        )
    ):
        raise APIError(409, "PROJECT_HAS_ACTIVE_RUN", "Project already has an active run")


async def send_back(
    db,
    app_state,
    stage_run,
    *,
    target_stage_key,
    note,
    artifact_ids,
    actor: Actor,
    user_id,
    reason=None,
    decided_by=None,
    consultation_id=None,
    mode: Literal["revise", "redo"] | None = None,
    findings=(),
    start_after: datetime | None = None,
):
    """Send a COMPLETED or ACCEPTED stage back to `target_stage_key`: a new iteration.

    The target is a stage in `loop_back_to`, or the stage itself (refine). An ACCEPTED stage
    of the current iteration qualifies when the run is completed, or no stage of the iteration
    is PENDING or RUNNING; a finished run is reopened.
    `redo` starts the target again with the note as feedback. `revise` asks it to change its
    last published artifact where `findings` (objects with locator, issue, suggestion, severity,
    category) point; without `mode`, findings mean revise and none mean redo, except a completed
    stage sent back to itself that lacks what the next stage needs: when its engine revises, it
    goes on from where it stopped (revise), with the missing input and its cause in the note.
    With `start_after` the new stage row waits for the sweep (see `start_stage`).
    Returns the decision; the new stage run has it as `origin_decision_id`.
    """
    findings = list(findings)
    chose = mode is not None or bool(findings)
    repairs_missing: list[str] = []
    mode = mode or ("revise" if findings else "redo")
    feedback_note = note
    run = await db.get(ResearchRun, stage_run.research_run_id)
    if stage_run.status == "ACCEPTED":
        busy = await db.scalar(
            select(StageRun.id).where(
                StageRun.research_run_id == run.id,
                StageRun.iteration == run.iteration,
                StageRun.status.in_(("PENDING", "RUNNING")),
            )
        )
        if stage_run.iteration != run.iteration or (run.status != "completed" and busy):
            raise APIError(409, "STAGE_STATE_CONFLICT", "Stage is not completed")
    elif stage_run.status != "COMPLETED":
        raise APIError(409, "STAGE_STATE_CONFLICT", "Stage is not completed")
    config, _, pipeline = _pipeline_config(app_state, run, stage_run.stage_key)
    if target_stage_key not in {*config.loop_back_to, stage_run.stage_key}:
        raise APIError(422, "LOOP_BACK_NOT_DECLARED", "Stage cannot loop back to that stage")
    admitted, _ = await run_settings(db, run.id, run.project_id)
    # A send-back out of a stage that published evidence records starts a new evidence round.
    # A refine of that stage itself does not.
    starts_round = target_stage_key != stage_run.stage_key and await has_evidence_records(
        db, stage_run
    )
    # Each limit counts its own kind of send-back: a new evidence round (the first round's
    # findings going to their confirmation, say) is a round, and only max_rounds holds it; every
    # other send-back (a stage done again, a revision) is a loop, and max_iterations holds those.
    # The iteration counter rises with both, so the loops are the iterations less the rounds.
    if starts_round and run.round >= admitted.max_rounds:
        raise APIError(
            409,
            "MAX_ROUNDS_REACHED",
            "The run has used all its evidence rounds. Accept the stage, or raise max_rounds "
            "in the platform settings.",
        )
    if not starts_round and loops_exhausted(run, admitted):
        raise APIError(409, "MAX_ITERATIONS_REACHED", "The run reached its maximum iterations")
    reopen = run.status in {"completed", "failed", "stopped"}
    if reopen:
        await _require_no_other_active_run(db, run)
    target, target_index, _ = _pipeline_config(app_state, run, target_stage_key)
    caps = await engine_capabilities(app_state, target.engine)
    rows = await _stage_runs(db, run)
    same_target = [row for row in rows if row.stage_key == target_stage_key]
    last = same_target[-1]
    await require_stage_inputs(
        db,
        app_state,
        caps,
        target_stage_key,
        Inputs.model_validate(last.config_snapshot["inputs"]).artifacts,
    )
    if (
        not chose
        and caps.revises
        and target_stage_key == stage_run.stage_key
        and stage_run.status == "COMPLETED"
        and (missing := await missing_next_input(db, app_state, run, stage_run)) is not None
    ):
        # The repair the stop offered: going on from where it stopped keeps what was answered,
        # unless that already ended the same way; then only starting again can repair it.
        mode = missing.repair or "redo"
        repairs_missing = list(missing.schemas)
        if missing.message not in (note or ""):
            feedback_note = "\n\n".join(filter(None, [missing.message, note]))
    revision_findings: list[Finding] = []
    if mode == "redo" and findings:
        raise APIError(
            422, "FINDINGS_NEED_REVISE", "Findings are answered only in a revision: use mode revise"
        )
    if mode == "revise":
        if not caps.revises:
            raise APIError(
                409,
                "REVISION_NOT_SUPPORTED",
                f"The {target_stage_key} stage cannot be revised. Redo it instead.",
            )
        if not findings and not (feedback_note and feedback_note.strip()):
            raise APIError(422, "REVISION_EMPTY", "Add a finding or a note to revise the stage")
        anchor_id = (last.config_snapshot or {}).get("published_artifact_id")
        if not last.engine_run_id or not anchor_id:
            raise APIError(
                409,
                "REVISION_NOT_POSSIBLE",
                "The stage has no published result to revise. Redo it instead.",
            )
        revision_findings = [
            Finding(
                finding_id=f"R{number}",
                anchor=Anchor(artifact_id=anchor_id, locator=item.locator),
                severity=item.severity,
                category=item.category,
                issue=item.issue,
                suggestion=item.suggestion,
                author="researcher" if actor == "user" else "pi",
            )
            for number, item in enumerate(findings, start=1)
        ]
    from_target = {config.stage_key for config in pipeline[target_index:]}
    superseded = [
        row
        for row in rows
        if row.iteration == run.iteration
        and row.stage_key in from_target
        and row.status in {"COMPLETED", "ACCEPTED"}
    ]
    findings_json = [item.model_dump(mode="json") for item in revision_findings]
    sent = (
        await _chosen_findings(db, app_state, stage_run)
        if target_stage_key != stage_run.stage_key
        else None
    )
    chosen = sent or []
    # A send-back with no selection uses the target's last selection on a cross-stage return
    # or when revising that result in place. A same-stage redo starts fresh. An empty list
    # explicitly sent by the researcher clears the prior selection.
    carried = sent is None and (target_stage_key != stage_run.stage_key or mode == "revise")
    if carried:
        chosen = list(Inputs.model_validate(last.config_snapshot["inputs"]).chosen_findings)
    decision = StageDecision(
        stage_run_id=stage_run.id,
        action="send_back",
        actor=actor,
        decided_by_user_id=user_id,
        reason=reason,
        payload={
            "target_stage_key": target_stage_key,
            "note": note,
            "artifact_ids": artifact_ids,
            "mode": mode,
        }
        | ({"repairs_missing": repairs_missing} if repairs_missing else {})
        | ({"findings": findings_json} if revision_findings else {})
        | ({"chosen_findings": [c.model_dump(mode="json") for c in chosen]} if chosen else {})
        | ({"chosen_findings_carried": True} if carried and chosen else {})
        | ({"decided_by": decided_by} if decided_by else {})
        | _consultation_payload(consultation_id),
    )
    db.add(decision)
    for row in superseded:
        transition(row, "supersede")
        row.open_gate, row.waiting_input = None, False
        append_run_event(db, run, row, "stage.status_changed", {"status": "SUPERSEDED"})
    await db.flush()
    history = []
    for row in same_target:
        artifact_id = row.config_snapshot.get("published_artifact_id")
        artifact = await db.get(RunArtifact, UUID(artifact_id)) if artifact_id else None
        if row.status == "SUPERSEDED" and artifact is not None:
            history.append(artifact_ref(app_state, target.engine, artifact))
    inputs = Inputs.model_validate(last.config_snapshot["inputs"]).model_copy(
        update={
            # the chosen findings are this send-back's own: a stale list is dropped
            "chosen_findings": chosen,
            "feedback": [
                PipelineFeedback(
                    source_stage_key=stage_run.stage_key,
                    note=feedback_note,
                    artifact_ids=artifact_ids,
                    findings=revision_findings,
                )
            ],
            # A revision needs the run that made the artifact; a redo takes it only when the
            # engine reuses a prior run.
            "prior_engine_run_id": last.engine_run_id
            if mode == "revise" or caps.reuses_prior_run
            else None,
            "revision": mode == "revise",
            "history": history,
        }
    )
    run.iteration += 1
    if starts_round:
        run.round += 1
    if reopen:
        run.status, run.finished_at, run.failure_message = "running", None, None
    _decision_event(
        db, run, stage_run, decision, {"target_stage_key": target_stage_key}, actor=actor
    )
    append_run_event(
        db,
        run,
        stage_run,
        "iteration.started",
        {
            "iteration": run.iteration,
            "target_stage_key": target_stage_key,
            "from_stage_run_id": str(stage_run.id),
            "mode": mode,
            "findings": findings_json,
        },
        actor=actor,
    )
    await start_stage(
        db,
        app_state,
        run,
        target,
        inputs=inputs,
        prior_stage_run_id=last.id,
        origin_decision_id=decision.id,
        start_after=start_after,
    )
    return decision


async def rerun_stage(
    db,
    app_state,
    stage_run,
    *,
    actor: Actor,
    user_id,
    reason=None,
    decided_by=None,
    consultation_id=None,
    start_after: datetime | None = None,
    fresh: bool = False,
    inputs: Inputs | None = None,
    max_heals: int | None = None,
):
    """Start a FAILED or STOPPED stage again in the same iteration with the same inputs, or with
    `inputs` when the caller read them again. With `start_after` the new row waits for the sweep
    (see `start_stage`). With `fresh` the engine starts from step 1 instead of keeping the
    finished steps. `max_heals` is the automatic-rerun bound the decision records."""
    if stage_run.status not in {"FAILED", "STOPPED"}:
        raise APIError(409, "STAGE_STATE_CONFLICT", "Stage has not failed or stopped")
    run = await db.get(ResearchRun, stage_run.research_run_id)
    again = await db.scalar(select(StageRun).where(StageRun.prior_stage_run_id == stage_run.id))
    if again is not None and actor != "system" and _waits_for_heal(again):
        return await _start_heal_now(db, app_state, run, stage_run, again, actor, user_id, reason)
    if stage_run.iteration != run.iteration or again is not None:
        raise APIError(409, "STAGE_STATE_CONFLICT", "Stage was already started again")
    await _require_no_other_active_run(db, run)
    config, _, _ = _pipeline_config(app_state, run, stage_run.stage_key)
    caps = None
    try:
        caps = await engine_capabilities(app_state, config.engine)
        reuses = caps.reuses_prior_run
    except APIError as exc:
        if start_after is None or exc.code != "ENGINE_UNAVAILABLE":
            raise
        reuses = True  # the engine is down; an engine that reuses nothing ignores the prior run
    inputs = inputs or Inputs.model_validate(stage_run.config_snapshot["inputs"])
    if caps is not None:
        await require_stage_inputs(db, app_state, caps, stage_run.stage_key, inputs.artifacts)
    lost = (stage_run.failure or {}).get("code") == FAILURE_ENGINE_RUN_LOST
    if fresh:
        inputs = inputs.model_copy(update={"prior_engine_run_id": None})
    elif inputs.revision:
        pass  # a revision starts again from the run it revises, which holds the accepted artifact
    elif reuses and stage_run.engine_run_id and not lost:
        inputs = inputs.model_copy(update={"prior_engine_run_id": stage_run.engine_run_id})
    decision = StageDecision(
        stage_run_id=stage_run.id,
        action="rerun",
        actor=actor,
        decided_by_user_id=user_id,
        reason=reason,
        payload=({"decided_by": decided_by} if decided_by else {})
        | ({"fresh": True} if fresh else {})
        | ({"max_heals": max_heals} if max_heals is not None else {})
        | _consultation_payload(consultation_id),
    )
    db.add(decision)
    await db.flush()
    _decision_event(db, run, stage_run, decision, actor=actor)
    run.status, run.finished_at, run.failure_message = "running", None, None
    await start_stage(
        db,
        app_state,
        run,
        config,
        inputs=inputs,
        prior_stage_run_id=stage_run.id,
        origin_decision_id=decision.id,
        start_after=start_after,
    )
    return decision


def _waits_for_heal(row) -> bool:
    """An automatic rerun that has not reached its engine yet."""
    return (
        row.status == "PENDING"
        and row.engine_run_id is None
        and bool((row.config_snapshot or {}).get("start_after"))
    )


async def _start_heal_now(db, app_state, run, failed, row, actor, user_id, reason):
    """The researcher does not wait for a scheduled automatic rerun: start it now."""
    decision = StageDecision(
        stage_run_id=failed.id,
        action="rerun",
        actor=actor,
        decided_by_user_id=user_id,
        reason=reason or "Started the scheduled rerun now",
        payload={"started_now": str(row.id)},
    )
    db.add(decision)
    await db.flush()
    _decision_event(db, run, failed, decision, actor=actor)
    row.config_snapshot = {k: v for k, v in row.config_snapshot.items() if k != "start_after"}
    row.create_unconfirmed_since = None
    config, _, _ = _pipeline_config(app_state, run, row.stage_key)
    inputs = Inputs.model_validate(row.config_snapshot["inputs"])
    await start_stage(db, app_state, run, config, inputs=inputs, pending_row=row)
    return decision


async def stop_research_run(
    db,
    app_state,
    run,
    *,
    actor: Actor,
    user_id,
    reason=None,
    decided_by=None,
    consultation_id=None,
):
    """Cancel the open stage on its engine; the stage becomes STOPPED and the run `stopped`.
    A run still open with no open stage (it waits for its first charter) has nothing to cancel:
    it only ends, and there is no stage for a decision row, so this returns None."""
    stage = await db.scalar(
        select(StageRun)
        .where(
            StageRun.research_run_id == run.id,
            StageRun.status.in_(("PENDING", "RUNNING", "COMPLETED")),
        )
        .order_by(StageRun.iteration.desc(), StageRun.created_at.desc())
        .limit(1)
    )
    if stage is None:
        if not run_active(run):
            raise APIError(409, "RUN_FINISHED", "Run has no stage to stop")
        before = run.status
        run.status, run.finished_at = "stopped", datetime.now(UTC)
        append_run_event(
            db,
            run,
            None,
            "decision.recorded",
            {"action": "stop"} | ({"reason": reason} if reason else {}),
            actor=actor,
        )
        record_audit(
            db,
            actor_user_id=user_id,
            action="run.status_changed",
            resource_type="run",
            resource_id=run.id,
            project_id=run.project_id,
            details={"before": before, "after": "stopped"},
        )
        await db.flush()
        return None
    run_id, stage_id, engine_run_id = run.id, stage.id, stage.engine_run_id
    engine_key, running = stage.engine_key, stage.status in {"PENDING", "RUNNING"}
    # The engine calls back while it cancels; commit first to release the row locks.
    await db.commit()
    if running and engine_run_id:
        # The stop holds whatever the engine answers: a closed stage gets no model call (its
        # leases are refused), so it spends nothing more. A cancel the engine did not get stays
        # an `unknown` command, which the sweep sends again (`resend_lost_cancels`).
        try:
            await gateway.cancel(app_state, engine_key, engine_run_id)
        except EngineUnavailable:
            logger.warning("Stopping stage run %s: its engine is not reachable", stage_id)
        except EngineRejected as exc:
            if exc.status_code not in {404, 409}:  # gone or already ended: nothing to say
                logger.warning("Stopping stage run %s: the engine refused the cancel", stage_id)
    run = await _relock(db, ResearchRun, run_id)
    stage = await _relock(db, StageRun, stage_id)
    # A callback may already have stopped the stage; do not stop it twice.
    if stage.status in {"PENDING", "RUNNING"}:
        transition(stage, "cancel")
    elif stage.status == "COMPLETED":
        stage.status, stage.finished_at = "STOPPED", datetime.now(UTC)
    if stage.status == "STOPPED" and run.status != "stopped":
        append_run_event(db, run, stage, "stage.status_changed", {"status": "STOPPED"})
        await sync_run_status(db, run, stage=stage)
    # The cancel can make the engine fail the stage, and the Platform then schedules a rerun
    # before this point. Stop wins: the waiting rerun is stopped too. Flush first: the query
    # below reloads the rows it returns and would undo the stop of a stage that was PENDING.
    await db.flush()
    waiting = await db.scalars(
        select(StageRun)
        .where(StageRun.research_run_id == run_id, StageRun.status == "PENDING")
        .with_for_update()
        .execution_options(populate_existing=True)
    )
    for row in [row for row in waiting if _waits_for_heal(row)]:
        transition(row, "cancel")
        append_run_event(db, run, row, "stage.status_changed", {"status": "STOPPED"})
        await sync_run_status(db, run, stage=row)
    decision = StageDecision(
        stage_run_id=stage_id,
        action="stop",
        actor=actor,
        decided_by_user_id=user_id,
        reason=reason,
        payload=({"decided_by": decided_by} if decided_by else {})
        | _consultation_payload(consultation_id),
    )
    db.add(decision)
    _decision_event(db, run, stage, decision, actor=actor)
    await db.flush()
    return decision


async def current_stage(db, run):
    return await db.scalar(
        select(StageRun)
        .where(StageRun.research_run_id == run.id)
        .order_by(StageRun.iteration.desc(), StageRun.created_at.desc())
        .limit(1)
    )


async def raise_run_budget(db, app_state, run, token_budget) -> None:
    """Raise the run's token budget to `token_budget` in total. A run stopped on budget goes
    on where it waits; its stage gets the tokens the run has left now."""
    if run.pipeline_key is None or not run_active(run):
        raise APIError(409, "RUN_FINISHED", "This run has already finished")
    max_budget = (await run_settings(db, run.id, run.project_id))[0].run_max_token_budget
    await ensure_token_limits(db, run.created_by_user_id)
    floor = max(run.token_budget, run.tokens_used)
    if token_budget <= floor or token_budget > max_budget:
        raise APIError(
            422,
            "BUDGET_OUT_OF_RANGE",
            f"The budget must be above {floor} and at most {max_budget} tokens",
        )
    previous = run.token_budget
    stage = await current_stage(db, run)

    def record():
        append_run_event(
            db,
            run,
            stage,
            "budget.updated",
            {"token_budget": token_budget, "previous_token_budget": previous},
            actor="user",
        )

    if run.status != "budget_exceeded" or stage is None:
        run.token_budget = token_budget
        record()
        return
    if stage.engine_run_id is None:
        # The stage stopped before it reached the engine: start it now.
        run.token_budget, run.status = token_budget, "running"
        record()
        config, _, _ = _pipeline_config(app_state, run, stage.stage_key)
        inputs = Inputs.model_validate(stage.config_snapshot["inputs"])
        await start_stage(db, app_state, run, config, inputs=inputs, pending_row=stage)
        return
    req = await build_resume_request(
        db, app_state, stage, run=run, token_budget=token_budget - run.tokens_used
    )
    run_id, stage_id = run.id, stage.id
    engine_key, engine_run_id = stage.engine_key, stage.engine_run_id
    run.token_budget, run.status = token_budget, "running"
    # The engine calls back while it resumes; commit first so the callback sees the new state.
    await db.commit()
    try:
        await gateway.resume(app_state, engine_key, engine_run_id, req)
    except (EngineUnavailable, EngineRejected) as exc:
        run = await _relock(db, ResearchRun, run_id)
        if isinstance(exc, EngineRejected) and exc.status_code == 404:
            run.token_budget = token_budget
            await mark_engine_run_lost(db, app_state, run_id, stage_id)
            return
        run.token_budget, run.status = previous, "budget_exceeded"
        await db.commit()
        if isinstance(exc, EngineRejected):
            raise APIError(502, "ENGINE_BAD_RESPONSE", "Engine rejected the resume") from None
        raise APIError(503, "ENGINE_UNAVAILABLE", "Engine could not be reached") from None
    run = await _relock(db, ResearchRun, run_id)
    stage = await _relock(db, StageRun, stage_id)
    record()


def _held_back(limit: str) -> APIError:
    if limit == "account_frozen":
        return credits.frozen_error()
    if limit == "project_credits_exhausted":
        return credits.exhausted_error()
    if limit == "project_budget_exceeded":
        return APIError(
            409,
            "PROJECT_BUDGET_EXCEEDED",
            "This project has no model budget left this month for more work. A Project Manager "
            "can raise the limit in Settings → Spending.",
        )
    return APIError(
        409,
        "PLATFORM_TOKEN_LIMIT",
        "The Platform has no model tokens left this month for more work. Try again next month, "
        "or ask an administrator to raise the limit.",
    )


async def sync_stage_with_engine(db, app_state, run, stage) -> bool:
    """Ask the stage's engine about its run. Returns True when the stage was marked lost."""
    if stage.status not in {"PENDING", "RUNNING"} or not stage.engine_run_id:
        return False
    run_id, stage_id = run.id, stage.id
    engine_key, engine_run_id = stage.engine_key, stage.engine_run_id
    await db.commit()
    try:
        await gateway.get_run(app_state, engine_key, engine_run_id)
    except EngineUnavailable:
        raise APIError(503, "ENGINE_UNAVAILABLE", "Engine could not be reached") from None
    except EngineRejected as exc:
        if exc.status_code != 404:
            raise APIError(502, "ENGINE_BAD_RESPONSE", "Engine rejected the request") from None
        await mark_engine_run_lost(db, app_state, run_id, stage_id)
        return True
    except EngineContractMismatch:
        raise APIError(
            409, "ENGINE_CONTRACT_MISMATCH", "Engine contract major version does not match"
        ) from None
    return False


async def engine_pause_resume(
    db,
    app_state,
    run,
    stage,
    action: Literal["pause", "resume"],
    *,
    previous_status: str,
    resume_request: RunResumeRequest | None = None,
) -> bool:
    """A researcher pause or resume reaches the engine of the current stage run.

    The caller has already set the new run status. It commits here, before the engine call, as
    the engine calls back while it pauses or resumes. Returns True when the engine no longer has
    the run (the stage is marked lost). When the engine cannot do it, the run goes back to
    `previous_status` and the caller gets 503 (unreachable) or 502 (refused)."""
    run_id, stage_id = run.id, stage.id
    engine_key, engine_run_id = stage.engine_key, stage.engine_run_id
    last_seq = stage.last_source_seq
    await db.commit()
    error = None
    try:
        if action == "resume":
            await gateway.resume(app_state, engine_key, engine_run_id, resume_request)
        else:
            await gateway.pause(app_state, engine_key, engine_run_id)
    except EngineRejected as exc:
        if exc.status_code == 404:
            await mark_engine_run_lost(db, app_state, run_id, stage_id)
            await db.commit()
            return True
        if exc.code == "RUN_CLOSED":
            # The engine run ended (its last events may still be on their way): settle the stage
            # from the engine's own record instead of putting the run back as it was.
            await db.rollback()
            await _check_stage_on_engine(
                app_state, stage_id, run_id, engine_key, engine_run_id, last_seq
            )
            return False
        if exc.status_code == 409:
            error = APIError(409, exc.code, f"Engine refused to {action}: {exc.detail or exc.code}")
        else:
            error = APIError(502, "ENGINE_BAD_RESPONSE", "Engine rejected the request")
    except EngineUnavailable:
        error = APIError(503, "ENGINE_UNAVAILABLE", "Engine could not be reached")
    except EngineContractMismatch:
        error = APIError(
            409, "ENGINE_CONTRACT_MISMATCH", "Engine contract major version does not match"
        )
    if error is not None:
        run = await _relock(db, ResearchRun, run_id)
        run.status = previous_status
        append_run_event(db, run, None, "run.status", {"status": previous_status}, actor="user")
        await db.commit()
        raise error
    return False


async def _sweep_candidates(app_state):
    """Running stage runs to ask their engine about: every one that is quiet for `STALL_AFTER`,
    and a random sample (`LOST_RUN_CHECKS_PER_SWEEP`) of the others. A stage at a gate is quiet
    because a person has not answered, so it counts among the others: it is asked (an engine that
    lost the run is found) without taking more than its share of the pass."""
    async with app_state.session_factory() as db:
        newest = (
            select(RunEvent.stage_run_id, func.max(RunEvent.created_at).label("at"))
            .group_by(RunEvent.stage_run_id)
            .subquery()
        )
        rows = list(
            await db.execute(
                select(
                    StageRun.id,
                    StageRun.research_run_id,
                    StageRun.engine_key,
                    StageRun.engine_run_id,
                    StageRun.last_source_seq,
                    StageRun.created_at,
                    newest.c.at,
                    StageRun.waiting_input,
                )
                .outerjoin(newest, newest.c.stage_run_id == StageRun.id)
                .where(
                    StageRun.status == "RUNNING",
                    StageRun.engine_run_id.is_not(None),
                )
                .order_by(func.random())  # a pass cut short does not leave the same stages last
            )
        )
    cutoff = datetime.now(UTC) - STALL_AFTER
    quiet = [row[:5] for row in rows if not row[7] and aware(row[6] or row[5]) < cutoff]
    others = [row[:5] for row in rows if row[7] or aware(row[6] or row[5]) >= cutoff]
    return quiet + others[:LOST_RUN_CHECKS_PER_SWEEP]


async def _dataset_runner_online(app_state, run_id) -> bool:
    """True when whoever computes the run's dataset called the Platform recently: its local
    runner, or the cloud worker for a stored file."""
    after = app_state.settings.runner_offline_after_seconds
    async with app_state.session_factory() as db:
        runner = await db.scalar(
            select(Runner)
            .join(DatasetVersion, DatasetVersion.runner_id == Runner.id)
            .join(ResearchRun, ResearchRun.dataset_version_id == DatasetVersion.id)
            .where(ResearchRun.id == run_id)
        )
        if runner is not None:
            return is_online(runner, after)
        stored = await db.scalar(
            select(DatasetVersion.id)
            .join(ResearchRun, ResearchRun.dataset_version_id == DatasetVersion.id)
            .where(ResearchRun.id == run_id, DatasetVersion.runner_id.is_(None))
        )
        return stored is not None and await cloud_worker_online(db, after)


#: Times a cancel the engine never answered is sent; each wait doubles from a minute.
CANCEL_TRIES = 6


async def resend_lost_cancels(app_state) -> None:
    """Send again, with the same command id, each cancel whose answer was lost (the engine was
    down when a run stopped), so the engine ends its copy too. The stop itself never waited."""
    now = datetime.now(UTC)
    async with app_state.session_factory() as db:
        lost = (
            await db.execute(
                select(
                    EngineCommand.engine_key,
                    EngineCommand.engine_run_id,
                    EngineCommand.attempts,
                    EngineCommand.last_sent_at,
                )
                .where(
                    EngineCommand.kind == "cancel",
                    EngineCommand.state == "unknown",
                    EngineCommand.settled_at.is_(None),
                    EngineCommand.attempts < CANCEL_TRIES,
                )
                .order_by(EngineCommand.first_sent_at)
                .limit(100)
            )
        ).all()
    for engine_key, engine_run_id, attempts, last_sent_at in lost:
        if aware(last_sent_at) + timedelta(minutes=2 ** (attempts - 1)) > now:
            continue
        try:
            await gateway.cancel(app_state, engine_key, engine_run_id)
        except (EngineUnavailable, EngineRejected, EngineContractMismatch):
            continue  # recorded on the command: sent again later, or settled as rejected


async def detect_lost_engine_runs(app_state) -> None:
    """Sweep watchdog: ask the engine about each running stage run.

    - The engine has no record of it (404): the stage is marked lost.
    - The engine is ahead of the Platform (events the callbacks never delivered): replay them.
      An engine run that ended without its terminal event fails or completes the stage.
    - An interrupted engine run that the replay shows: resume it.
    - An engine run paused because its local runner is offline: resume it once that runner
      called the Platform again.
    - Nothing new for `STALL_AFTER` while the engine works: record `stage.stalled` once.

    - Worked longer than the project's `stage_limit`: the engine is asked to finish, so the stage
      ends on its best output; one the engine has not ended after the grace fails with
      `STAGE_TIME_LIMIT` and the engine is asked to cancel.

    The engines are asked at the same time, a few stage runs of one engine at once, so a slow
    engine does not hold the others. A pass ends after `sweep_pass_seconds`; the stage runs it did
    not reach are asked on a later pass. Every task opens its own session. An engine that cannot
    be reached is skipped: it is asked again on a later sweep.

    The limit check runs before the engines are asked. It reads the events of each running stage
    once, so it grows with the number of running stages; its engine calls (finish, cancel) go
    through the same bounded asking, so a hung engine does not hold the sweep.
    """
    async with app_state.session_factory() as db:
        platform = await load_platform_settings(db)
    try:
        await enforce_stage_limits(app_state)
    except Exception:  # noqa: BLE001 - the limit check must not stop the lost-run check
        logger.warning("Checking the stage limits failed", exc_info=True)
    await ask_engines(
        await _sweep_candidates(app_state),
        lambda candidate: _check_stage_on_engine(app_state, *candidate),
        per_engine=platform.sweep_engine_concurrency,
        seconds=platform.sweep_pass_seconds,
    )


async def ask_engines(candidates, ask, *, per_engine: int, seconds: float) -> int:
    """Run `ask(candidate)` for every candidate (`candidate[2]` is its engine key), at most
    `per_engine` at a time for one engine, and stop after `seconds`. Returns how many candidates
    were not finished in time."""
    gates: dict[str, asyncio.Semaphore] = {}

    async def one(candidate) -> None:
        async with gates.setdefault(candidate[2], asyncio.Semaphore(per_engine)):
            await ask(candidate)

    tasks = [asyncio.create_task(one(candidate)) for candidate in candidates]
    if not tasks:
        return 0
    _, pending = await asyncio.wait(tasks, timeout=seconds)
    for task in pending:
        task.cancel()
    await asyncio.gather(*pending, return_exceptions=True)
    if pending:
        logger.info("The engine sweep ended its pass with %s stage runs not reached", len(pending))
    return len(pending)


async def _check_stage_on_engine(app_state, stage_id, run_id, engine_key, engine_run_id, last_seq):
    try:
        try:
            state = await gateway.get_run(app_state, engine_key, engine_run_id)
        except EngineRejected as exc:
            if exc.status_code != 404:
                raise
            async with app_state.session_factory() as db:
                app_state.notification_hub.bind(db)
                app_state.run_event_hub.bind(db)
                await mark_engine_run_lost(db, app_state, run_id, stage_id)
                await db.commit()
            return
        resume = False
        if state.phase in TERMINAL_PHASES or state.last_source_seq > last_seq:
            events = await _all_events_after(app_state, engine_key, engine_run_id, last_seq)
            async with app_state.session_factory() as db:
                app_state.notification_hub.bind(db)
                app_state.run_event_hub.bind(db)
                try:
                    resume = await replay_lost_events(
                        db, app_state, run_id, stage_id, events, state.phase
                    )
                except APIError as exc:
                    # Refused now as on its callback, so on every later pass too: fail the stage
                    # with the reason rather than leave it RUNNING with only a log line.
                    await db.rollback()
                    failure = {
                        "code": FAILURE_EVENT_REFUSED,
                        "message": f"The Platform refused an event of the engine ({exc.code}: "
                        f"{exc.message}). Start the stage again with rerun.",
                    }
                    await mark_engine_run_lost(db, app_state, run_id, stage_id, failure=failure)
                    await db.commit()
                    return
                run = await db.get(ResearchRun, run_id)
                if pi_active(app_state, run):  # as the event endpoint does: the PI reviews it
                    await flush_consultations(db, app_state, run_id)
                else:
                    await db.commit()
        if resume and state.phase == Phase.paused and state.pause_reason == PauseReason.interrupted:
            await engine_action_safely(app_state, stage_id, "resume")
        elif (
            state.phase == Phase.paused
            and state.pause_reason == PauseReason.runner_offline
            and await _dataset_runner_online(app_state, run_id)
        ):
            await engine_action_safely(app_state, stage_id, "resume")
        elif state.phase not in TERMINAL_PHASES and state.phase != Phase.paused:
            await _record_stall(app_state, stage_id, state)
    except Exception:  # noqa: BLE001 - one stage must not stop the sweep of the others
        logger.warning("Checking stage run %s on its engine failed", stage_id, exc_info=True)


def _merged_length(spans: list[tuple[datetime, datetime]]) -> timedelta:
    """The total length of the spans, overlaps counted once."""
    total, end = timedelta(0), None
    for begin, finish in sorted(spans):
        if end is None or begin > end:
            total += finish - begin
            end = finish
        elif finish > end:
            total += finish - end
            end = finish
    return total


def time_worked(started: datetime, now: datetime, events) -> timedelta:
    """How long the engine worked on a stage: `started` to `now`, minus the time a researcher gate
    was open and the time the stage was paused. `events` are the stage's run events as
    `(type, phase, payload, created_at)` in order. A gate or a pause that is still on counts to
    `now`. What the Platform did not record (an engine that is down, a provider that is slow) is
    counted as work."""
    spans: list[tuple[datetime, datetime]] = []
    open_gates: set[str] = set()
    gates_since = paused_since = None
    for kind, phase, payload, at in events:
        at = aware(at)
        if kind == "run.gate_opened":
            if not open_gates:
                gates_since = at
            open_gates.add(str((payload or {}).get("gate_id")))
        elif kind == "run.gate_closed" and open_gates:
            open_gates.discard(str((payload or {}).get("gate_id")))
            if not open_gates and gates_since is not None:
                spans.append((gates_since, at))
                gates_since = None
        elif kind == "run.phase_changed":
            if phase == Phase.paused and paused_since is None:
                paused_since = at
            elif phase != Phase.paused and paused_since is not None:
                spans.append((paused_since, at))
                paused_since = None
    spans.extend((since, now) for since in (gates_since, paused_since) if since is not None)
    clipped = [(max(begin, started), min(finish, now)) for begin, finish in spans]
    return (now - started) - _merged_length([(b, f) for b, f in clipped if f > b])


async def _stage_time_worked(db, stage_id, created_at: datetime, now: datetime) -> timedelta:
    rows = list(
        await db.execute(
            select(RunEvent.type, RunEvent.phase, RunEvent.payload, RunEvent.created_at)
            .where(
                RunEvent.stage_run_id == stage_id,
                RunEvent.type.in_(
                    (
                        "stage.status_changed",
                        "run.gate_opened",
                        "run.gate_closed",
                        "run.phase_changed",
                    )
                ),
            )
            .order_by(RunEvent.seq)
        )
    )
    started = next(
        (
            aware(at)
            for kind, _, payload, at in rows
            if kind == "stage.status_changed" and (payload or {}).get("status") == "RUNNING"
        ),
        aware(created_at),
    )
    return time_worked(started, now, rows)


async def enforce_stage_limits(app_state) -> None:
    """End each running stage that worked longer than its project's `stage_limit` (30, 60 or 120
    minutes; `none` never ends one). First the engine is asked to finish: the stage ends on its
    best output with the gap recorded, and the time of the request is stored on the stage run.
    The request is repeated each sweep, because the engine may have been down. A stage the engine
    has not ended `stage_finish_grace_seconds` after the request fails with `STAGE_TIME_LIMIT`
    and the engine is asked to cancel; the Platform does not rerun it by itself. What the stage
    already published stays. Stages at a gate are left alone: they wait for a person, unless they
    were already asked to finish."""
    now = datetime.now(UTC)
    work: list[tuple] = []
    async with app_state.session_factory() as db:
        platform = await load_platform_settings(db)
        rows = list(
            await db.execute(
                select(
                    StageRun.id,
                    StageRun.research_run_id,
                    StageRun.engine_key,
                    StageRun.engine_run_id,
                    StageRun.created_at,
                    StageRun.finish_asked_at,
                    ResearchRun.project_id,
                )
                .join(ResearchRun, ResearchRun.id == StageRun.research_run_id)
                .where(
                    StageRun.status == "RUNNING",
                    StageRun.engine_run_id.is_not(None),
                    or_(
                        StageRun.waiting_input.is_not(True),
                        StageRun.finish_asked_at.is_not(None),
                    ),
                )
            )
        )
        limits: dict = {}
        for stage_id, run_id, engine_key, engine_run_id, created_at, asked_at, project_id in rows:
            # The stage limit the run was admitted with, not the one set since.
            if run_id not in limits:
                limits[run_id] = (await run_settings(db, run_id, project_id))[1]["runs"][
                    "stage_limit"
                ]
            if limits[run_id] == "none":
                continue
            minutes = int(limits[run_id])
            candidate = (stage_id, run_id, engine_key, engine_run_id, minutes)
            if asked_at is not None:
                grace = timedelta(seconds=platform.stage_finish_grace_seconds)
                work.append((*candidate, "ask" if now - aware(asked_at) <= grace else "end"))
            elif await _stage_time_worked(db, stage_id, created_at, now) > timedelta(
                minutes=minutes
            ):
                await db.execute(
                    update(StageRun).where(StageRun.id == stage_id).values(finish_asked_at=now)
                )
                work.append((*candidate, "ask"))
        await db.commit()

    async def act(item) -> None:
        stage_id, run_id, engine_key, engine_run_id, minutes, action = item
        try:
            if action == "ask":
                await _ask_stage_to_finish(app_state, stage_id, engine_key, engine_run_id, minutes)
            else:
                await _end_stage_over_limit(
                    app_state, stage_id, run_id, engine_key, engine_run_id, minutes
                )
        except Exception:  # noqa: BLE001 - one stage must not stop the others
            logger.warning("Ending stage run %s at its time limit failed", stage_id, exc_info=True)

    await ask_engines(
        work,
        act,
        per_engine=platform.sweep_engine_concurrency,
        seconds=platform.sweep_pass_seconds,
    )


async def _ask_stage_to_finish(app_state, stage_id, engine_key, engine_run_id, minutes) -> None:
    gap = (
        f"This stage reached its time limit of {minutes} minutes, so it ended on what it had "
        "finished. The work after that point was not done."
    )
    try:
        await gateway.finish(app_state, engine_key, engine_run_id, gap)
    except EngineUnavailable:
        logger.warning("Engine could not be asked to finish stage run %s; asking again", stage_id)
    except EngineRejected as exc:
        # 404 and 409: the lost-run and replay checks of the sweep settle a run the engine lost
        # or has ended.
        if exc.status_code not in {404, 409}:
            logger.warning("Engine refused to finish stage run %s at its limit: %s", stage_id, exc)


async def _end_stage_over_limit(app_state, stage_id, run_id, engine_key, engine_run_id, minutes):
    failure = {
        "code": FAILURE_STAGE_TIME_LIMIT,
        "message": (
            f"This stage worked for more than {minutes} minutes without finishing, so the "
            "Platform ended it. What it already published is kept. Raise the stage limit in the "
            "project settings, or rerun the stage."
        ),
    }
    async with app_state.session_factory() as db:
        app_state.notification_hub.bind(db)
        app_state.run_event_hub.bind(db)
        await mark_engine_run_lost(db, app_state, run_id, stage_id, failure=failure)
        await db.commit()
        stage = await db.get(StageRun, stage_id)
        ended = stage is not None and (stage.failure or {}).get("code") == FAILURE_STAGE_TIME_LIMIT
    if not ended:
        return  # the stage ended some other way while the limit was checked
    try:
        # The stage is closed first: the callbacks the engine sends while it cancels are refused.
        await gateway.cancel(app_state, engine_key, engine_run_id)
    except EngineUnavailable:
        logger.warning("Engine could not be told to cancel stage run %s at its limit", stage_id)
    except EngineRejected as exc:
        if exc.status_code not in {404, 409}:
            logger.warning("Engine refused to cancel stage run %s at its limit: %s", stage_id, exc)


async def _all_events_after(app_state, engine_key, engine_run_id, after: int) -> list:
    """Every engine event after `after`, page by page: a stage is only called lost once the
    last page has been replayed."""
    events: list = []
    while True:
        found = await gateway.events(
            app_state, engine_key, engine_run_id, after=after, limit=EVENT_PAGE
        )
        page = found.events
        events.extend(page)
        if len(page) < EVENT_PAGE:
            return events
        after = page[-1].source_seq


async def _record_stall(app_state, stage_id, state) -> None:
    """The engine run is active but the stage has shown nothing for `STALL_AFTER`: say so, once.
    A long model call is normal, so nothing else is done."""
    if state.waiting_input:
        return  # it waits for a person, not for the engine
    async with app_state.session_factory() as db:
        app_state.notification_hub.bind(db)
        app_state.run_event_hub.bind(db)
        stage = await db.get(StageRun, stage_id)
        if stage is None or stage.status != "RUNNING" or stage.waiting_input:
            return
        events = await db.execute(
            select(RunEvent.type, RunEvent.created_at).where(RunEvent.stage_run_id == stage_id)
        )
        times = [(kind, aware(at)) for kind, at in events]
        if any(kind == "stage.stalled" for kind, _ in times):
            return
        newest = max((at for _, at in times), default=aware(stage.created_at))
        quiet = datetime.now(UTC) - newest
        if quiet < STALL_AFTER:
            return
        run = await db.get(ResearchRun, stage.research_run_id)
        append_run_event(
            db,
            run,
            stage,
            "stage.stalled",
            {
                "minutes_since_last_event": int(quiet.total_seconds() // 60),
                "step_key": state.step_key,
            },
            actor="system",
        )
        app_state.alert_webhook.send_after_commit(
            db,
            "stage.stalled",
            f"A stage has shown nothing for {int(quiet.total_seconds() // 60)} minutes "
            "while its engine is still working.",
            project_id=run.project_id,
            stage_id=stage.id,
        )
        await db.commit()


async def replay_lost_events(db, app_state, run_id, stage_id, events, engine_phase) -> bool:
    """The Platform missed engine events (the callbacks never delivered them): apply them as the
    internal events endpoint does. A stage still RUNNING after that, with the engine run ended,
    is failed. Returns True when an event asked to resume an interrupted engine run."""
    run = await _relock(db, ResearchRun, run_id)
    stage = await _relock(db, StageRun, stage_id)
    if stage.status != "RUNNING":
        return False
    resume = False
    for event in events:
        if event.source_seq != stage.last_source_seq + 1:
            break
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
        action = await apply_engine_event(db, stage, event, app_state)
        resume |= action == "resume"
        if action == "auto_answer":
            await _attention(db, run, stage)  # a replayed gate may be stale: ask, do not answer
        stage.last_source_seq = event.source_seq
    await db.flush()
    if stage.status == "RUNNING" and engine_phase in TERMINAL_PHASES:
        failure = {
            "code": FAILURE_ENGINE_EVENTS_LOST,
            "message": f"The engine run is {engine_phase}, but the Platform never received "
            "its final events. Start the stage again with rerun.",
        }
        await mark_engine_run_lost(db, app_state, run_id, stage_id, failure=failure)
    return resume


def _waits_for_start(config_snapshot) -> bool:
    """A scheduled rerun whose time has not come (`start_after`, see `start_stage`)."""
    raw = (config_snapshot or {}).get("start_after")
    return bool(raw) and aware(datetime.fromisoformat(raw)) > datetime.now(UTC)


async def _slots_taken(db, engine_key: str, row=None) -> int:
    """Stages that hold a slot of the engine: started, or with a create sent and not yet
    confirmed (`row` itself left out). A stage at a researcher gate holds none."""
    query = (
        select(func.count())
        .select_from(StageRun)
        .where(
            StageRun.engine_key == engine_key,
            or_(
                StageRun.engine_run_id.is_not(None), StageRun.create_unconfirmed_since.is_not(None)
            ),
            StageRun.status.in_(("PENDING", "RUNNING")),
            StageRun.waiting_input.is_(False),
        )
    )
    if row is not None:
        query = query.where(StageRun.id != row.id)
    return int(await db.scalar(query) or 0)


async def _engine_is_full(db, engine_key: str, row) -> bool:
    """True when ``engine_key`` already runs `max_active_runs_per_engine` stages, or older queued
    stages will take the free slots first. A stage at a researcher gate holds no slot. ``row``
    is the stage that asks (None: a new one, behind every queued stage)."""
    limit = (await load_platform_settings(db)).max_active_runs_per_engine
    if db.bind.dialect.name == "postgresql":
        # Two starts on one engine count in turn: the lock lasts until the start commits its
        # create, which then counts as a slot taken.
        await db.execute(
            text("SELECT pg_advisory_xact_lock(1809, hashtext(:key))"), {"key": engine_key}
        )
    active = await _slots_taken(db, engine_key, row)
    if active >= limit:
        return True
    # only a stage the sweep can start is ahead: one of a run that is not running takes no slot
    waiting = await db.execute(
        select(StageRun.id, StageRun.created_at, StageRun.config_snapshot)
        .join(ResearchRun, ResearchRun.id == StageRun.research_run_id)
        .where(
            StageRun.engine_key == engine_key,
            StageRun.status == "PENDING",
            StageRun.engine_run_id.is_(None),
            ResearchRun.status == "running",
        )
    )
    ahead = sum(
        1
        for stage_id, created_at, snapshot in waiting
        if (snapshot or {}).get(QUEUED)
        and (row is None or (created_at, stage_id) < (row.created_at, row.id))
    )
    return active + ahead >= limit


async def _start_pending_stages(app_state, ids: list, *, scheduled: bool) -> None:
    """Start each PENDING stage row in ``ids``, one commit per stage.

    A ``scheduled`` start (a rerun that waited for ``start_after``) settles a refusal of the
    engine at once. A restart of a row the engine could not be reached for first checks that the
    row is not waiting again and has not been unreachable for too long. Either way, a stage that
    raises is logged and tried again on the next sweep.
    """
    for stage_id in ids:
        try:
            async with app_state.session_factory() as db:
                app_state.notification_hub.bind(db)
                app_state.run_event_hub.bind(db)
                stage = await db.get(StageRun, stage_id)
                run = await _relock(db, ResearchRun, stage.research_run_id)
                stage = await _relock(db, StageRun, stage_id)
                if (
                    stage.status not in ({"PENDING"} if scheduled else {"PENDING", "RUNNING"})
                    or stage.engine_run_id is not None
                    or run.status != "running"
                ):
                    continue
                if not scheduled:
                    if _waits_for_start(stage.config_snapshot):
                        continue
                    waited = datetime.now(UTC) - aware(stage.create_unconfirmed_since)
                    attempts = await gateway.command_attempts(db, str(stage.id))
                    if waited <= ENGINE_UNREACHABLE_LIMIT and (
                        attempts >= len(DISPATCH_RETRY_AFTER)
                        or waited < DISPATCH_RETRY_AFTER[attempts]
                    ):
                        continue  # not time for the next try yet
                    if waited > ENGINE_UNREACHABLE_LIMIT:
                        # No new command id and no guess: a person decides, the hold stays.
                        stage.intervention_since = datetime.now(UTC)
                        append_run_event(
                            db,
                            run,
                            stage,
                            "attention.required",
                            {"kind": "needs_intervention", "reason": FAILURE_ENGINE_UNREACHABLE},
                        )
                        await db.commit()
                        continue
                config, _, _ = _pipeline_config(app_state, run, stage.stage_key)
                inputs = Inputs.model_validate(stage.config_snapshot["inputs"])
                run_id = run.id  # read now: a rollback expires `run`
                try:
                    await start_stage(db, app_state, run, config, inputs=inputs, pending_row=stage)
                except (APIError, EngineError) as exc:
                    # A refusal is evidence: the stage fails with the engine's reason. An engine
                    # that cannot be reached is tried again on the schedule above.
                    await db.rollback()
                    await _scheduled_start_failed(db, app_state, run_id, stage_id, exc)
                await db.commit()
        except Exception:  # noqa: BLE001 - one stage must not stop the sweep of the others
            logger.exception("Starting stage run %s failed", stage_id)


async def start_scheduled_stages(app_state) -> None:
    """Sweep: start a PENDING stage row that waited for its `start_after` (an automatic rerun).

    Each stage commits on its own. One that fails is logged and tried again on the next sweep;
    one the engine cannot be reached for is left to `restart_unreached_stages`.
    """
    async with app_state.session_factory() as db:
        rows = await db.execute(
            select(StageRun.id, StageRun.engine_key, StageRun.config_snapshot)
            .join(ResearchRun, ResearchRun.id == StageRun.research_run_id)
            .where(
                StageRun.status == "PENDING",
                StageRun.engine_run_id.is_(None),
                StageRun.create_unconfirmed_since.is_(None),
                ResearchRun.status == "running",
            )
            .order_by(StageRun.created_at, StageRun.id)
        )
        limit = (await load_platform_settings(db)).max_active_runs_per_engine
        free: dict[str, int] = {}
        ids = []
        for stage_id, engine_key, snapshot in rows:
            if not (snapshot or {}).get("start_after") or _waits_for_start(snapshot):
                continue
            if (snapshot or {}).get(QUEUED):
                # Only as many queued stages as the engine has free slots are tried, oldest
                # first; the rest would only be queued again.
                if engine_key not in free:
                    free[engine_key] = limit - await _slots_taken(db, engine_key)
                if free[engine_key] <= 0:
                    continue
                free[engine_key] -= 1
            ids.append(stage_id)
    await _start_pending_stages(app_state, ids, scheduled=True)


#: Runs whose brief could not be read; not tried again until the Platform restarts.
_UNSETTLED: set = set()


async def settle_migrated_cases(app_state) -> None:
    """Sweep: settle the case of a run that accepted its dataset stage before research cases
    existed (migration 20261022_0048 left it a draft because it could not read the brief).
    New runs never match: accepting the dataset stage settles them, or the charter does. So once
    a pass finds none left, this process stops looking."""
    if getattr(app_state, "migrated_cases_settled", False):
        return
    async with app_state.session_factory() as db:
        ids = await db.scalars(
            select(ResearchRun.id)
            .join(StageRun, StageRun.research_run_id == ResearchRun.id)
            .where(
                ResearchRun.dataset_version_id.is_not(None),
                ResearchRun.charter_status != "pending",
                ResearchRun.research_case["status"].as_string() == "draft",
                StageRun.status == "ACCEPTED",
            )
            .distinct()
        )
        ids = [run_id for run_id in ids if run_id not in _UNSETTLED]
    if not ids:
        app_state.migrated_cases_settled = True
        return
    for run_id in ids:
        async with app_state.session_factory() as db:
            run = await _relock(db, ResearchRun, run_id)
            if run.research_case["status"] != "draft":
                continue
            first_key = app_state.settings.pipelines[run.pipeline_key][0].stage_key
            try:
                await _settle_from_accepted_dataset(db, app_state, run, first_key)
            except APIError as exc:
                _UNSETTLED.add(run_id)
                logger.warning("The case of run %s stays a draft: %s", run_id, exc.message)
                continue
            if run.research_case["status"] == "draft":  # its first stage was never accepted
                _UNSETTLED.add(run_id)
                continue
            await db.commit()


async def _scheduled_start_failed(db, app_state, run_id, stage_id, exc) -> None:
    """A scheduled start could not reach the engine. An engine that is down is waited out by
    `restart_unreached_stages`; any other refusal will not pass by itself, so the stage fails and
    the researcher is told."""
    stage = await _relock(db, StageRun, stage_id)
    if isinstance(exc, EngineUnavailable) or getattr(exc, "code", None) == "ENGINE_UNAVAILABLE":
        stage.create_unconfirmed_since = stage.create_unconfirmed_since or datetime.now(UTC)
        return
    logger.warning("The engine refused to start stage run %s: %s", stage_id, exc)
    code = getattr(exc, "code", None) or "ENGINE_START_REJECTED"
    message = (
        exc.message
        if isinstance(exc, APIError)
        else "The engine refused to start this stage. Fix the cause, then rerun it."
    )
    await mark_engine_run_lost(
        db, app_state, run_id, stage_id, failure={"code": code, "message": message}
    )


async def restart_unreached_stages(app_state) -> None:
    """Sweep: start again a stage the engine could not be reached for. Both modes.

    Each stage commits on its own. One that fails is logged and tried again on the next sweep.
    """
    async with app_state.session_factory() as db:
        ids = list(
            await db.scalars(
                select(StageRun.id)
                .join(ResearchRun, ResearchRun.id == StageRun.research_run_id)
                .where(
                    # RUNNING: the engine called back, but the reply to the create was lost.
                    StageRun.status.in_(("PENDING", "RUNNING")),
                    StageRun.engine_run_id.is_(None),
                    StageRun.create_unconfirmed_since.is_not(None),
                    StageRun.intervention_since.is_(None),
                    ResearchRun.status == "running",
                )
            )
        )
    await _start_pending_stages(app_state, ids, scheduled=False)


async def conclude_unconfirmed_create(db, app_state, stage_id, *, evidence: str, reason: str):
    """An operator's conclusion that the engine never received a create: the stage fails with
    the evidence named, so its hold ends and a rerun can start it again."""
    stage = await db.get(StageRun, stage_id)
    failure = {
        "code": FAILURE_ENGINE_UNREACHABLE,
        "message": "An operator concluded that the engine never received this stage. "
        "Start it again with rerun.",
        "evidence": evidence,
        "reason": reason,
    }
    await mark_engine_run_lost(db, app_state, stage.research_run_id, stage_id, failure=failure)
    stage.intervention_since = None


async def resume_interrupted_runs(app_state) -> None:
    """Sweep: resume an engine run that an engine restart left paused (reason `interrupted`) when
    the resume at that moment did not reach it. A pause the researcher asked for is left alone:
    the run was already paused (by a `run.status` event) when the engine reported the restart."""
    async with app_state.session_factory() as db:
        candidates = list(
            await db.execute(
                select(StageRun.id, StageRun.research_run_id)
                .join(ResearchRun, ResearchRun.id == StageRun.research_run_id)
                .where(
                    StageRun.status == "RUNNING",
                    StageRun.phase == "paused",
                    StageRun.engine_run_id.is_not(None),
                    ResearchRun.status == "paused",
                )
            )
        )
        interrupted = []
        for stage_id, run_id in candidates:
            last = await db.scalar(
                select(RunEvent)
                .where(
                    RunEvent.run_id == run_id,
                    RunEvent.type.in_(("run.phase_changed", "run.status")),
                )
                .order_by(RunEvent.seq.desc())
                .limit(1)
            )
            if (
                last is None
                or last.type != "run.phase_changed"
                or (last.payload or {}).get("reason") != PauseReason.interrupted
            ):
                continue
            before = await db.scalar(
                select(RunEvent)
                .where(
                    RunEvent.run_id == run_id,
                    RunEvent.type == "run.status",
                    RunEvent.seq < last.seq,
                )
                .order_by(RunEvent.seq.desc())
                .limit(1)
            )
            if before is None or (before.payload or {}).get("status") != "paused":
                interrupted.append(stage_id)
    for stage_id in interrupted:
        await engine_action_safely(app_state, stage_id, "resume")
