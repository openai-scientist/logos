"""Build the ConsultationRequest: a situation summary and a catalogue of artifacts, not content."""

from logos_contract import (
    CONTRACT_VERSION,
    EVIDENCE_RECORDS,
    HANDOFF_SCHEMAS,
    PIPELINE_RECOMMENDATION,
    REVIEW_FINDINGS,
    AllowedAction,
    BudgetView,
    Charter,
    ConsultArtifact,
    ConsultationRequest,
    FailureInfo,
    NotebookEntry,
    Obligation,
    OversightSettings,
    PipelineStageView,
    ResearchProfile,
    Situation,
    paths,
)
from logos_contract.artifacts import PROJECT_VIEWS
from sqlalchemy import select

from management.research.case import load as load_case
from management.research.case import profile_domain
from management.research.models import PiConsultation, PiNote, RunArtifact, StageRun
from management.research.pi.authority import run_mode
from management.research.pi.obligations import load
from management.research.platform_settings import load_platform_settings
from management.research.service import case_version_of
from management.research.stage_runs import has_evidence_records

NOTEBOOK_LIMIT = 40
#: The PI may send a stage back to itself this many times per run; more is not offered.
MAX_PI_SAME_STAGE_SEND_BACKS = 1


def callback_base(app_state) -> str:
    settings = app_state.settings
    return (settings.engine_callback_base_url or settings.public_base_url).rstrip("/")


def result_url(app_state, consultation_id) -> str:
    return (
        callback_base(app_state)
        + app_state.settings.api_prefix
        + paths.PLATFORM_PI_RESULT.format(consultation_id=consultation_id)
    )


def artifact_url(app_state, artifact_id) -> str:
    return (
        callback_base(app_state)
        + app_state.settings.api_prefix
        + paths.PLATFORM_PI_ARTIFACT.format(artifact_id=artifact_id)
    )


def allowed_actions(
    app_state,
    run,
    kind,
    stage_run,
    *,
    max_iterations,
    same_stage_send_backs=0,
    max_rounds=None,
    has_records=False,
) -> list[AllowedAction]:
    if kind == "charter":
        return [AllowedAction(action="charter")]
    if kind == "failure":
        # In auto the PI never stops a run: a failure is rerun, or the run ends with its failure.
        if run_mode(run) == "auto":
            return [AllowedAction(action="rerun")]
        return [AllowedAction(action="rerun"), AllowedAction(action="stop")]
    if kind == "close":
        return [AllowedAction(action="report")]
    config = next(
        c
        for c in app_state.settings.pipelines[run.pipeline_key]
        if c.stage_key == stage_run.stage_key
    )
    offered = stage_run.config_snapshot.get("selection")
    actions = [AllowedAction(action="accept", selection_key=offered["key"] if offered else None)]
    if run.iteration < max_iterations:
        # A stage with evidence records, at the last round, offers no loop-back to another stage.
        out_of_rounds = has_records and max_rounds is not None and run.round >= max_rounds
        targets = [] if out_of_rounds else list(config.loop_back_to)
        if same_stage_send_backs < MAX_PI_SAME_STAGE_SEND_BACKS:
            targets.append(stage_run.stage_key)
        if targets:
            actions.append(AllowedAction(action="send_back", targets=targets))
    return actions


async def pipeline_view(db, app_state, run) -> list[PipelineStageView]:
    rows = await db.scalars(
        select(StageRun)
        .where(StageRun.research_run_id == run.id, StageRun.iteration == run.iteration)
        .order_by(StageRun.created_at)
    )
    latest = {row.stage_key: row for row in rows}
    return [
        PipelineStageView(
            stage_key=config.stage_key,
            engine=config.engine,
            status=row.status if (row := latest.get(config.stage_key)) else None,
            case_version=case_version_of(row) if row else None,
            loop_back_to=config.loop_back_to,
        )
        for config in app_state.settings.pipelines[run.pipeline_key]
    ]


def _role(artifact, stage, current_id) -> str:
    if stage.id == current_id:
        if artifact.is_primary:
            return "primary"
        return {REVIEW_FINDINGS: "review", PIPELINE_RECOMMENDATION: "recommendation"}.get(
            artifact.schema_id, "other"
        )
    if stage.status == "SUPERSEDED":
        return "history"
    if artifact.schema_id == REVIEW_FINDINGS:
        return "review"
    return "input" if stage.status == "ACCEPTED" else "other"


#: The computed facts a proposal is checked against are read from these, whichever stage made them.
_FOR_THE_FACTS = {*HANDOFF_SCHEMAS.values(), PROJECT_VIEWS}


async def artifact_catalogue(db, app_state, run, stage_run, kind=None) -> list[ConsultArtifact]:
    """Every artifact the PI may need. The PI reads what it chooses. The close sees all."""
    current_id = stage_run.id if stage_run else None
    rows = await db.execute(
        select(RunArtifact, StageRun)
        .join(StageRun, StageRun.id == RunArtifact.stage_run_id)
        .where(RunArtifact.run_id == run.id)
        .order_by(StageRun.created_at, RunArtifact.created_at)
    )
    catalogue = []
    for artifact, stage in rows:
        if artifact.schema_id is None:
            continue  # a file the Platform rendered for people (the report's Markdown)
        if (
            kind != "close"
            and stage.id != current_id
            and not (
                artifact.is_primary
                or artifact.schema_id == REVIEW_FINDINGS
                or artifact.schema_id == EVIDENCE_RECORDS
                or artifact.schema_id in _FOR_THE_FACTS
            )
        ):
            continue
        catalogue.append(
            ConsultArtifact(
                artifact_id=str(artifact.id),
                schema=artifact.schema_id,
                version=artifact.version,
                sha256=artifact.sha256,
                download_url=artifact_url(app_state, artifact.id),
                primary=artifact.is_primary,
                role=_role(artifact, stage, current_id),
                stage_key=stage.stage_key,
                stage_run_id=str(stage.id),
                size_bytes=artifact.size_bytes,
            )
        )
    return catalogue


async def same_stage_send_backs(db, run, stage_run) -> int:
    """Times the PI already sent this stage back to itself in this run."""
    results = await db.scalars(
        select(PiConsultation.result)
        .join(StageRun, StageRun.id == PiConsultation.stage_run_id)
        .where(
            PiConsultation.research_run_id == run.id,
            PiConsultation.kind == "stage_outcome",
            PiConsultation.status.in_(("applied", "endorsed")),
            PiConsultation.result.is_not(None),
            StageRun.stage_key == stage_run.stage_key,
        )
    )
    return sum(
        1
        for r in results
        if (d := r.get("decision") or {}).get("action") == "send_back"
        and d.get("target_stage_key") == stage_run.stage_key
    )


async def notebook_entries(db, run) -> list[NotebookEntry]:
    recent = await db.scalars(
        select(PiNote)
        .where(PiNote.research_run_id == run.id)
        .order_by(PiNote.created_at.desc())
        .limit(NOTEBOOK_LIMIT)
    )
    notes = {note.id: note for note in recent}
    # A user directive is never dropped, however old.
    directives = await db.scalars(
        select(PiNote).where(
            PiNote.research_run_id == run.id, PiNote.kind == "directive", PiNote.actor == "user"
        )
    )
    notes.update({note.id: note for note in directives})
    return [
        NotebookEntry(
            kind=note.kind,
            text=note.text,
            actor=note.actor,
            stage_key=note.stage_key,
            at=note.created_at,
            entry_id=str(note.id),
        )
        for note in sorted(notes.values(), key=lambda note: note.created_at)
    ]


def run_obligations(run, kind, stage_run) -> list[Obligation]:
    """The outcome and the close see all obligations."""
    return load(run) if kind in {"stage_outcome", "close"} else []


def charter_for(run) -> Charter | None:
    """The charter the PI sees. A skipped or not yet written charter becomes a stand-in built from
    the case: the contract requires a charter on every kind except `charter`. It is not stored on
    the run."""
    case = load_case(run)
    if case.charter:
        return case.charter
    if run.charter_status not in ("skipped", "pending"):
        return None
    # Pending: an explore_dataset run reads its first stage before the chosen question exists.
    why = (
        "No charter exists yet: the PI writes it once the dataset stage has chosen the question."
        if run.charter_status == "pending"
        else "No charter exists: the PI could not write one. Only the case is known."
    )
    return Charter(
        objectives=[case.problem.text if case.problem else case.intent.text],
        success_criteria=["The stage results answer the problem and no review point is serious"],
        assumptions=[why],
    )


async def build_request(
    db, app_state, run, kind, *, consultation_id, authority, models, stage_run=None
) -> ConsultationRequest:
    """`models` is the `PIModels` pair for this kind."""
    platform = await load_platform_settings(db)
    max_iterations = platform.max_iterations
    failure = None
    if kind == "failure" and stage_run is not None:
        info = stage_run.failure or {}
        failure = FailureInfo(
            code=str(info.get("code") or "unknown"), message=str(info.get("message") or "")
        )
    situation = Situation(
        stage_key=stage_run.stage_key if stage_run else None,
        stage_run_id=str(stage_run.id) if stage_run else None,
        iteration=stage_run.iteration if stage_run else run.iteration,
        max_iterations=max_iterations,
        pipeline=await pipeline_view(db, app_state, run),
        budget=BudgetView(limit_tokens=run.token_budget, spent_tokens=run.tokens_used),
        failure=failure,
    )
    case = load_case(run)
    if kind != "charter":
        case = case.model_copy(update={"charter": charter_for(run)})
    return ConsultationRequest(
        contract_version=CONTRACT_VERSION,
        consultation_id=str(consultation_id),
        platform_run_id=str(run.id),
        kind=kind,
        interaction_mode=run.interaction_mode or "light",
        authority="decide" if authority == "pi" else "advise",
        case=case,
        profile=ResearchProfile(domain=profile_domain(case)),
        situation=situation,
        allowed=allowed_actions(
            app_state,
            run,
            kind,
            stage_run,
            max_iterations=max_iterations,
            same_stage_send_backs=await same_stage_send_backs(db, run, stage_run)
            if kind == "stage_outcome" and stage_run
            else 0,
            max_rounds=platform.max_rounds,
            has_records=await has_evidence_records(db, stage_run) if stage_run else False,
        ),
        artifacts=await artifact_catalogue(db, app_state, run, stage_run, kind),
        notebook=await notebook_entries(db, run),
        obligations=run_obligations(run, kind, stage_run),
        models=models,
        # A consultation draws on the run's tokens like a stage; one token keeps the request valid
        # when the run has none left, and the PI then stops at once.
        token_budget=max(1, run.token_budget - run.tokens_used),
        settings=OversightSettings(
            llm_timeout_seconds=platform.oversight_llm_timeout_seconds,
            contact_email=platform.oversight_contact_email,
            evalue_alpha=platform.oversight_evalue_alpha,
        ),
        callback_url=result_url(app_state, consultation_id),
    )
