"""Build the ConsultationRequest: a situation summary and a catalogue of artifacts, not content."""

from logos_contract import (
    CONTRACT_VERSION,
    EVIDENCE_RECORDS,
    EXPLORATION_DIGEST_ROWS,
    HANDOFF_SCHEMAS,
    REVIEW_FINDINGS,
    AllowedAction,
    BudgetView,
    Charter,
    ConsultArtifact,
    ConsultationRequest,
    ExplorationDigest,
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
from sqlalchemy import func, select

from management.research import explorations
from management.research.admission import loops_exhausted, run_settings
from management.research.case import load as load_case
from management.research.case import profile_domain
from management.research.explorations import DATASET_ENGINE_KEY
from management.research.jobs.envelope_models import EnvelopeUnseal
from management.research.models import (
    ExplorationNote,
    PiNote,
    RunArtifact,
    RunEvent,
    StageRun,
)
from management.research.next_research import to_wire
from management.research.pi.authority import run_mode
from management.research.pi.findings import ReviewUnreadable, latest_review
from management.research.pi.obligations import load
from management.research.platform_settings import load_platform_settings
from management.research.project_record import run_proposals
from management.research.service import case_version_of
from management.research.stage_runs import has_evidence_records

NOTEBOOK_LIMIT = 40
#: The run event that counts the PI's questions to the explorer at a stage.
EXPLORED_EVENT = "pi.explored"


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


async def _rerun_would_only_lose(db, app_state, stage_run) -> bool:
    """The stage opened the confirmation results and its review blocks nothing: running it again
    reads rows already seen, so its claims could no longer be confirmed."""
    opened = await db.scalar(
        select(EnvelopeUnseal.id)
        .where(
            EnvelopeUnseal.research_run_id == stage_run.research_run_id,
            EnvelopeUnseal.unsealed_at >= stage_run.created_at,
        )
        .limit(1)
    )
    if opened is None:
        return False
    try:
        review = await latest_review(db, app_state, stage_run)
    except ReviewUnreadable:
        return False
    return not any(f.severity == "blocking" for f in review.findings) if review else True


async def outcome_options(db, app_state, run, stage_run) -> tuple[list[str], bool]:
    """What a stage outcome offers besides accept: the declared stages the stage may be sent
    back to, and whether the PI may still ask the explorer. The stage itself is a target: a defect
    of its own work is repaired there. Targets follow the rules of `orchestrator.send_back`: the
    iteration and evidence round limits; a send-back to the stage itself starts no round."""
    stages = app_state.settings.pipelines[run.pipeline_key]
    config = next(c for c in stages if c.stage_key == stage_run.stage_key)
    admitted, _ = await run_settings(db, run.id, run.project_id)
    earlier = [key for key in config.loop_back_to if key != stage_run.stage_key]
    if await has_evidence_records(db, stage_run):
        # A send-back out of a stage with evidence records starts a round: only max_rounds holds it.
        if run.round >= admitted.max_rounds:
            earlier = []
    elif loops_exhausted(run, admitted):
        earlier = []
    # The dataset is the researcher's own start: no path leads back to it.
    own = [] if config.engine == DATASET_ENGINE_KEY else [stage_run.stage_key]
    if loops_exhausted(run, admitted) or await _rerun_would_only_lose(db, app_state, stage_run):
        own = []
    targets = [*earlier, *own]
    settings = app_state.settings
    asked = await db.scalar(
        select(func.count())
        .select_from(RunEvent)
        .where(
            RunEvent.run_id == run.id,
            RunEvent.stage_run_id == stage_run.id,
            RunEvent.type == EXPLORED_EVENT,
        )
    )
    can_explore = (
        bool(settings.explorer_url)
        and settings.model_gateway_enabled
        and run.dataset_version_id is not None
        and (asked or 0) < settings.pi_explore_per_stage
        and await explorations.explorable(db, app_state, run)
    )
    return targets, can_explore


def allowed_actions(
    run, kind, stage_run, *, send_back_to=(), can_explore=False
) -> list[AllowedAction]:
    """What the PI may decide. At a stage outcome it accepts, sends the stage back to a declared
    earlier stage, or asks the explorer a question first. In light mode this is a proposal the
    researcher endorses; in auto the PI decides. Locking the plan stays the researcher's."""
    if kind == "charter":
        return [AllowedAction(action="charter")]
    if kind == "failure":
        # In auto the PI never stops a run: a failure is rerun, or the run ends with its failure.
        if run_mode(run) == "auto":
            return [AllowedAction(action="rerun")]
        return [AllowedAction(action="rerun"), AllowedAction(action="stop")]
    if kind == "close":
        return [AllowedAction(action="report")]
    offered = stage_run.config_snapshot.get("selection")
    actions = [AllowedAction(action="accept", selection_key=offered["key"] if offered else None)]
    if send_back_to:
        actions.append(AllowedAction(action="send_back", targets=list(send_back_to)))
    if can_explore:
        actions.append(AllowedAction(action="explore"))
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
        return "review" if artifact.schema_id == REVIEW_FINDINGS else "other"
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


async def exploration_digests(db, run) -> list[ExplorationDigest]:
    """The run's exploration notes, oldest first, with the first rows of each answer."""
    notes = await db.scalars(
        select(ExplorationNote)
        .where(ExplorationNote.research_run_id == run.id)
        .order_by(ExplorationNote.created_at)
    )
    return [
        ExplorationDigest(
            question=note.question,
            status=note.status,
            columns=list(note.columns or []),
            row_count=note.row_count,
            rows=list(note.rows or [])[:EXPLORATION_DIGEST_ROWS],
            message=note.message,
        )
        for note in notes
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
        else "No charter was written for this run. Only the case is known."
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
    targets, can_explore = (
        await outcome_options(db, app_state, run, stage_run)
        if kind == "stage_outcome" and stage_run is not None
        else ([], False)
    )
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
            run, kind, stage_run, send_back_to=targets, can_explore=can_explore
        ),
        artifacts=await artifact_catalogue(db, app_state, run, stage_run, kind),
        notebook=await notebook_entries(db, run),
        explorations=await exploration_digests(db, run),
        obligations=run_obligations(run, kind, stage_run),
        next_research=to_wire(await run_proposals(db, app_state, run)) if kind == "close" else [],
        models=models,
        # A consultation draws on the run's tokens like a stage; one token keeps the request valid
        # when the run has none left, and the PI then stops at once.
        token_budget=max(1, run.token_budget - run.tokens_used),
        settings=OversightSettings(
            llm_timeout_seconds=platform.oversight_llm_timeout_seconds,
            contact_email=platform.oversight_contact_email,
            evalue_alpha=platform.oversight_evalue_alpha,
            pi_steps_by_kind=platform.oversight_pi_steps_by_kind,
            pi_proposal_steps=platform.oversight_pi_proposal_steps,
        ),
        callback_url=result_url(app_state, consultation_id),
    )
