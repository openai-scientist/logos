"""Consultations: ask the PI, send the question after commit, record who overrode it."""

import asyncio
import logging
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from logos_contract import ConsultationRequest, PIModels
from pydantic import ValidationError
from sqlalchemy import func, or_, select

from management.core.errors import APIError
from management.core.roles import ProjectRole
from management.notifications.service import notify_project_members
from management.research.cost_ledger import Part
from management.research.model_gateway import lease_pi_models
from management.research.model_profiles import load_models
from management.research.models import (
    ACTIVE_RUN_STATUSES,
    PI_OPEN_STATUSES,
    ModelProfile,
    PiConsultation,
    PiNote,
    ResearchRun,
    StageRun,
)
from management.research.pi import context
from management.research.pi.authority import authority_for, run_mode
from management.research.pi.client import PIError, PIUnavailable
from management.research.purges import prune_spent_rows, purge_pending, queue_retention_purges
from management.research.service import ADVICE_KEY
from management.research.stage_runs import append_run_event

logger = logging.getLogger(__name__)

#: In auto mode a consultation that has not answered after this long counts as failed.
PI_ANSWER_TIMEOUT = timedelta(minutes=20)
#: Auto mode asks the PI for the charter this many times, then goes on without one.
CHARTER_ATTEMPTS = 2
#: Kinds that auto mode asks again after a failed consultation, then settles by the fallback.
#: A charter has its own end: it is skipped.
AUTO_SETTLED_KINDS = ("stage_outcome", "failure", "close")
AUTO_RETRIED_KINDS = ("charter", *AUTO_SETTLED_KINDS)
#: Auto mode reruns a failed stage this many times in one iteration. The next failure ends the run.
AUTO_FAILURE_RERUNS = 2
#: The wait before the retry. The sweep runs the retry, so it starts within one sweep interval.
CHARTER_RETRY_DELAY = timedelta(seconds=30)
#: What the stage shows in place of the PI's advice when the PI failed or did not answer in time.
ADVICE_DEGRADED = "PI advice not available (degraded)"


def pi_active(app_state, run) -> bool:
    """PI is configured and the run has a charter flow (`charter_status` is not `none`)."""
    return app_state.settings.pi_service is not None and run.charter_status != "none"


def run_active(run) -> bool:
    return run.status in ACTIVE_RUN_STATUSES or (
        run.status == "budget_exceeded" and run.pipeline_key is not None
    )


def set_advice(stage_run, state, *, text=None, consultation_id=None, action=None) -> None:
    """Keep the PI's advice on the stage run the researcher accepts. It only informs: no step of
    the Platform waits for it."""
    stage_run.config_snapshot = (stage_run.config_snapshot or {}) | {
        ADVICE_KEY: {
            "state": state,
            "text": text,
            "consultation_id": str(consultation_id) if consultation_id else None,
            "action": action,
        }
    }


def advises(consultation) -> bool:
    """The PI's answer at this point is advice for the researcher, not a decision it applies."""
    return consultation.kind == "stage_outcome" and consultation.authority != "pi"


def add_note(db, run, kind, text, actor, *, consultation_id=None, stage_key=None):
    note = PiNote(
        research_run_id=run.id,
        consultation_id=consultation_id,
        kind=kind,
        text=text,
        actor=actor,
        stage_key=stage_key,
    )
    db.add(note)
    return note


def info_attention(db, run, stage_run, payload) -> None:
    """Auto mode: tell the researcher without waiting. No gate and no notification."""
    append_run_event(
        db,
        run,
        stage_run,
        "attention.required",
        {"stage_run_id": str(stage_run.id) if stage_run else None, "gate_id": None}
        | payload
        | {"blocking": False},
    )


async def failed_stage_runs(db, stage_run) -> int:
    """Failed stage runs of this stage in its iteration: the first failure and every rerun."""
    await db.flush()
    return (
        await db.scalar(
            select(func.count())
            .select_from(StageRun)
            .where(
                StageRun.research_run_id == stage_run.research_run_id,
                StageRun.stage_key == stage_run.stage_key,
                StageRun.iteration == stage_run.iteration,
                StageRun.status == "FAILED",
            )
        )
        or 0
    )


def end_failed_run(db, run, stage_run, failed: int) -> str:
    """Auto mode: the stage failed too often. The run stays failed with its failure report.

    This is the run ending, not the PI stopping it. Returns the reason that was recorded.
    """
    reason = f"stage failed {failed} times; the run ends with its failure report"
    append_run_event(
        db,
        run,
        stage_run,
        "decision.recorded",
        {"action": "end", "policy": "auto_failure_bound", "failed_runs": failed, "reason": reason},
        actor="system",
    )
    add_note(db, run, "observation", reason, "pi", stage_key=stage_run.stage_key)
    info_attention(db, run, stage_run, {"kind": "failure", "reason": "failure_bound"})
    return reason


async def emit_attention(db, run, stage_run, payload) -> None:
    append_run_event(
        db,
        run,
        stage_run,
        "attention.required",
        {
            "stage_run_id": str(stage_run.id) if stage_run else None,
            "gate_id": (stage_run.open_gate or {}).get("gate_id") if stage_run else None,
        }
        | payload,
    )
    await notify_project_members(
        db,
        run.project_id,
        "run_awaiting_review",
        run_id=run.id,
        roles=(ProjectRole.MANAGER, ProjectRole.RESEARCHER),
    )


def _strip_secrets(request: ConsultationRequest) -> dict:
    """`model_dump` masks SecretStr, but the stored copy must not even hold the mask."""
    data = request.model_dump(mode="json", by_alias=True)
    data["models"]["lead"]["api_key"] = None
    return data


async def open_consultation(db, run, kind, stage_run):
    return await db.scalar(
        select(PiConsultation).where(
            PiConsultation.research_run_id == run.id,
            PiConsultation.kind == kind,
            PiConsultation.stage_run_id.is_(None)
            if stage_run is None
            else PiConsultation.stage_run_id == stage_run.id,
            PiConsultation.status.in_(PI_OPEN_STATUSES),
        )
    )


async def pi_models(db, app_state, kind, models) -> PIModels:
    """The lead is the review model."""
    return PIModels(lead=models.review)


async def request_consultation(
    db, app_state, run, kind, *, stage_run=None
) -> PiConsultation | None:
    """Queue a question for the PI in the caller's transaction; `flush_consultations` sends it.

    One consultation stays open per (stage run, kind). The researcher is told at once
    when the point is theirs; the PI's recommendation follows. Returns None when auto mode has
    rerun the failed stage often enough: nothing is asked and the run ends with its failure.
    """
    existing = await open_consultation(db, run, kind, stage_run)
    if existing is not None:
        return existing
    if kind == "failure" and stage_run is not None and run_mode(run) == "auto":
        failed = await failed_stage_runs(db, stage_run)
        if failed > AUTO_FAILURE_RERUNS:
            end_failed_run(db, run, stage_run, failed)
            return None
    authority = authority_for(run, kind)
    consultation_id = uuid4()
    models = await load_models(db, app_state.secret_box)
    request = await context.build_request(
        db,
        app_state,
        run,
        kind,
        consultation_id=consultation_id,
        authority=authority,
        models=await pi_models(db, app_state, kind, models),
        stage_run=stage_run,
    )
    consultation = PiConsultation(
        id=consultation_id,
        research_run_id=run.id,
        stage_run_id=stage_run.id if stage_run else None,
        kind=kind,
        authority=authority,
        status="queued",
        request=_strip_secrets(request),
    )
    db.add(consultation)
    await db.flush()
    append_run_event(
        db,
        run,
        stage_run,
        "pi.consultation_requested",
        {"consultation_id": str(consultation_id), "kind": kind, "authority": authority},
    )
    if advises(consultation) and stage_run is not None:
        set_advice(stage_run, "pending", consultation_id=consultation_id)
    elif authority == "researcher":
        await emit_attention(
            db,
            run,
            stage_run,
            {
                "consultation_id": str(consultation_id),
                "kind": kind,
                "reason": "researcher_decision",
            },
        )
    return consultation


async def flush_consultations(db, app_state, run_id) -> None:
    """Commit, then send what is queued. The PI may answer at once, so nothing stays locked."""
    await db.commit()
    # After the caller's commit: an error while expiring must not roll the caller's work back.
    await expire_late_consultations(db, app_state, run_id)
    await dispatch_queued(app_state, run_id)


def _late_filter(cutoff):
    """Asked long ago, no result: in auto, where no human would retry it, and the advice at a
    stage outcome, which shows as degraded rather than wait."""
    return (
        PiConsultation.status.in_(("queued", "sent")),
        PiConsultation.created_at < cutoff,
        or_(ResearchRun.interaction_mode == "auto", PiConsultation.kind == "stage_outcome"),
    )


async def expire_late_consultations(db, app_state, run_id) -> None:
    """In auto, a PI that never answers a consultation counts as failed, so it is asked again or
    settled.

    Each row commits on its own. A row that fails is logged and left for the next sweep.
    """
    cutoff = datetime.now(UTC) - PI_ANSWER_TIMEOUT
    ids = list(
        await db.scalars(
            select(PiConsultation.id)
            .join(ResearchRun, ResearchRun.id == PiConsultation.research_run_id)
            .where(PiConsultation.research_run_id == run_id, *_late_filter(cutoff))
        )
    )
    for consultation_id in ids:
        try:
            row = await db.scalar(
                select(PiConsultation)
                .where(PiConsultation.id == consultation_id)
                .with_for_update()
                .execution_options(populate_existing=True)
            )
            if row.status in {"queued", "sent"} and row.result is None:
                await fail_consultation(
                    db, row, "pi_timeout", "The PI did not answer in time", app_state=app_state
                )
            await db.commit()
        except Exception:  # noqa: BLE001 - one bad row must not block the others
            logger.exception("Expiring consultation %s failed", consultation_id)
            await db.rollback()


async def sweep(app_state) -> None:
    """Recover what no event triggers: a consultation that never answered, a failed one to ask
    again (auto), a review gate whose background answer was lost (for example, a restart between
    the engine event and the task), a stage whose engine could not be reached, an engine run that
    an engine restart left paused, and a running stage whose engine lost its run. It also queues
    the engine copies that retention ends and works the pending purges."""
    if app_state.settings.pi_service is not None:
        await _sweep_consultations(app_state)
    from management.research.orchestrator import (  # noqa: PLC0415
        detect_lost_engine_runs,
        resend_lost_cancels,
        restart_unreached_stages,
        resume_interrupted_runs,
        settle_migrated_cases,
        start_scheduled_stages,
    )

    for step in (
        detect_lost_engine_runs,
        start_scheduled_stages,
        restart_unreached_stages,
        resume_interrupted_runs,
        resend_lost_cancels,
        settle_migrated_cases,
        queue_retention_purges,
        purge_pending,
        prune_spent_rows,
    ):
        try:
            await step(app_state)
        except Exception:  # noqa: BLE001 - one failing step must not skip the others this pass
            logger.exception("Sweep step %s failed", step.__name__)


async def _sweep_consultations(app_state) -> None:
    cutoff = datetime.now(UTC) - PI_ANSWER_TIMEOUT
    async with app_state.session_factory() as db:
        late = await db.scalars(
            select(PiConsultation.research_run_id)
            .join(ResearchRun, ResearchRun.id == PiConsultation.research_run_id)
            .where(*_late_filter(cutoff))
        )
        gated = await db.execute(
            select(StageRun.research_run_id, StageRun.open_gate).where(StageRun.status == "RUNNING")
        )
        run_ids = set(late) | {run_id for run_id, gate in gated if gate}
    for run_id in run_ids:
        try:
            async with app_state.session_factory() as db:
                app_state.notification_hub.bind(db)
                app_state.run_event_hub.bind(db)
                await flush_consultations(db, app_state, run_id)
        except Exception:  # noqa: BLE001 - one run must not stop the sweep of the others
            logger.exception("PI sweep failed for run %s", run_id)
    await retry_failed_consultations(app_state)


async def sweep_forever(app_state, interval: float = 60.0) -> None:
    while True:
        await asyncio.sleep(interval)
        try:
            await sweep(app_state)
        except Exception:  # noqa: BLE001
            logger.exception("PI sweep failed")


async def dispatch_queued(app_state, run_id) -> None:
    client = getattr(app_state, "pi_client", None)
    if client is None:
        return
    async with app_state.session_factory() as db:
        app_state.notification_hub.bind(db)
        app_state.run_event_hub.bind(db)
        while rows := list(
            await db.scalars(
                select(PiConsultation)
                .where(PiConsultation.research_run_id == run_id, PiConsultation.status == "queued")
                .order_by(PiConsultation.created_at)
            )
        ):
            await _send(db, app_state, client, rows)


async def _send(db, app_state, client, rows) -> None:
    now = datetime.now(UTC)
    for row in rows:
        row.status, row.sent_at = "sent", now
    await db.commit()
    try:
        models = await load_models(db, app_state.secret_box)
    except APIError:
        models = None
    for row in rows:
        failure = None
        request = None
        if models is not None:
            try:
                run = await db.get(ResearchRun, row.research_run_id)
                leased = await lease_pi_models(
                    db,
                    app_state.settings,
                    row,
                    run,
                    await pi_models(db, app_state, row.kind, models),
                )
                await db.commit()  # the PI calls the gateway with this lease in its own request
                request = ConsultationRequest.model_validate(row.request).model_copy(
                    update={
                        "models": leased,
                        # The run spent tokens since the request was built.
                        "token_budget": max(1, run.token_budget - run.tokens_used),
                    }
                )
            except APIError:
                pass
            except ValidationError:
                # Queued under an older contract: the stored request no longer parses.
                failure = (
                    "pi_request_invalid",
                    "The stored question is out of date; ask the PI again",
                )
        if failure is None and request is None:
            failure = ("models_not_configured", "The PI models are not configured")
        elif failure is None:
            try:
                await client.consult(request)
            except PIUnavailable:
                failure = ("pi_unavailable", "The PI could not be reached")
            except PIError:
                failure = ("pi_rejected", "The PI rejected the consultation")
        if failure is not None:
            # The PI may have answered through the callback before the error came back.
            row = await db.scalar(
                select(PiConsultation)
                .where(PiConsultation.id == row.id)
                .with_for_update()
                .execution_options(populate_existing=True)
            )
            if row.status == "sent" and row.result is None:
                await fail_consultation(db, row, *failure, app_state=app_state)
        await db.commit()


async def fail_consultation(db, consultation, code, message, *, app_state=None) -> None:
    """The PI cannot decide: the researcher does, and may retry. In auto nobody waits: the
    consultation is asked again once, then the fallback decides.
    """
    consultation.status = "failed"
    consultation.failure = {"code": code, "message": message}
    consultation.resolved_at = datetime.now(UTC)
    run = await db.scalar(
        select(ResearchRun)
        .where(ResearchRun.id == consultation.research_run_id)
        .with_for_update()
        .execution_options(populate_existing=True)
    )
    stage_run = (
        await db.get(StageRun, consultation.stage_run_id) if consultation.stage_run_id else None
    )
    if _auto_charter_pending(run, consultation):
        # Nobody answers in auto: the first failure is retried by the sweep, the second is skipped.
        if await _failures(db, run.id, "charter", None) >= CHARTER_ATTEMPTS:
            from management.research.pi.apply import skip_charter  # noqa: PLC0415

            await skip_charter(db, app_state, run, consultation)
        return
    if consultation.kind in AUTO_SETTLED_KINDS and run_mode(run) == "auto":
        failures = await _failures(db, run.id, consultation.kind, consultation.stage_run_id)
        if failures >= CHARTER_ATTEMPTS:
            from management.research.pi.apply import fallback_after_pi_failure  # noqa: PLC0415

            await fallback_after_pi_failure(db, app_state, run, consultation, stage_run)
        return
    if advises(consultation) and stage_run is not None:
        # Advice only: the stage shows it as degraded and the researcher accepts as usual.
        set_advice(
            stage_run, "degraded", text=ADVICE_DEGRADED, consultation_id=consultation.id
        )
        return
    await emit_attention(
        db,
        run,
        stage_run,
        {
            "consultation_id": str(consultation.id),
            "kind": consultation.kind,
            "reason": "pi_failed",
            "code": code,
        },
    )


def _auto_charter_pending(run, consultation) -> bool:
    return (
        consultation.kind == "charter"
        and run_mode(run) == "auto"
        and run.charter_status == "pending"
        and run_active(run)
    )


async def _failures(db, run_id, kind, stage_run_id) -> int:
    await db.flush()
    return (
        await db.scalar(
            select(func.count())
            .select_from(PiConsultation)
            .where(
                PiConsultation.research_run_id == run_id,
                PiConsultation.kind == kind,
                PiConsultation.stage_run_id.is_(None)
                if stage_run_id is None
                else PiConsultation.stage_run_id == stage_run_id,
                PiConsultation.status == "failed",
            )
        )
        or 0
    )


async def retry_failed_consultations(app_state) -> None:
    """Auto mode: ask again once, `CHARTER_RETRY_DELAY` after the first failure."""
    from management.research.pi.apply import is_current, retry  # noqa: PLC0415

    cutoff = datetime.now(UTC) - CHARTER_RETRY_DELAY
    async with app_state.session_factory() as db:
        failed = list(
            await db.execute(
                select(PiConsultation.id, PiConsultation.research_run_id, ResearchRun.project_id)
                .join(ResearchRun, ResearchRun.id == PiConsultation.research_run_id)
                .where(
                    PiConsultation.kind.in_(AUTO_RETRIED_KINDS),
                    PiConsultation.status == "failed",
                    PiConsultation.resolved_at < cutoff,
                    ResearchRun.interaction_mode == "auto",
                )
            )
        )
    for consultation_id, run_id, project_id in failed:
        try:
            async with app_state.session_factory() as db:
                app_state.notification_hub.bind(db)
                app_state.run_event_hub.bind(db)
                run = await db.get(ResearchRun, run_id)
                consultation = await db.get(PiConsultation, consultation_id)
                kind, stage_run_id = consultation.kind, consultation.stage_run_id
                stage_run = await db.get(StageRun, stage_run_id) if stage_run_id else None
                if (
                    (kind == "charter" and run.charter_status != "pending")
                    or await _failures(db, run_id, kind, stage_run_id) != 1
                    or await open_consultation(db, run, kind, stage_run) is not None
                    or not await is_current(db, run, consultation, stage_run)
                ):
                    continue  # already retried, a retry is in flight, or nothing is left to ask
                await retry(db, app_state, consultation_id, project_id=project_id)
                await flush_consultations(db, app_state, run_id)
        except Exception:  # noqa: BLE001 - one run must not stop the others
            logger.exception("Consultation retry failed for run %s", run_id)


def result_tokens(result) -> int:
    """Tokens a PI result used: input and output."""
    return sum(usage.input_tokens + usage.output_tokens for usage in result.usage.values())


async def result_usage_parts(db, result) -> list[Part]:
    """What each model role of a PI result used: the lead ran the review model."""
    profiles = {
        row.role: row
        for row in await db.scalars(select(ModelProfile).where(ModelProfile.scope == "global"))
    }
    parts = []
    for role, usage in result.usage.items():
        profile = profiles.get("review")
        parts.append(
            Part(
                str(role),
                profile.provider if profile else None,
                profile.model if profile else "unknown",
                usage.input_tokens,
                usage.output_tokens,
            )
        )
    return parts


def describe_selection(selection: dict | None) -> str:
    """``hypothesis_ids: H1, H2`` for a selection; empty when nothing is selected."""
    parts = []
    for key, value in (selection or {}).items():
        if value:
            items = value if isinstance(value, list) else [value]
            parts.append(f"{key}: {', '.join(str(item) for item in items)}")
    return "; ".join(parts)


async def mark_overridden(
    db,
    app_state,
    run,
    *,
    kinds,
    stage_run_id=None,
    gate_id=None,
    what,
    reason=None,
    selection=None,
    note=None,
) -> None:
    """A researcher decided on a point where the PI was asked: record it in the notebook.

    The entry keeps what the researcher chose (selection, note), not only that they chose, so
    a later consultation can follow it (live: a narrowed hypothesis set was lost on send-back).
    """
    if not pi_active(app_state, run):
        return
    query = select(PiConsultation).where(
        PiConsultation.research_run_id == run.id,
        PiConsultation.kind.in_(kinds),
        PiConsultation.status.in_(PI_OPEN_STATUSES),
    )
    if stage_run_id is not None:
        query = query.where(PiConsultation.stage_run_id == stage_run_id)
    if gate_id is not None:
        query = query.where(PiConsultation.gate_id == gate_id)
    chosen = describe_selection(selection)
    noted = False
    for consultation in list(await db.scalars(query)):
        decision = (consultation.result or {}).get("decision") or {}
        recommended = decision.get("action")
        consultation.status = "overridden"
        consultation.resolved_at = datetime.now(UTC)
        text = f"The researcher overrode the PI at {consultation.kind}: {what}"
        text += f", selecting {chosen}." if chosen else "."
        if recommended:
            text += f" The PI had recommended {recommended}"
            proposed = describe_selection(decision.get("selection"))
            text += f" with {proposed}." if proposed and proposed != chosen else "."
        if reason:
            text += f" Reason: {reason}"
        if note:
            text += f" Researcher's note: {note}"
        add_note(
            db,
            run,
            "override",
            text,
            "user",
            consultation_id=consultation.id,
            stage_key=(consultation.request.get("situation") or {}).get("stage_key"),
        )
        noted = True
    # What the researcher chose still binds later consultations when the PI had no say yet.
    if not noted and (note or chosen) and stage_run_id is not None:
        stage_run = await db.get(StageRun, stage_run_id)
        text = f"The researcher decided before the PI: {what}"
        text += f", selecting {chosen}." if chosen else "."
        if reason:
            text += f" Reason: {reason}"
        if note:
            text += f" Researcher's note: {note}"
        add_note(
            db, run, "override", text, "user", stage_key=stage_run.stage_key if stage_run else None
        )
