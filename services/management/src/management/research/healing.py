"""Self-healing: an infrastructure failure never ends a run.

A stage that failed for a transient reason is started again by the sweep, after a wait that grows
with each try. A defect or a choice only a person can make stops the stage and says so in plain
words. `recovery_for` tells the researcher which of the two is happening.
"""

import logging
import re
from datetime import UTC, datetime, timedelta
from typing import Literal
from uuid import UUID

from logos_contract import (
    FAILURE_ENGINE_RUN_LOST,
    FAILURE_STAGE_TIME_LIMIT,
    PLATFORM_DATASET,
    Inputs,
    parse_schema_id,
)
from sqlalchemy import select

from management.core.errors import APIError
from management.core.roles import ProjectRole
from management.datasets.models import DatasetVersion
from management.notifications.service import notify_project_members
from management.research.engines.client import EngineContractMismatch, EngineUnavailable
from management.research.models import (
    PiConsultation,
    RunArtifact,
    RunEvent,
    StageDecision,
    StageRun,
)
from management.research.schemas.runs import Recovery
from management.research.stage_runs import append_run_event

logger = logging.getLogger(__name__)

FAILURE_ENGINE_EVENTS_LOST = "ENGINE_EVENTS_LOST"
FAILURE_ENGINE_UNREACHABLE = "ENGINE_UNREACHABLE"
#: The engine sent an event number again with other content: its record of the stage is not
#: trusted. Not transient: a person decides whether to rerun.
FAILURE_EVENT_CONFLICT = "ENGINE_EVENT_CONFLICT"
#: The Platform cannot apply an event the engine sent (for example, it publishes an artifact the
#: engine never uploaded): the same event is refused on every replay. A person decides.
FAILURE_EVENT_REFUSED = "ENGINE_EVENT_REFUSED"
FAILURE_ABANDONED = "ABANDONED"
#: A stage ended because an earlier accepted stage never made an object it needs.
FAILURE_STAGE_INPUT_MISSING = "STAGE_INPUT_MISSING"
#: A stage ended because a stored input file is gone and cannot be found again.
FAILURE_INPUT_ARTIFACT_MISSING = "INPUT_ARTIFACT_MISSING"
# FAILURE_STAGE_TIME_LIMIT (the stage worked longer than the project's stage limit) is not
# transient: a rerun would hang the same way, so `classify` leaves it a defect and the stage is
# never rerun by itself.

#: How long the Platform waits before each automatic rerun of one stage. A bound above the number
#: of waits repeats the last wait.
HEAL_WAITS = (timedelta(minutes=1), timedelta(minutes=10), timedelta(minutes=60))
#: The bound shown when a rerun does not record its own (the setting `stage_max_heals` decides).
MAX_HEALS = len(HEAL_WAITS)
#: The engine's words when a stage starts without an object it needs.
_MISSING_INPUT = re.compile(r"The run needs (?P<what>.+?) as an input \((?P<schema>[^)\s]+)\)")

TRANSIENT_CODES = frozenset(
    {
        FAILURE_ENGINE_RUN_LOST,
        FAILURE_ENGINE_EVENTS_LOST,
        FAILURE_ENGINE_UNREACHABLE,
        "PROVIDER_UNAVAILABLE",
        "PLATFORM_ERROR",
        "ENGINE_ERROR",
    }
)
#: The engine's words when the Platform answers 404 for an input artifact.
DOWNLOAD_MISSING = "input artifact download failed: HTTP 404"
NEEDS_YOU_CODES = frozenset({FAILURE_ABANDONED, "CREDENTIALS_REQUIRED"})

_PLAIN = {
    FAILURE_ENGINE_RUN_LOST: "The engine lost this run.",
    FAILURE_ENGINE_EVENTS_LOST: "The engine finished, but its final events never arrived.",
    FAILURE_ENGINE_UNREACHABLE: "The engine could not be reached.",
    "PROVIDER_UNAVAILABLE": "The model provider is not answering.",
    "PLATFORM_ERROR": "The engine could not reach the Platform.",
    "ENGINE_ERROR": "The engine hit an internal error.",
    "INVALID_PARAMS": "The stage started without an input it needs.",
}

Kind = Literal["transient", "needs_you", "defect"]


def failure_code(stage) -> str:
    return str((stage.failure or {}).get("code") or "UNKNOWN")


def classify(stage, previous_failed) -> Kind:
    """`previous_failed` is the failed row this one reran, if any. A crash twice at the same
    step (`ENGINE_ERROR`) is a bug: another try would only repeat it."""
    code = failure_code(stage)
    if code in NEEDS_YOU_CODES:
        return "needs_you"
    if code not in TRANSIENT_CODES:
        return "defect"
    if code == "PLATFORM_ERROR" and DOWNLOAD_MISSING in str((stage.failure or {}).get("message")):
        return "defect"  # an input that is not there now is not there in an hour
    if (
        code == "ENGINE_ERROR"
        and previous_failed is not None
        and failure_code(previous_failed) == code
        and previous_failed.step_key == stage.step_key
    ):
        return "defect"
    return "transient"


def max_heals(app_state) -> int:
    return int(app_state.settings.stage_max_heals)


async def _previous_failed(db, stage) -> StageRun | None:
    if stage.prior_stage_run_id is None:
        return None
    previous = await db.get(StageRun, stage.prior_stage_run_id)
    return previous if previous is not None and previous.status == "FAILED" else None


async def heals_used(db, stage) -> int:
    """The automatic reruns that led to this stage row, in a row. A rerun by a person, the PI or
    a send-back ends the count."""
    count, row = 0, stage
    while row is not None and row.origin_decision_id is not None:
        decision = await db.get(StageDecision, row.origin_decision_id)
        if decision is None or decision.action != "rerun" or decision.actor != "system":
            break
        count += 1
        row = await db.get(StageRun, row.prior_stage_run_id) if row.prior_stage_run_id else None
    return count


class _HealBlocked(Exception):
    """The rerun cannot be scheduled now; the researcher is asked instead."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


async def _stop_requested(db, run, stage) -> bool:
    if run.status == "stopped":
        return True
    return (
        await db.scalar(
            select(StageDecision.id)
            .where(StageDecision.stage_run_id == stage.id, StageDecision.action == "stop")
            .limit(1)
        )
    ) is not None


def aware(moment: datetime) -> datetime:
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)  # SQLite drops the zone


async def _researcher_paused(db, run, stage) -> bool:
    """The researcher paused the run while this stage row existed and has not resumed it. The engine
    reports its failure after other events that already moved `run.status`, so the status alone
    cannot say."""
    last = await db.scalar(
        select(RunEvent)
        .where(RunEvent.run_id == run.id, RunEvent.type == "run.status")
        .order_by(RunEvent.seq.desc())
        .limit(1)
    )
    return (
        last is not None
        and (last.payload or {}).get("status") == "paused"
        and aware(last.created_at) >= aware(stage.created_at)
    )


async def after_stage_failed(db, app_state, run, stage, *, was: str) -> bool:
    """Call after a stage failed, before the PI or the researcher is asked. `was` is the run status
    before the failure. Returns True when an automatic rerun is scheduled: the caller then asks
    nobody. A researcher's pause or stop is never overridden."""
    if (
        was in {"paused", "stopped"}
        or await _researcher_paused(db, run, stage)
        or await _stop_requested(db, run, stage)
    ):
        return False
    limit = max_heals(app_state)
    if limit > 0 and (problem := _input_problem(stage)) is not None:
        return await _heal_inputs(db, app_state, run, stage, problem, limit)
    if classify(stage, await _previous_failed(db, stage)) != "transient":
        return False
    code, used = failure_code(stage), await heals_used(db, stage)
    if used >= limit:
        await _hand_over(db, app_state, run, stage, used, code)
        return False
    failure = dict(stage.failure or {})
    try:
        # A savepoint: a rerun that breaks half way leaves nothing, and the failure still stands.
        async with db.begin_nested():
            await _schedule_heal(db, app_state, run, stage, code, used, limit)
    except Exception as exc:  # noqa: BLE001 - any error here must leave the failure to be reported
        if isinstance(exc, _HealBlocked):
            blocked = {"code": exc.code, "message": exc.message}
        else:
            logger.exception("Scheduling a rerun of stage run %s failed", stage.id)
            blocked = {
                "code": getattr(exc, "code", None) or "HEAL_FAILED",
                "message": getattr(exc, "message", None)
                or "The Platform could not schedule another try.",
            }
        await db.refresh(run)  # the savepoint rolled back what the rerun touched
        await db.refresh(stage)
        stage.failure = failure | {"heal_blocked": blocked}
        return False
    return True


async def _hand_over(db, app_state, run, stage, used: int, code: str) -> None:
    """The Platform will not try again by itself: tell the people who can act."""
    append_run_event(db, run, stage, "stage.heal_exhausted", {"attempts": used, "code": code})
    app_state.alert_webhook.send_after_commit(
        db,
        "stage.heal_exhausted",
        f"A stage failed again after {used} automatic reruns and now waits for a person.",
        project_id=run.project_id,
        stage_id=stage.id,
    )
    if run.interaction_mode == "auto":  # in light mode the caller raises the attention
        await notify_project_members(
            db,
            run.project_id,
            "run_awaiting_review",
            run_id=run.id,
            roles=(ProjectRole.MANAGER, ProjectRole.RESEARCHER),
        )


def _input_problem(stage) -> tuple[str, str | None] | None:
    """`("missing_input", schema)` when the engine says the stage started without an object it
    needs, `("artifact_404", None)` when an input file could not be downloaded."""
    message = str((stage.failure or {}).get("message"))
    if failure_code(stage) == "INVALID_PARAMS" and (found := _MISSING_INPUT.search(message)):
        return "missing_input", found["schema"]
    if failure_code(stage) == "PLATFORM_ERROR" and DOWNLOAD_MISSING in message:
        return "artifact_404", None
    return None


def _ref_keys(refs) -> set[tuple[str, str]]:
    return {(ref.artifact_id, ref.sha256) for ref in refs}


async def _current_refs(db, app_state, run, stage, inputs: Inputs):
    """The input files the stage would get if it started now, read from what the run holds.
    None when they cannot be worked out (a revision starts from the run it revises)."""
    from management.research import orchestrator  # noqa: PLC0415 - orchestrator imports this module

    if inputs.revision:
        return None
    pipeline = app_state.settings.pipelines[run.pipeline_key]
    index = next(i for i, config in enumerate(pipeline) if config.stage_key == stage.stage_key)
    if index == 0:
        return (await orchestrator.first_stage_inputs(db, app_state, run)).artifacts
    previous = await db.scalar(
        select(StageRun)
        .where(
            StageRun.research_run_id == run.id,
            StageRun.stage_key == pipeline[index - 1].stage_key,
            StageRun.status == "ACCEPTED",
            StageRun.iteration <= stage.iteration,
        )
        .order_by(StageRun.iteration.desc(), StageRun.created_at.desc())
        .limit(1)
    )
    primary_id = (previous.config_snapshot or {}).get("published_artifact_id") if previous else None
    primary = await db.get(RunArtifact, UUID(primary_id)) if primary_id else None
    if primary is None:
        return None
    extra = await orchestrator._extra_input_refs(  # noqa: SLF001
        db, app_state, run, previous, primary, pipeline[index]
    )
    ref = orchestrator.artifact_ref(app_state, pipeline[index].engine, primary)
    return [ref, *extra]


async def _gone(db, app_state, refs) -> list:
    """The refs whose record or stored file no longer exists."""
    gone = []
    for ref in refs:
        model = DatasetVersion if ref.schema_id == PLATFORM_DATASET else RunArtifact
        row = await db.get(model, UUID(ref.artifact_id))
        if row is None or not await app_state.file_store.exists(row.storage_key):
            gone.append(ref)
    return gone


#: What `_producer` says when no earlier stage of the pipeline makes the schema.
_NO_PRODUCER = "earlier"


async def _producer(app_state, run, stage, schema: str) -> str:
    """The stage before this one that makes `schema`, for the message."""
    from management.research import orchestrator  # noqa: PLC0415

    name = parse_schema_id(schema)[0]
    pipeline = app_state.settings.pipelines[run.pipeline_key]
    index = next(i for i, config in enumerate(pipeline) if config.stage_key == stage.stage_key)
    for config in reversed(pipeline[:index]):
        try:
            caps = await orchestrator.engine_capabilities(app_state, config.engine)
        except APIError:
            continue
        if any(parse_schema_id(out.schema_id)[0] == name for out in caps.output_schemas):
            return config.stage_key
    return _NO_PRODUCER


async def _heal_inputs(db, app_state, run, stage, problem, limit: int) -> bool:
    """Read the stage's input files again from what the run holds and start the stage with them
    once. When they are the same files, or one is gone, the stage ends here with a stable code
    that says what to do. Returns True when a rerun is scheduled."""
    kind, schema = problem
    used = await heals_used(db, stage)
    inputs = Inputs.model_validate((stage.config_snapshot or {})["inputs"])
    refs = await _current_refs(db, app_state, run, stage, inputs) if used < limit else None
    gone = await _gone(db, app_state, refs if refs is not None else inputs.artifacts)
    changed = refs is not None and _ref_keys(refs) != _ref_keys(inputs.artifacts)
    if changed and kind == "missing_input":
        needed = parse_schema_id(schema)[0]
        changed = any(parse_schema_id(ref.schema_id)[0] == needed for ref in refs)
    if changed and not gone:
        return await _rebuild_rerun(db, app_state, run, stage, inputs, refs, used, limit)
    if kind == "missing_input":
        code = FAILURE_STAGE_INPUT_MISSING
        what = _MISSING_INPUT.search(str(stage.failure.get("message")))["what"]
        producer = await _producer(app_state, run, stage, schema)
        message = (
            f"The {stage.stage_key} stage needs {what}, and the {producer} stage was accepted "
            "without making it. Send that stage back so it can finish what is missing."
        )
    else:
        code = FAILURE_INPUT_ARTIFACT_MISSING
        message = (
            "A stored result of an earlier stage is gone. Send that stage back to make it again."
            if gone and all(ref.schema_id != PLATFORM_DATASET for ref in gone)
            else "A file the stage needs could not be found. Upload the dataset again."
        )
    stage.failure = {**stage.failure, "code": code, "message": message}
    if kind == "missing_input" and producer != _NO_PRODUCER:
        # the stage that was accepted without it is the one to send back: the attention names it
        stage.failure = {**stage.failure, "send_back_to": producer, "missing": schema}
    await _hand_over(db, app_state, run, stage, used, code)
    return False


async def _rebuild_rerun(db, app_state, run, stage, inputs, refs, used, limit) -> bool:
    failure = dict(stage.failure)
    try:
        async with db.begin_nested():
            await _schedule_heal(
                db,
                app_state,
                run,
                stage,
                failure_code(stage),
                used,
                limit,
                inputs=inputs.model_copy(update={"artifacts": refs}),
            )
    except Exception as exc:  # noqa: BLE001 - any error here must leave the failure to be reported
        logger.exception("Scheduling a rerun of stage run %s failed", stage.id)
        await db.refresh(run)  # the savepoint rolled back what the rerun touched
        await db.refresh(stage)
        stage.failure = failure | {
            "heal_blocked": {
                "code": getattr(exc, "code", None) or "HEAL_FAILED",
                "message": getattr(exc, "message", None)
                or "The Platform could not schedule another try.",
            }
        }
        return False
    return True


async def _schedule_heal(
    db, app_state, run, stage, code, used, limit, *, inputs: Inputs | None = None
) -> None:
    from management.research import orchestrator  # noqa: PLC0415 - orchestrator imports this module

    config, _, _ = orchestrator._pipeline_config(app_state, run, stage.stage_key)  # noqa: SLF001
    try:
        # Check what the rerun needs before it writes anything: a half-made rerun cannot be undone.
        caps = await orchestrator.engine_capabilities(app_state, config.engine)
        await orchestrator._engine_keys(db, app_state, caps)  # noqa: SLF001
    except APIError as exc:
        if exc.code != "ENGINE_UNAVAILABLE":  # a down engine is what the rerun waits out
            logger.warning("Cannot schedule a rerun of stage run %s: %s", stage.id, exc.message)
            raise _HealBlocked(exc.code, exc.message) from exc
    except (EngineUnavailable, EngineContractMismatch) as exc:
        logger.warning("Cannot schedule a rerun of stage run %s now", stage.id, exc_info=True)
        raise _HealBlocked(
            "ENGINE_UNAVAILABLE", "The engine could not be reached to plan another try."
        ) from exc
    next_try = datetime.now(UTC) + HEAL_WAITS[min(used, len(HEAL_WAITS) - 1)]
    keeps = (
        "starting the revision again from the accepted version"
        if (stage.config_snapshot or {}).get("inputs", {}).get("revision")
        else "reading its input files again"
        if inputs is not None
        else "keeping the steps that finished"
    )
    reason = f"{_PLAIN[code]} Trying again by itself (try {used + 1} of {limit}), {keeps}."
    await orchestrator.rerun_stage(
        db,
        app_state,
        stage,
        actor="system",
        user_id=None,
        reason=reason,
        start_after=next_try,
        inputs=inputs,
        fresh=inputs is not None,
        max_heals=limit,
    )
    append_run_event(
        db,
        run,
        stage,
        "stage.healing",
        {
            "attempt": used + 1,
            "max_attempts": limit,
            "next_try_at": next_try.isoformat(),
            "code": code,
            "reason": reason,
        },
        actor="system",
    )


def _start_after(stage) -> datetime | None:
    raw = (stage.config_snapshot or {}).get("start_after")
    return datetime.fromisoformat(raw) if raw else None


def _failed_reason(stage, kind: Kind, used: int) -> str:
    code, step = failure_code(stage), stage.step_key
    where = f" at step {step}" if step else ""
    blocked = (stage.failure or {}).get("heal_blocked")
    if blocked and kind == "transient":
        return (
            f"{_PLAIN[code]} The Platform could not plan another try: {blocked['message']} "
            "Fix that, then rerun the stage."
        )
    if code in {FAILURE_STAGE_INPUT_MISSING, FAILURE_INPUT_ARTIFACT_MISSING}:
        return str((stage.failure or {}).get("message"))
    if code == FAILURE_ABANDONED:
        return "A project manager abandoned this run. Rerun the stage to continue."
    if code == FAILURE_STAGE_TIME_LIMIT:
        return str((stage.failure or {}).get("message"))
    if kind == "defect":
        return (
            f"The {stage.stage_key} stage failed with {code}{where}. This is a defect, not a "
            "temporary problem, so trying again by itself would not help."
        )
    if kind == "transient" and not used:
        return (
            f"{_PLAIN[code]} The {stage.stage_key} stage did not try again by itself. "
            "Rerun it when the cause is fixed."
        )
    if kind == "transient":
        return (
            f"{_PLAIN[code]} The {stage.stage_key} stage used all {used} automatic tries. "
            "Rerun it when the cause is fixed."
        )
    return f"The {stage.stage_key} stage failed with {code}{where}. Fix the cause, then rerun it."


async def _awaiting_researcher(db, run_ids) -> dict:
    """The oldest PI consultation of each run that waits for the researcher."""
    found: dict = {}
    rows = await db.scalars(
        select(PiConsultation)
        .where(
            PiConsultation.research_run_id.in_(list(run_ids)),
            PiConsultation.status == "awaiting_researcher",
        )
        .order_by(PiConsultation.created_at)
    )
    for row in rows:
        found.setdefault(row.research_run_id, row)
    return found


async def recovery_for(db, run, stage=None) -> Recovery:
    """What the researcher should know about getting this run going: `stage` is its latest row."""
    if stage is None:
        from management.research.orchestrator import current_stage  # noqa: PLC0415

        stage = await current_stage(db, run)
    awaiting = (await _awaiting_researcher(db, [run.id])).get(run.id)
    return await _recovery(db, run, stage, awaiting)


async def recoveries_for(db, runs) -> dict:
    """`recovery_for` for a page of runs, in a fixed number of queries: the stage rows of all the
    runs, the decisions that started them again, and the consultations that wait."""
    ids = [run.id for run in runs]
    if not ids:
        return {}
    rows = list(await db.scalars(select(StageRun).where(StageRun.research_run_id.in_(ids))))
    origins = [row.origin_decision_id for row in rows if row.origin_decision_id is not None]
    # Kept in lists: the session holds loaded rows weakly, and `db.get` below reads them from it.
    decisions = (
        list(await db.scalars(select(StageDecision).where(StageDecision.id.in_(origins))))
        if origins
        else []
    )
    latest: dict = {}
    for row in rows:
        key = (row.iteration, row.created_at)
        if row.research_run_id not in latest or key > latest[row.research_run_id][0]:
            latest[row.research_run_id] = (key, row)
    awaiting = await _awaiting_researcher(db, ids)
    out = {}
    for run in runs:
        stage = latest[run.id][1] if run.id in latest else None
        out[run.id] = await _recovery(db, run, stage, awaiting.get(run.id))
    del rows, decisions
    return out


async def _recovery(db, run, stage, awaiting) -> Recovery:
    result = await _stage_recovery(db, run, stage)
    if (
        result.state == "none"
        and awaiting is not None
        and run.status in {"running", "awaiting_review"}
    ):
        if awaiting.kind == "charter":
            return Recovery(
                state="needs_you",
                reason="The PI drafted the research charter. Review and endorse it to start.",
                action="endorse_charter",
            )
        return Recovery(
            state="needs_you",
            reason="The PI asked for your decision. Answer it to go on.",
            action="answer_pi",
        )
    return result


async def _stage_recovery(db, run, stage) -> Recovery:
    none = Recovery(state="none", reason="")
    if run.status == "budget_exceeded":
        where = f" in the {stage.stage_key} stage" if stage else ""
        return Recovery(
            state="needs_you",
            reason=f"The run used its token budget{where}. Raise the budget to go on.",
            action="raise_budget",
        )
    if stage is None:
        return none
    if stage.status == "FAILED":
        kind = classify(stage, await _previous_failed(db, stage))
        used = await heals_used(db, stage)
        return Recovery(state="needs_you", reason=_failed_reason(stage, kind, used), action="rerun")
    if stage.status == "STOPPED":
        return Recovery(
            state="needs_you",
            reason=f"The {stage.stage_key} stage was stopped. Rerun it to continue.",
            action="rerun",
        )
    if stage.status in {"PENDING", "RUNNING"}:
        if stage.open_gate:
            return Recovery(
                state="needs_you",
                reason=f"The {stage.stage_key} stage waits for your answer.",
                action="answer_gate",
            )
        if not stage.engine_run_id and stage.intervention_since:
            return Recovery(
                state="needs_intervention",
                reason=f"The engine did not confirm the start of the {stage.stage_key} stage. An "
                "operator sends it again or concludes it; nothing is charged meanwhile.",
                action="wait",
            )
        if not stage.engine_run_id and stage.create_unconfirmed_since:
            # The create was sent and its outcome is not known yet: never shown as started or
            # failed. The sweep sends it again with the same id until the engine answers.
            return Recovery(
                state="healing",
                reason=f"Confirming with the engine that the {stage.stage_key} stage started. "
                "It is asked again by itself.",
                action="wait",
            )
        attempt = await heals_used(db, stage)
        if not attempt:
            return none
        origin = await db.get(StageDecision, stage.origin_decision_id)
        limit = int((origin.payload or {}).get("max_heals", MAX_HEALS))
        previous = await db.get(StageRun, stage.prior_stage_run_id)
        return Recovery(
            state="healing",
            reason=f"{_PLAIN.get(failure_code(previous), 'The stage failed.')} "
            f"Trying again by itself (try {attempt} of {limit}).",
            attempt=attempt,
            max_attempts=limit,
            next_try_at=_start_after(stage) if stage.status == "PENDING" else None,
            action="wait",
        )
    if stage.status == "COMPLETED":
        return Recovery(
            state="needs_you",
            reason=f"The {stage.stage_key} stage is complete and waits for your review.",
            action="accept",
        )
    if run.status == "completed":
        return Recovery(
            state="none", reason="The run is complete. You can redo a stage.", action="redo"
        )
    return none
