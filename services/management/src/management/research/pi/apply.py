"""Take a PI result and act on it: apply it, hand it to the researcher, or drop it as stale."""

import re
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import UUID

from logos_contract import (
    AllowedAction,
    Charter,
    Clarification,
    ConsultationResult,
    Escalation,
    PIDecision,
)
from sqlalchemy import select

from management.access.service import lock_project_scope
from management.core.errors import APIError
from management.research import explorations
from management.research.admission import run_language
from management.research.case import (
    SETTLED_MESSAGE,
    add_clarifications,
    posture_error,
    settle,
    write_charter,
)
from management.research.case import load as load_case
from management.research.cost_ledger import record_consultation_usage
from management.research.explorations import DATASET_ENGINE_KEY
from management.research.jobs.envelope import LOCK_SCHEMA
from management.research.jobs.envelope_models import EnvelopeUnseal
from management.research.models import (
    PiConsultation,
    ResearchRun,
    RunArtifact,
    StageDecision,
    StageRun,
)
from management.research.orchestrator import (
    _consultation_payload,
    _decision_event,
    _relock,
    accept_stage,
    begin_after_charter,
    engine_capabilities,
    rerun_stage,
    send_back,
    stage_awaiting_charter,
    stop_research_run,
    validate_selection,
)
from management.research.pi.authority import escalation_stops, run_mode
from management.research.pi.context import EXPLORED_EVENT
from management.research.pi.findings import ReviewUnreadable, hypothesis_id, latest_review
from management.research.pi.obligations import apply_checks
from management.research.pi.report import store_report
from management.research.pi.service import (
    AUTO_FAILURE_RERUNS,
    add_note,
    advises,
    emit_attention,
    end_failed_run,
    fail_consultation,
    failed_stage_runs,
    info_attention,
    mark_overridden,
    request_consultation,
    result_tokens,
    result_usage_parts,
    run_active,
    set_advice,
)
from management.research.project_record import record_pi_note
from management.research.seal import plan_explores, seals_on_accept
from management.research.stage_runs import append_run_event, recompute_run_tokens

STUCK_AFTER = timedelta(minutes=10)
# The PI is asked about a failed stage or a finished run, so these kinds skip the active check.
FINISHED_OK_KINDS = ("failure", "close")


def _dump(result: ConsultationResult) -> dict:
    return result.model_dump(mode="json")


async def is_current(db, run, consultation, stage_run) -> bool:
    """Whether the situation the PI was asked about still holds."""
    kind = consultation.kind
    if kind not in FINISHED_OK_KINDS and not run_active(run):
        return False
    if kind == "charter":
        return run.charter_status == "pending"
    if stage_run is None:
        return False
    if kind == "stage_outcome":
        return stage_run.status == "COMPLETED"
    if kind == "failure":
        return (
            stage_run.status == "FAILED"
            and stage_run.iteration == run.iteration
            and await db.scalar(
                select(StageRun.id).where(StageRun.prior_stage_run_id == stage_run.id)
            )
            is None
        )
    return kind == "close"  # The engine gate kinds are no longer asked.


async def _blocking_scope(db, app_state, stage_run) -> tuple[str | None, dict[str, set[str]]]:
    """Return (reason the whole artifact is blocked or None, blocking ids per hypothesis id).

    A blocking finding on the whole artifact is a known risk: it blocks nothing and becomes an
    obligation when the stage is accepted. Unreadable review fails closed: the whole artifact is
    blocked.
    """
    try:
        review = await latest_review(db, app_state, stage_run)
    except ReviewUnreadable:
        return "The review findings cannot be read, so the PI cannot accept", {}
    blocked: dict[str, set[str]] = {}
    for finding in review.findings if review else []:
        if finding.severity != "blocking":
            continue
        if (item_id := hypothesis_id(finding.anchor.locator)) is not None:
            blocked.setdefault(item_id, set()).add(finding.finding_id)
    return None, blocked


def _token(value):
    # Ids like "F1-1" are real: a hyphen or word character next to the id is another id.
    return re.compile(rf"(?<![\w-]){re.escape(value)}(?![\w-])")


def _risk_stated(handoff, hypothesis_id, finding_ids) -> bool:
    """A handoff line names the hypothesis as a whole word and one of its blocking findings."""
    hypothesis = _token(hypothesis_id)
    findings = [_token(f) for f in finding_ids]
    return any(
        hypothesis.search(line) and any(f.search(line) for f in findings) for line in handoff
    )


async def _cited_findings(db, app_state, stage_run, result) -> list:
    """The open findings of the stage's latest review that the decision names as a whole word in
    its evidence refs, note, handoff lines or obligation checks, as the review stored them."""
    decision = result.decision
    texts = [
        decision.note or "",
        *result.handoff,
        *(point.ref for point in result.evidence),
        *(f"{c.locator or ''} {c.note or ''}" for c in decision.obligation_checks),
    ]
    try:
        review = await latest_review(db, app_state, stage_run)
    except ReviewUnreadable:
        return []
    return [
        SimpleNamespace(
            locator=f.anchor.locator,
            issue=f.issue,
            suggestion=f.suggestion,
            severity=f.severity,
            category=f.category,
        )
        for f in (review.findings if review else [])
        if f.open and any(_token(f.finding_id).search(text) for text in texts)
    ]


async def check_decision(db, app_state, consultation, stage_run, result) -> Escalation | None:
    """Guards in code: the action is allowed here, and no accept over blocking findings."""
    decision = result.decision
    allowed = {
        a.action: a
        for a in (AllowedAction.model_validate(x) for x in consultation.request["allowed"])
    }
    rule = allowed.get(decision.action)

    def refuse(message):
        return Escalation(
            reason_code="cannot_decide", message=f"Not a valid decision here: {message}"
        )

    if rule is None:
        return refuse(f"{decision.action} is not allowed")
    if decision.action == "accept" and stage_run is not None:
        run = await db.get(ResearchRun, stage_run.research_run_id)
        if await seals_on_accept(db, run, stage_run) and not await plan_explores(
            db, app_state, stage_run
        ):
            return Escalation(
                reason_code="out_of_scope",
                message="Accepting this stage locks the plan; that is the researcher's decision.",
            )
    if (
        decision.action == "accept"
        and rule.selection_key
        and not decision.selection.get(rule.selection_key)
    ):
        return refuse(f"select at least one {rule.selection_key}")
    if decision.action == "send_back":
        config = next(
            (
                c
                for c in app_state.settings.pipelines[
                    (await db.get(ResearchRun, stage_run.research_run_id)).pipeline_key
                ]
                if c.stage_key == decision.target_stage_key
            ),
            None,
        )
        # The dataset is the researcher's own start: no path leads back to it.
        if (
            decision.target_stage_key not in rule.targets
            or config is None
            or config.engine == DATASET_ENGINE_KEY
        ):
            return refuse("target stage is not allowed")
    if decision.action == "explore" and not app_state.settings.explorer_url:
        return refuse("the explorer is not available on this server")
    if decision.action == "explore":
        run = await db.get(ResearchRun, stage_run.research_run_id)
        if not await explorations.explorable(db, app_state, run):
            return refuse("the exploration rows are not available yet")
    if decision.action == "accept" and consultation.kind == "stage_outcome":
        whole, blocked = await _blocking_scope(db, app_state, stage_run)
        chosen = (
            set(decision.selection.get(rule.selection_key) or []) if rule.selection_key else set()
        )
        # An unreadable review is a known risk too: the handoff states it.
        if whole and not result.handoff:
            return Escalation(reason_code="integrity", message=whole)
        unaccepted = sorted(
            h for h in chosen & blocked.keys() if not _risk_stated(result.handoff, h, blocked[h])
        )
        if unaccepted:
            return Escalation(
                reason_code="integrity",
                message=(
                    f"Blocking findings remain on: {', '.join(unaccepted)} (name each in a "
                    "handoff line with its finding id to accept it as a known risk)"
                ),
            )
    return None


async def settle_charter(
    db, app_state, run, charter: Charter, *, author, reason=None, consultation_id=None
):
    """Store the charter in the research case (a new case version) and, the first time, start
    what waits for it: the first stage, or the stage held after the dataset stage (the chosen
    question is known then). A case without a dataset, and a case with a held stage, is settled
    with its charter; with a dataset and no held stage it stays a draft until the dataset stage is
    accepted. Raises 409 CASE_SETTLED on a settled case."""
    starting = run.charter_status == "pending"
    waiting = await stage_awaiting_charter(db, run) if starting else None
    if run.dataset_version_id is None or waiting is not None:
        settle(run, charter=charter)
    else:
        write_charter(run, charter)
    version = run.research_case["version"]
    run.charter_status = "settled"
    append_run_event(
        db,
        run,
        None,
        "pi.charter_settled",
        {"version": version, "author": author}
        | ({"consultation_id": str(consultation_id)} if consultation_id else {}),
        actor="pi" if author == "pi" else "user",
    )
    add_note(
        db,
        run,
        "decision",
        f"Charter settled by {author} (case v{version}): {charter.objectives[0]}"
        + (f" Reason: {reason}" if reason else ""),
        "pi" if author == "pi" else "user",
        consultation_id=consultation_id,
    )
    if starting:
        await begin_after_charter(db, app_state, run, waiting)


async def skip_charter(db, app_state, run, consultation, *, why=None) -> None:
    """Auto mode: the PI could not write a charter. Go on without one and start the first stage.

    A case without a dataset settles here, with no charter, so later stages can start; the
    researcher cannot write a charter after that (`CASE_SETTLED`). A case with a dataset stays a
    draft, and `PUT .../pi/charter` still works until the dataset stage is accepted. When the
    charter was asked for after the dataset stage, the case settles here and the held stage starts.
    """
    waiting = await stage_awaiting_charter(db, run)
    run.charter_status = "skipped"
    failure = consultation.failure or {}
    reason = (
        f"The PI could not write the charter ({why})"
        if why
        else f"The PI could not write the charter ({failure.get('code') or 'failed'}) after a retry"
    )
    append_run_event(
        db,
        run,
        None,
        "pi.charter_skipped",
        {"consultation_id": str(consultation.id), "code": failure.get("code")},
        actor="system",
    )
    if run.dataset_version_id is None or waiting is not None:
        settle(run)  # nothing else will complete the case
    add_note(
        db,
        run,
        "observation",
        f"{reason}. The run goes on without a charter.",
        "pi",
        consultation_id=consultation.id,
    )
    # Non-blocking: the run goes on, so no gate id and no notification.
    append_run_event(
        db,
        run,
        None,
        "attention.required",
        {
            "stage_run_id": None,
            "gate_id": None,
            "consultation_id": str(consultation.id),
            "kind": "charter",
            "reason": "charter_skipped",
            "blocking": False,
        },
    )
    await begin_after_charter(db, app_state, run, waiting)


async def apply_decision(
    db, app_state, run, consultation, stage_run, result, *, actor, user_id, reason=None
):
    """Run the PI decision through the same functions a researcher uses. Returns the decision id."""
    decision = result.decision
    action = decision.action
    cid = consultation.id
    common = {"actor": actor, "user_id": user_id, "consultation_id": cid, "reason": reason}
    if stage_run is not None and decision.obligation_checks:
        apply_checks(run, stage_run.stage_key, decision.obligation_checks, cid)
    if actor == "pi":
        common["decided_by"] = f"pi:{cid}"
    elif actor == "system":
        common["decided_by"] = f"auto-fallback:{cid}"
    if action == "charter":
        await settle_charter(
            db, app_state, run, decision.charter, author="pi", consultation_id=cid, reason=reason
        )
        return None
    if action == "accept":
        validate_selection(stage_run, decision.selection)
        await accept_stage(
            db, app_state, stage_run, selection=decision.selection, note=decision.note, **common
        )
        return await db.scalar(
            select(StageDecision.id)
            .where(StageDecision.stage_run_id == stage_run.id, StageDecision.action == "accept")
            .order_by(StageDecision.decided_at.desc())
            .limit(1)
        )
    if action == "send_back":
        note = "\n".join(filter(None, [decision.note, *result.handoff])) or None
        primary = (stage_run.config_snapshot or {}).get("published_artifact_id")
        if await db.scalar(
            select(EnvelopeUnseal.id).where(EnvelopeUnseal.research_run_id == run.id).limit(1)
        ):
            # The seal and the envelope keep holding: a new lock is required and the old
            # numbers are not reused to choose. The researcher reads that they were seen.
            add_note(
                db,
                run,
                "observation",
                f"Sent back to {decision.target_stage_key} after the confirmatory results were "
                "released. Those results have been seen: what the run finds from here is "
                "exploratory, and the plan needs a new lock.",
                "pi",
                consultation_id=cid,
                stage_key=stage_run.stage_key,
            )
        mode = None
        if decision.target_stage_key == stage_run.stage_key and primary and note:
            # A defect of the stage's own work is repaired in what it published: the engine
            # takes the note as the repair task when it can revise, else starts the stage again.
            caps = await engine_capabilities(
                app_state,
                next(
                    c
                    for c in app_state.settings.pipelines[run.pipeline_key]
                    if c.stage_key == stage_run.stage_key
                ).engine,
            )
            mode = "revise" if caps.revises and stage_run.engine_run_id else "redo"
        # A revision carries the reviewer's own findings the decision names, as a researcher's
        # send-back carries its findings, so the repairing agent reads the exact words.
        cited = (
            await _cited_findings(db, app_state, stage_run, result) if mode == "revise" else []
        )
        row = await send_back(
            db,
            app_state,
            stage_run,
            target_stage_key=decision.target_stage_key,
            note=note,
            artifact_ids=[primary] if primary else [],
            mode=mode,
            findings=cited,
            **common,
        )
        return row.id
    if action == "explore":
        asked = await explorations.ask(
            db, app_state, run, user_id or run.created_by_user_id, decision.question
        )
        append_run_event(
            db,
            run,
            stage_run,
            EXPLORED_EVENT,
            {
                "consultation_id": str(cid),
                "exploration_note_id": str(asked.id),
                "status": asked.status,
            },
            actor=actor,
        )
        # This question is answered: the next one is asked with the note in its context.
        consultation.status, consultation.resolved_at = "applied", datetime.now(UTC)
        await db.flush()
        await request_consultation(db, app_state, run, "stage_outcome", stage_run=stage_run)
        return None
    if action == "stop":
        if not run_active(run) and stage_run is not None:
            # The run already ended (a failed stage): record the decision, nothing to cancel.
            row = StageDecision(
                stage_run_id=stage_run.id,
                action="stop",
                actor=actor,
                decided_by_user_id=user_id,
                reason=reason,
                payload=({"decided_by": common["decided_by"]} if "decided_by" in common else {})
                | _consultation_payload(cid),
            )
            db.add(row)
            _decision_event(db, run, stage_run, row, actor=actor)
            await db.flush()
            return row.id
        row = await stop_research_run(db, app_state, run, **common)
        return row.id if row else None
    if action == "rerun":
        row = await rerun_stage(db, app_state, stage_run, **common)
        return row.id
    raise APIError(409, "CONSULTATION_NOT_ACTIONABLE", "This PI result has no action to apply")


#: Stage names in plain words, per language; a stage not listed keeps its key.
_STAGE_WORDS = {
    "vi": {
        "dataset": "dữ liệu",
        "hypothesis": "giả thuyết",
        "experiment_design": "thiết kế thí nghiệm",
        "execution": "thực thi",
    },
    "en": {
        "dataset": "data",
        "hypothesis": "hypotheses",
        "experiment_design": "experiment design",
        "execution": "execution",
    },
}


#: What a send-back after the researcher's lock drops and what it keeps: the lock and the plan are
#: made again; the answers the Platform carries (``SETTLED_KINDS``) stay.
_LOCK_DROPPED = {
    "vi": (
        " Bạn đã khóa kế hoạch: quay lại sẽ bỏ khóa và kế hoạch hiện tại, và bạn sẽ khóa lại "
        "sau khi làm lại. Những gì bạn đã trả lời được giữ: ngưỡng, dự đoán, thứ tự thời điểm của "
        "các cột và bộ điều chỉnh bạn đã duyệt."
    ),
    "en": (
        " You locked the plan: going back drops the lock and the current plan, and you lock "
        "again after the rework. What you answered stays: the margin, the forecast, the order "
        "in time of the columns and the adjustment set you approved."
    ),
}


async def locked_by_researcher(db, run) -> bool:
    """Whether a stage run of ``run`` that still stands published a lock the researcher made."""
    return (
        await db.scalar(
            select(RunArtifact.id)
            .join(StageRun, StageRun.id == RunArtifact.stage_run_id)
            .where(
                RunArtifact.run_id == run.id,
                RunArtifact.schema_id == LOCK_SCHEMA,
                StageRun.status != "SUPERSEDED",
            )
            .limit(1)
        )
        is not None
    )


def proposal_words(language: str, result: ConsultationResult, locked: bool = False) -> str:
    """What the PI proposes, why and on what, and what the researcher may choose instead, in
    plain words for the researcher (Vietnamese for `vi`, English otherwise). A send-back after
    the researcher's lock (``locked``) also says what it drops and what it keeps."""
    decision = result.decision
    lang = "vi" if language == "vi" else "en"
    stage = _STAGE_WORDS[lang].get(decision.target_stage_key or "", decision.target_stage_key)
    basis = "; ".join(p.point for p in result.evidence[:2] if p.point)
    why = result.rationale or result.brief
    drops = _LOCK_DROPPED[lang] if locked and decision.action == "send_back" else ""
    if lang == "vi":
        want = (
            f"quay lại bước {stage}"
            if decision.action == "send_back"
            else f"hỏi thêm dữ liệu: {decision.question}"
        )
        return (
            f"Trợ lý nghiên cứu đề xuất {want}. Lý do: {why}"
            + (f" Dựa trên: {basis}." if basis else "")
            + drops
            + " Bạn có thể đồng ý bằng một lần bấm, hoặc tự chọn đi tiếp, hoặc quay lại bước khác."
        )
    want = (
        f"go back to {stage}"
        if decision.action == "send_back"
        else f"ask the data a question: {decision.question}"
    )
    return (
        f"The research assistant proposes to {want}. Why: {why}"
        + (f" Based on: {basis}." if basis else "")
        + drops
        + " You can agree with one click, or choose to go on, or to go back to another stage."
    )


def _hand_over(db, run, consultation, stage_run, result):
    consultation.status = "awaiting_researcher"
    consultation.result = _dump(result)
    escalate = result.escalate
    append_run_event(
        db,
        run,
        stage_run,
        "pi.recommendation",
        {
            "consultation_id": str(consultation.id),
            "kind": consultation.kind,
            "action": result.decision.action if result.decision else None,
            "escalation": escalate.model_dump(mode="json") if escalate else None,
        },
        actor="pi",
    )


async def _failed_to_apply(
    db, app_state, run_id, consultation_id, stage_run_id, code, message, *, fallback
) -> None:
    """The decision could not be applied: nothing of it stays. In auto the fallback decides
    (once); otherwise, and when the fallback fails too, the researcher decides."""
    await db.rollback()
    run = await _relock(db, ResearchRun, run_id)
    consultation = await _relock(db, PiConsultation, consultation_id)
    if consultation.status != "decided":
        return
    stage_run = (
        await db.get(StageRun, stage_run_id, populate_existing=True) if stage_run_id else None
    )
    stored = ConsultationResult.model_validate(consultation.result)
    if run_mode(run) == "auto" and not fallback:
        await _settle_by_fallback(
            db,
            app_state,
            run,
            consultation,
            stage_run,
            stored,
            f"applying the PI decision failed: {message}",
        )
        return
    result = stored.model_copy(
        update={
            "escalate": Escalation(
                reason_code="cannot_decide",
                message=f"Applying the PI decision failed: {message}",
            )
        }
    )
    _hand_over(db, run, consultation, stage_run, result)
    await emit_attention(
        db,
        run,
        stage_run,
        {
            "consultation_id": str(consultation_id),
            "kind": consultation.kind,
            "reason": "apply_failed",
            "code": code,
        },
    )


async def _open_blocking(db, app_state, stage_run) -> tuple[list, bool]:
    """(blocking findings of the latest review, whether the review could not be read)."""
    try:
        review = await latest_review(db, app_state, stage_run)
    except ReviewUnreadable:
        return [], True
    return [f for f in review.findings if f.severity == "blocking"] if review else [], False


async def _fallback_accept(db, app_state, stage_run, reason) -> tuple[PIDecision, list[str]]:
    """Accept what the engine published, minus the items the review blocks. Every open blocking
    finding travels as a known risk in the handoff; the first line names why the fallback ran."""
    findings, unreadable = await _open_blocking(db, app_state, stage_run)
    blocked = {item for f in findings if (item := hypothesis_id(f.anchor.locator))}
    offered = stage_run.config_snapshot.get("selection")
    selection = {}
    if offered:
        valid = list(offered["valid_ids"])
        selection = {offered["key"]: [i for i in valid if i not in blocked] or valid}
    handoff = [f"Auto fallback accepted this stage: {reason}"]
    handoff += [
        f"{f.finding_id}: {f.issue[:300]} - known risk, handed over by the auto fallback"
        for f in findings
    ]
    if unreadable:
        handoff.append(
            "The review findings could not be read - known risk, handed over by the auto fallback"
        )
    return PIDecision(action="accept", selection=selection), handoff


async def _fallback_result(
    db, app_state, consultation, stage_run, reason, original
) -> ConsultationResult | None:
    """The deterministic decision for a consultation that cannot be used. None: the stage failed
    too often, so the run ends with its failure."""
    kind = consultation.kind
    handoff: list[str] = []
    if kind == "failure":
        if await failed_stage_runs(db, stage_run) > AUTO_FAILURE_RERUNS:
            return None
        decision = PIDecision(action="rerun")
    elif kind == "stage_outcome":
        decision, handoff = await _fallback_accept(db, app_state, stage_run, reason)
    else:  # close: nothing to apply
        decision = PIDecision(action="report")
    rationale = f"auto fallback: {reason}"
    if original is None:
        return ConsultationResult(
            consultation_id=str(consultation.id),
            status="decided",
            decision=decision,
            rationale=rationale,
            handoff=handoff,
        )
    # Keep what the PI said; only the decision and the handoff are the fallback's.
    return original.model_copy(
        update={
            "decision": decision,
            "rationale": f"{rationale}. The PI had decided: {original.rationale}".strip(),
            "handoff": [*handoff, *original.handoff],
        }
    )


async def _settle_by_fallback(
    db, app_state, run, consultation, stage_run, original, reason
) -> None:
    """Auto mode: a PI result that hands over, or none at all. A bounded rule decides, the event
    log and the notebook say so, and the run goes on. The consultation is `decided`."""
    kind = consultation.kind
    stage_key = stage_run.stage_key if stage_run else None
    if kind == "charter":
        await skip_charter(db, app_state, run, consultation, why=reason)
        consultation.status, consultation.resolved_at = "applied", datetime.now(UTC)
        return
    result = await _fallback_result(db, app_state, consultation, stage_run, reason, original)
    if result is None:
        end_failed_run(db, run, stage_run, await failed_stage_runs(db, stage_run))
        consultation.status, consultation.resolved_at = "applied", datetime.now(UTC)
        return
    add_note(
        db,
        run,
        "observation",
        f"Auto fallback at {kind}: {reason}",
        "pi",
        consultation_id=consultation.id,
        stage_key=stage_key,
    )
    info_attention(
        db,
        run,
        stage_run,
        {
            "consultation_id": str(consultation.id),
            "kind": kind,
            "reason": "auto_fallback",
            "code": original.escalate.reason_code.value if original and original.escalate else None,
            "detail": reason[:500],
        },
    )
    if kind == "close":
        consultation.result = _dump(result)
        consultation.status, consultation.resolved_at = "applied", datetime.now(UTC)
        return
    await _apply_and_finish(
        db,
        app_state,
        run,
        consultation,
        stage_run,
        result,
        actor="system",
        reason=f"auto fallback: {reason}",
        fallback=True,
    )


async def fallback_after_pi_failure(db, app_state, run, consultation, stage_run) -> None:
    """Auto mode: the PI failed on this consultation again, so the fallback decides."""
    if not await is_current(db, run, consultation, stage_run):
        return
    failure = consultation.failure or {}
    consultation.status, consultation.resolved_at = "decided", None
    await _settle_by_fallback(
        db,
        app_state,
        run,
        consultation,
        stage_run,
        None,
        f"the PI could not answer ({failure.get('code') or 'failed'})",
    )


async def _store(db, run, consultation, result):
    """The result and its tokens, kept even when the answer comes too late to act on."""
    consultation.result = _dump(result)
    consultation.decided_at = datetime.now(UTC)
    consultation.tokens_used = result_tokens(result)
    await record_consultation_usage(db, run, consultation.id, await result_usage_parts(db, result))
    await recompute_run_tokens(db, run)


async def _record(db, run, consultation, stage_run, result):
    """Notebook and timeline event: written once, when the result is still wanted."""
    stage_key = stage_run.stage_key if stage_run else None
    for draft in result.notebook:
        note = add_note(
            db,
            run,
            draft.kind,
            draft.text,
            "pi",
            consultation_id=consultation.id,
            stage_key=stage_key,
        )
        await record_pi_note(db, run, note, validate=True)
    if result.brief:
        add_note(
            db,
            run,
            "brief",
            result.brief,
            "pi",
            consultation_id=consultation.id,
            stage_key=stage_key,
        )
    decision = result.decision
    if decision.action != "report":
        target = f" to {decision.target_stage_key}" if decision.target_stage_key else ""
        add_note(
            db,
            run,
            "decision",
            f"{decision.action}{target}: {result.rationale or result.brief or 'no rationale'}",
            "pi",
            consultation_id=consultation.id,
            stage_key=stage_key,
        )
    append_run_event(
        db,
        run,
        stage_run,
        "pi.decision",
        {
            "consultation_id": str(consultation.id),
            "kind": consultation.kind,
            "action": decision.action,
            "confidence": result.confidence,
        },
        actor="pi",
        event_class="activity",
        summary=result.brief or None,
    )


def _close_open_questions(db, run, consultation, result: ConsultationResult) -> ConsultationResult:
    """Keep a charter's `open_questions` only where the researcher can still answer them: light
    mode, first round. In auto the PI asks nothing: each question becomes an
    assumption ("Unasked: ..."). In the second round the charter is final: its questions are
    dropped. A run event records the questions in both cases."""
    decision = result.decision
    if consultation.kind != "charter" or decision is None or decision.charter is None:
        return result
    charter = decision.charter
    if not charter.open_questions:
        return result
    if run_mode(run) == "auto":
        reason = "auto_never_asks"
        charter = charter.model_copy(
            update={
                "open_questions": [],
                "assumptions": [
                    *charter.assumptions,
                    *(f"Unasked: {q}" for q in charter.open_questions),
                ],
            }
        )
    elif load_case(run).clarifications:
        reason = "clarification_round_used"
        charter = charter.model_copy(update={"open_questions": []})
    else:
        return result
    append_run_event(
        db,
        run,
        None,
        "pi.charter_questions_dropped",
        {
            "consultation_id": str(consultation.id),
            "reason": reason,
            "questions": decision.charter.open_questions,
        },
        actor="pi",
    )
    return result.model_copy(update={"decision": decision.model_copy(update={"charter": charter})})


async def handle_result(db, app_state, consultation_id: UUID, result: ConsultationResult) -> bool:
    """Process a PI callback. Returns False when this result was already processed."""
    consultation = await db.get(PiConsultation, consultation_id)
    if consultation is None:
        raise APIError(404, "NOT_FOUND", "Consultation was not found")
    run_id, stage_run_id = consultation.research_run_id, consultation.stage_run_id
    project_id = (await db.get(ResearchRun, run_id)).project_id
    await lock_project_scope(db, project_id)
    run = await _relock(db, ResearchRun, run_id)
    consultation = await _relock(db, PiConsultation, consultation_id)
    if consultation.result is not None:
        return False
    stage_run = (
        await db.get(StageRun, stage_run_id, populate_existing=True) if stage_run_id else None
    )
    result = _close_open_questions(db, run, consultation, result)
    await _store(db, run, consultation, result)
    if result.status == "failed":
        if consultation.status in {"queued", "sent"}:
            await fail_consultation(
                db, consultation, "pi_failed", result.failure.message[:500], app_state=app_state
            )
        return True
    if consultation.status not in {"queued", "sent"}:
        # Overridden, stale or failed while the PI was thinking: kept for the record only.
        return True
    consultation.status = "decided"
    if not await is_current(db, run, consultation, stage_run):
        consultation.status, consultation.resolved_at = "stale", datetime.now(UTC)
        return True
    await _record(db, run, consultation, stage_run, result)
    guard = await check_decision(db, app_state, consultation, stage_run, result)
    if guard is not None:
        result = result.model_copy(update={"escalate": guard})
    stops = result.escalate is not None and escalation_stops(
        run_mode(run), result.escalate.reason_code.value
    )
    if result.escalate is not None and not stops:
        add_note(
            db,
            run,
            "observation",
            f"The PI decided despite {result.escalate.reason_code.value}: "
            f"{result.escalate.message}",
            "pi",
            consultation_id=consultation.id,
            stage_key=stage_run.stage_key if stage_run else None,
        )
    if consultation.kind == "close":
        if result.report is not None and stage_run is not None:
            await store_report(db, app_state, run, stage_run, result.report)
        consultation.status, consultation.resolved_at = "applied", datetime.now(UTC)
        return True
    auto = run_mode(run) == "auto"
    if consultation.authority != "pi" or (not auto and stops):
        _hand_over(db, run, consultation, stage_run, result)
        if advises(consultation) and stage_run is not None:
            # The PI advises the researcher's accept; nothing waits for it.
            proposes = result.escalate is None and result.decision.action in (
                "send_back",
                "explore",
            )
            body = (
                proposal_words(
                    await run_language(db, run), result, await locked_by_researcher(db, run)
                )
                if proposes
                else result.brief or result.rationale
            )
            set_advice(
                stage_run,
                "ready",
                text=f"Advice from the PI: {body}" if body else None,
                consultation_id=consultation.id,
                action=result.decision.action if result.escalate is None else None,
            )
        if consultation.authority == "pi":
            await emit_attention(
                db,
                run,
                stage_run,
                {
                    "consultation_id": str(consultation.id),
                    "kind": consultation.kind,
                    "reason": "escalation",
                    "code": result.escalate.reason_code.value if result.escalate else None,
                },
            )
        return True
    if stops:
        escalation = result.escalate
        await _settle_by_fallback(
            db,
            app_state,
            run,
            consultation,
            stage_run,
            result,
            f"{escalation.reason_code.value}: {escalation.message}",
        )
        return True
    await _apply_and_finish(
        db,
        app_state,
        run,
        consultation,
        stage_run,
        result,
        actor="pi",
        reason=result.rationale or None,
        fallback=False,
    )
    return True


async def _apply_and_finish(
    db, app_state, run, consultation, stage_run, result, *, actor, reason, fallback
) -> None:
    """Apply the decision of `result` and mark the consultation applied."""
    run_id, consultation_id = run.id, consultation.id
    stage_run_id = stage_run.id if stage_run else None
    # Keep what is recorded before a function that commits halfway can fail.
    consultation.result = _dump(result)
    await db.commit()
    run = await _relock(db, ResearchRun, run_id)
    consultation = await _relock(db, PiConsultation, consultation_id)
    if stage_run_id:
        stage_run = await _relock(db, StageRun, stage_run_id)
    if consultation.status != "decided":
        return  # The researcher decided in the window.
    if not await is_current(db, run, consultation, stage_run):
        consultation.status, consultation.resolved_at = "stale", datetime.now(UTC)
        return
    try:
        decision_id = await apply_decision(
            db,
            app_state,
            run,
            consultation,
            stage_run,
            result,
            actor=actor,
            user_id=None,
            reason=reason,
        )
    except APIError as exc:
        await _failed_to_apply(
            db,
            app_state,
            run_id,
            consultation_id,
            stage_run_id,
            exc.code,
            exc.message,
            fallback=fallback,
        )
        return
    except Exception as exc:  # noqa: BLE001 - engine errors must not strand a decided row
        message = f"{type(exc).__name__}: {exc}"[:500]
        await _failed_to_apply(
            db,
            app_state,
            run_id,
            consultation_id,
            stage_run_id,
            "apply_failed",
            message,
            fallback=fallback,
        )
        return
    consultation = await _relock(db, PiConsultation, consultation_id)
    consultation.status, consultation.resolved_at = "applied", datetime.now(UTC)
    consultation.applied_decision_id = decision_id


def _questions_of(consultation, result) -> list[str]:
    """The open questions of a charter the PI recommended; none for any other result."""
    decision = result.decision
    if consultation.kind != "charter" or decision is None or decision.charter is None:
        return []
    return decision.charter.open_questions


async def _answer_and_ask_again(
    db, app_state, run, consultation, questions: list[str], answers: list[Clarification]
) -> None:
    """The researcher answered the PI's open questions: store the answers in the case. No
    charter is requested again."""
    unknown = [a.question for a in answers if a.question not in questions]
    if unknown:
        raise APIError(
            422,
            "CLARIFICATION_UNKNOWN_QUESTION",
            f"The PI did not ask this question: {unknown[0]}",
        )
    if len({a.question for a in answers}) != len(answers):
        raise APIError(422, "CLARIFICATION_DUPLICATE", "Answer each question only once")
    add_clarifications(run, answers)
    answered = {a.question for a in answers}
    consultation.status, consultation.resolved_at = "endorsed", datetime.now(UTC)
    await db.flush()
    unanswered = [q for q in questions if q not in answered]
    append_run_event(
        db,
        run,
        None,
        "pi.charter_questions_answered",
        {
            "consultation_id": str(consultation.id),
            "answered": len(answers),
            "unanswered": unanswered,
            "version": run.research_case["version"],
        },
        actor="user",
    )
    add_note(
        db,
        run,
        "decision",
        f"The researcher answered {len(answers)} of the PI's {len(questions)} open questions; "
        "the PI writes the charter again with the answers.",
        "user",
        consultation_id=consultation.id,
    )


async def endorse(
    db,
    app_state,
    consultation_id: UUID,
    *,
    user_id,
    project_id,
    reason=None,
    answers: list[Clarification] | None = None,
):
    """Use the PI's recommendation. With `answers` to the charter's open questions, the answers
    go into the case and the PI is asked for the charter once more instead (the one round)."""
    consultation = await _consultation(db, consultation_id, project_id)
    run_id, stage_run_id = consultation.research_run_id, consultation.stage_run_id
    run = await _relock(db, ResearchRun, run_id)
    consultation = await _relock(db, PiConsultation, consultation_id)
    if consultation.status != "awaiting_researcher" or not consultation.result:
        raise APIError(409, "CONSULTATION_NOT_AWAITING", "The PI has no recommendation to use")
    result = ConsultationResult.model_validate(consultation.result)
    if result.decision is None or result.decision.action == "report":
        raise APIError(409, "CONSULTATION_NOT_ACTIONABLE", "This PI result has no action to use")
    stage_run = await _relock(db, StageRun, stage_run_id) if stage_run_id else None
    if not await is_current(db, run, consultation, stage_run):
        consultation.status, consultation.resolved_at = "stale", datetime.now(UTC)
        await db.commit()
        raise APIError(409, "CONSULTATION_STALE", "The situation changed after the PI answered")
    questions = _questions_of(consultation, result)
    if answers:
        if not questions:
            raise APIError(
                422, "CLARIFICATION_NOT_ASKED", "The PI has no open questions to answer here"
            )
        await _answer_and_ask_again(db, app_state, run, consultation, questions, answers)
        return consultation
    if questions:
        append_run_event(
            db,
            run,
            None,
            "pi.charter_questions_unanswered",
            {"consultation_id": str(consultation.id), "questions": questions},
            actor="user",
        )
    # Set before applying: the next stage start reads the hand-off of endorsed consultations.
    consultation.status, consultation.resolved_at = "endorsed", datetime.now(UTC)
    await db.flush()
    try:
        decision_id = await apply_decision(
            db,
            app_state,
            run,
            consultation,
            stage_run,
            result,
            actor="user",
            user_id=user_id,
            reason=reason,
        )
    except Exception:
        consultation.status, consultation.resolved_at = "awaiting_researcher", None
        raise
    consultation = await _relock(db, PiConsultation, consultation_id)
    consultation.applied_decision_id = decision_id
    if reason:
        add_note(
            db,
            run,
            "decision",
            f"The researcher took the PI's action {result.decision.action}. Its note is advice and "
            f"changes no object of the run. {reason}",
            "user",
            consultation_id=consultation_id,
            stage_key=stage_run.stage_key if stage_run else None,
        )
    return consultation


def _stuck(consultation) -> bool:
    """Sent (or queued) long ago with no result: the PI is not going to answer."""
    since = consultation.sent_at if consultation.status == "sent" else consultation.created_at
    if consultation.status not in {"sent", "queued"} or consultation.result or since is None:
        return False
    if since.tzinfo is None:
        since = since.replace(tzinfo=UTC)
    return datetime.now(UTC) - since > STUCK_AFTER


async def retry(db, app_state, consultation_id: UUID, *, project_id):
    """Ask again after a failed or stale consultation: a new consultation with a new id."""
    consultation = await _consultation(db, consultation_id, project_id)
    run = await _relock(db, ResearchRun, consultation.research_run_id)
    consultation = await _relock(db, PiConsultation, consultation_id)
    stuck = _stuck(consultation)
    if consultation.status not in {"failed", "stale"} and not stuck:
        raise APIError(409, "CONSULTATION_NOT_RETRYABLE", "Only a failed or stale consultation")
    stage_run = (
        await _relock(db, StageRun, consultation.stage_run_id)
        if consultation.stage_run_id
        else None
    )
    if not await is_current(db, run, consultation, stage_run):
        raise APIError(409, "CONSULTATION_STALE", "The situation changed; there is nothing to ask")
    if stuck:
        consultation.status, consultation.resolved_at = "failed", datetime.now(UTC)
        consultation.failure = {"code": "pi_timeout", "message": "The PI did not answer in time"}
        await db.flush()
    asked = await request_consultation(db, app_state, run, consultation.kind, stage_run=stage_run)
    if asked is None:
        raise APIError(
            409,
            "CONSULTATION_NOT_RETRYABLE",
            "The stage failed too many times; the run ends with its failure report",
        )
    return asked


async def put_charter(db, app_state, run, charter: Charter, *, reason=None):
    if run.charter_status == "none":
        raise APIError(409, "PI_NOT_ACTIVE", "This run has no PI charter")
    if not run_active(run):
        raise APIError(409, "RUN_FINISHED", "This run has already finished")
    if run.research_case["status"] == "settled":
        raise APIError(409, "CASE_SETTLED", SETTLED_MESSAGE)
    if run.research_case["problem"] is None:
        raise APIError(
            409,
            "CHARTER_WAITS_FOR_PROBLEM",
            "The charter reads the chosen research question, and the dataset stage has not "
            "chosen it yet. Accept the dataset stage first.",
        )
    if error := posture_error(load_case(run).intent, charter):
        raise APIError(422, "CHARTER_POSTURE_INVALID", error)
    await mark_overridden(
        db, app_state, run, kinds=("charter",), what="wrote the charter", reason=reason
    )
    await settle_charter(db, app_state, run, charter, author="researcher", reason=reason)


async def _consultation(db, consultation_id, project_id) -> PiConsultation:
    consultation = await db.get(PiConsultation, consultation_id)
    run = await db.get(ResearchRun, consultation.research_run_id) if consultation else None
    if run is None or run.project_id != project_id:
        raise APIError(404, "NOT_FOUND", "Consultation was not found")
    await lock_project_scope(db, project_id)
    return consultation
