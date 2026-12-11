"""Final independent review policy for DSW and HWS Runs."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Literal

from logos_agent import Refused, Result, ToolSpec, tool
from logos_data.review import split_review_work
from sqlalchemy import select

from management.core.errors import APIError
from management.workspace import runs
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import Actor, append_record, study_reads, study_writes

STARTED = "final_review.started"
ENDED = "final_review.ended"
REVIEW_TIMEOUT_SECONDS = 900


def managed(run: runs.Run | None) -> bool:
    return bool(run and (run.data.get("plan") or {}).get("final_handoff"))


async def _events(db, workspace_id, run):
    rows = await db.scalars(
        select(StudyRecord)
        .where(
            StudyRecord.workspace_id == workspace_id,
            StudyRecord.seq > run.start_seq,
            StudyRecord.kind.in_((STARTED, ENDED)),
        )
        .order_by(StudyRecord.seq)
    )
    return [row for row in rows if row.payload.get("run_id") == run.id]


def _rounds_used(events):
    return sum(row.kind == ENDED and row.payload.get("state") == "done" for row in events)


def _active_attempt(events):
    if not events or events[-1].kind != STARTED:
        return None
    last = events[-1]
    started = (
        last.created_at.replace(tzinfo=UTC) if last.created_at.tzinfo is None else last.created_at
    )
    lease = timedelta(seconds=REVIEW_TIMEOUT_SECONDS + 60)
    return last if datetime.now(UTC) - started < lease else None


async def rounds_available(app_state, db, workspace_id):
    run = await runs.open_run(db, workspace_id)
    if not managed(run):
        return True
    events = await _events(db, workspace_id, run)
    return (
        _active_attempt(events) is None
        and _rounds_used(events) < app_state.settings.workspace_final_review_max_rounds
    )


async def review(app_state, workspace_id, user_id, perform):
    async with study_writes(app_state, workspace_id) as db:
        await db.get(Workspace, workspace_id, with_for_update=True)
        run = await runs.open_run(db, workspace_id)
        if managed(run):
            events = await _events(db, workspace_id, run)
            if _active_attempt(events):
                raise APIError(409, "REVIEW_RUNNING", "The final review is already running")
            if _rounds_used(events) >= app_state.settings.workspace_final_review_max_rounds:
                raise APIError(
                    409,
                    "REVIEW_LIMIT",
                    "Review limit reached. Recheck findings and record repairs.",
                )
            attempt = await append_record(
                db,
                workspace_id,
                kind=STARTED,
                payload={"run_id": run.id},
                actor_kind="user",
                actor_user_id=user_id,
            )
    if not managed(run):
        return await perform()
    state = "failed"
    try:
        async with asyncio.timeout(REVIEW_TIMEOUT_SECONDS):
            result = await perform()
        state = result["state"]
        return result
    except TimeoutError as error:
        raise APIError(
            504, "REVIEW_TIMED_OUT", "The independent review timed out. Retry it."
        ) from error
    finally:
        async with study_writes(app_state, workspace_id) as db:
            await db.get(Workspace, workspace_id, with_for_update=True)
            events = await _events(db, workspace_id, run)
            if events and events[-1].id == attempt.id:
                await append_record(
                    db,
                    workspace_id,
                    kind=ENDED,
                    payload={"run_id": run.id, "state": state, "attempt_id": str(attempt.id)},
                    actor_kind="user",
                    actor_user_id=user_id,
                )


async def require_review(db, workspace, run):
    events = await _events(db, workspace.id, run)
    if _active_attempt(events):
        raise APIError(409, "REVIEW_RUNNING", "Wait for the final review to finish")
    if not any(row.kind == ENDED and row.payload.get("state") == "done" for row in events):
        raise APIError(
            409, "REVIEW_REQUIRED", "Complete an independent final review before handing off"
        )


def require_clear(findings: list[dict]) -> None:
    work = split_review_work(findings)
    if work["pending_rechecks"]:
        raise APIError(
            409,
            "REVIEW_RECHECK_REQUIRED",
            "Recheck the Critic's proposed blockers against evidence",
        )
    if work["open_blockers"]:
        raise APIError(409, "REVIEW_BLOCKED", "Resolve the confirmed blockers before finishing")


async def require_legacy_run(db, workspace):
    if managed(await runs.open_run(db, workspace.id)):
        raise APIError(409, "USE_RUN_FINISH", "Complete this Run to publish its handoff")


def toolkit(context) -> list[ToolSpec]:
    from logos_question import phases

    from management.workspace.data import critic
    from management.workspace.question import critic as question_critic
    from management.workspace.question import store

    app_state, workspace_id, user_id = context.app_state, context.workspace_id, context.user_id
    actor = Actor("agent", user_id, f"{context.role}:{context.model}")

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Run the independent final review",
    )
    async def run_final_review() -> Result:
        """Request the independent Critic after the final work is ready for review."""
        async with study_reads(app_state, workspace_id) as db:
            workspace = await db.get(Workspace, workspace_id)
        try:
            if workspace.kind == "data":
                if critic.critics_of(app_state).running(workspace_id):
                    return Result({"state": "running"}, words=["running"])
                found = await critic.critique(app_state, workspace_id, user_id)
            else:
                found = await question_critic.critique(app_state, workspace, user_id)
        except APIError as error:
            raise Refused(str(error)) from error
        return Result({"state": found["state"]}, words=[found["state"]])

    @tool(
        reads_outcome=False, changes_data=False, decision=False, title="Read final Critic feedback"
    )
    async def read_review_feedback() -> Result:
        """Read the independent critique before the handoff and investigate proposed blockers."""
        async with study_reads(app_state, workspace_id) as db:
            workspace = await db.get(Workspace, workspace_id)
            if workspace.kind == "data":
                found = await critic.latest(db, workspace)
                report = (
                    None
                    if found is None
                    else {
                        "review_id": found["object_id"],
                        "version": found["version"],
                        "findings": found["critique"].get("disagreements", []),
                    }
                )
            else:
                record = await store.load(db, workspace)
                found = phases.critique_of(record)
                answers = phases.resolutions(record, found) if found else {}
                report = (
                    None
                    if found is None
                    else {
                        "review_id": found.id,
                        "version": 1,
                        "findings": [
                            {
                                **item.model_dump(),
                                "answer": answers[index].model_dump() if index in answers else None,
                            }
                            for index, item in enumerate(found.objections)
                        ],
                    }
                )
        return Result(report)

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Record evidence from a finding recheck",
    )
    async def record_finding_recheck(
        review_id: str,
        version: int,
        index: int,
        verdict: Literal["confirmed", "dismissed", "fixed"],
        evidence: list[str],
        reason: str,
    ) -> Result:
        """Record an independent recheck, citing source, check or analysis IDs actually inspected.

        After a repair, cite the checked result and record the finding as fixed. Dismiss incorrect
        feedback with contrary evidence.
        This tool records evidence and does not apply changes to data or to a research question.
        """
        if not evidence or not reason.strip():
            raise Refused("Cite evidence from the recheck and explain what it shows")
        async with study_reads(app_state, workspace_id) as db:
            workspace = await db.get(Workspace, workspace_id)
        try:
            if workspace.kind == "data":
                rows = await critic._runs(app_state, workspace_id)
                checked = await critic._work_on(
                    context,
                    actor,
                    lambda record: critic._evidence(
                        record, rows, evidence, ("assistant", "library")
                    ),
                )
                if not checked:
                    raise Refused(
                        "Cite findings or analyses from the assistant or the check library"
                    )
                await critic.resolve(
                    app_state,
                    workspace,
                    user_id,
                    index,
                    {"confirmed": "critic", "dismissed": "assistant", "fixed": "fixed"}[verdict],
                    reason,
                    evidence=evidence,
                    expected=(review_id, version),
                )
            else:
                async with study_writes(app_state, workspace_id) as db:
                    record = await store.load(db, workspace)
                    found = phases.critique_of(record)
                    if found is None or found.id != review_id or found.state != "done":
                        raise Refused(
                            "Read the current completed review before recording a recheck"
                        )
                    if (
                        set(evidence) - {item.id for item in record.items()}
                        or review_id in evidence
                    ):
                        raise Refused("Cite research record items other than the Critic report")
                    phases.resolve(
                        record,
                        objection=index,
                        outcome="disagree" if verdict == "dismissed" else verdict,
                        why=reason,
                        by=actor.label,
                        evidence=evidence,
                    )
                    await store.flush(db, workspace, record, actor)
        except (APIError, ValueError) as error:
            raise Refused(str(error)) from error
        return Result({"index": index, "verdict": verdict}, words=[verdict])

    return [run_final_review, read_review_feedback, record_finding_recheck]
