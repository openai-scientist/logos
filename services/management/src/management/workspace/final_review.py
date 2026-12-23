"""The independent review every Run of a kind whose review gates its completion ends with
(``WorkspaceKind.review_gates_completion``), before it hands on: code starts it in the background
when the Workspace enters the phase it reviews (each kind's ``entered``), so it is ready, or
nearly, when the agent reaches the end. A Run has a budget of rounds
(``workspace_final_review_max_rounds``); a round after the first reads work that changed since the
last one, so a review never runs twice on the same state, and a repair the budget no longer covers
is recorded with its evidence instead. Only the open blockers of
the purpose stop the completion; every other finding stays on the record as a limitation. Outside
a Run (a researcher's own action) it runs once, without the round policy."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Literal
from uuid import UUID

from logos_agent import Refused, Result, ToolSpec, tool
from logos_data.review import split_review_work
from pydantic import BaseModel
from sqlalchemy import select

from management.core.errors import APIError
from management.workspace import runs
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import Actor, append_record, study_reads, study_writes

STARTED = "final_review.started"
ENDED = "final_review.ended"
REVIEW_TIMEOUT_SECONDS = 900
#: how a review may end and let the Run complete: ``not_independent`` (no critic model, or the
#: assistant's own) is carried to the handoff as a limitation
REVIEWED = ("done", "not_independent")
#: what an automatic start meets without fault: a review already running, or the Run's round spent
_SKIPPED = frozenset({"REVIEW_RUNNING", "REVIEW_LIMIT", "REVIEW_UNCHANGED"})

logger = logging.getLogger("management.workspace.final_review")


@dataclass
class Background:
    """The reviews code started in this process, by Workspace: one at a time, awaited by the
    agent's review tools instead of refused while it runs."""

    tasks: dict[UUID, asyncio.Task] = field(default_factory=dict)

    def running(self, workspace_id: UUID) -> bool:
        return workspace_id in self.tasks

    def start(self, workspace_id: UUID, perform: Callable[[], Awaitable[Any]]) -> bool:
        """Start ``perform`` (a kind's review, its round policy included); False when one runs."""
        if self.running(workspace_id):
            return False

        async def go() -> None:
            try:
                await perform()
            except APIError as error:
                if error.code not in _SKIPPED:
                    logger.warning("final review did not run: %s", error.code)

        task = asyncio.create_task(go())
        self.tasks[workspace_id] = task

        def done(t: asyncio.Task) -> None:
            self.tasks.pop(workspace_id, None)
            if not t.cancelled() and t.exception() is not None:
                logger.warning("final review failed: %s", type(t.exception()).__name__)

        task.add_done_callback(done)
        return True

    async def wait(self, workspace_id: UUID) -> None:
        """Until the review running for ``workspace_id`` ends (its own timeout bounds it)."""
        task = self.tasks.get(workspace_id)
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)

    async def settle(self) -> None:
        while self.tasks:
            await asyncio.gather(*list(self.tasks.values()), return_exceptions=True)


def background_of(app_state) -> Background:
    found = getattr(app_state, "workspace_final_reviews", None)
    if found is None:
        found = app_state.workspace_final_reviews = Background()
    return found


async def _events(db, workspace_id, run):
    rows = await db.scalars(
        select(StudyRecord)
        .where(
            StudyRecord.workspace_id == workspace_id,
            StudyRecord.seq > run.start_seq,
            StudyRecord.run_id == run.id,
            StudyRecord.kind.in_((STARTED, ENDED)),
        )
        .order_by(StudyRecord.seq)
    )
    return [row for row in rows if row.payload.get("run_id") == run.id]


def _rounds_used(events):
    """Every round that ended counts against the budget, one that failed too: a critic failing
    again and again is not run without end."""
    return sum(row.kind == ENDED for row in events)


def _active_attempt(events):
    if not events or events[-1].kind != STARTED:
        return None
    last = events[-1]
    started = (
        last.created_at.replace(tzinfo=UTC) if last.created_at.tzinfo is None else last.created_at
    )
    lease = timedelta(seconds=REVIEW_TIMEOUT_SECONDS + 60)
    return last if datetime.now(UTC) - started < lease else None


async def _governed(db, workspace_id) -> runs.Run | None:
    """The open Run whose completion the review gates; None outside a Run, or for a kind that
    gates its review in a phase of its own."""
    from management.workspace import kinds

    workspace = await db.get(Workspace, workspace_id)
    if workspace is None or not kinds.kind_of(workspace.kind).review_gates_completion:
        return None
    return await runs.open_run(db, workspace_id)


async def rounds_of(app_state, db, workspace_id) -> dict[str, int] | None:
    """The review rounds the open Run has used and may use; None outside a governed Run."""
    run = await _governed(db, workspace_id)
    if run is None:
        return None
    events = await _events(db, workspace_id, run)
    return {
        "used": _rounds_used(events),
        "max": app_state.settings.workspace_final_review_max_rounds,
    }


async def rounds_available(app_state, db, workspace_id):
    run = await _governed(db, workspace_id)
    if run is None:
        return True
    events = await _events(db, workspace_id, run)
    return (
        _active_attempt(events) is None
        and _rounds_used(events) < app_state.settings.workspace_final_review_max_rounds
    )


async def review(app_state, workspace_id, user_id, perform, *, changed: bool = True):
    """Run ``perform`` as a review round of the open Run, within its budget of rounds.
    ``changed``: the work changed since the last review; a round after the first needs it."""
    async with study_writes(app_state, workspace_id) as db:
        await db.get(Workspace, workspace_id, with_for_update=True)
        run = await _governed(db, workspace_id)
        if run is not None:
            events = await _events(db, workspace_id, run)
            if _active_attempt(events):
                raise APIError(409, "REVIEW_RUNNING", "The final review is already running")
            used, budget = (
                _rounds_used(events),
                app_state.settings.workspace_final_review_max_rounds,
            )
            if used >= budget:
                raise APIError(
                    409,
                    "REVIEW_LIMIT",
                    f"The {budget} review rounds of this Run are spent. {STALE_NEXT}",
                )
            if used and not changed:
                raise APIError(
                    409,
                    "REVIEW_UNCHANGED",
                    "Nothing changed since the last review: repair what it found first, then "
                    f"ask for another round. {STALE_NEXT}",
                )
            attempt = await append_record(
                db,
                workspace_id,
                kind=STARTED,
                payload={"run_id": run.id},
                actor_kind="user",
                actor_user_id=user_id,
            )
    if run is None:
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


async def require_review(db, workspace, run, *, missing_message: str | None = None):
    events = await _events(db, workspace.id, run)
    if _active_attempt(events):
        raise APIError(409, "REVIEW_RUNNING", "Wait for the final review to finish")
    if not any(row.kind == ENDED and row.payload.get("state") in REVIEWED for row in events):
        raise APIError(
            409,
            "REVIEW_REQUIRED",
            missing_message or "Complete an independent final review before handing off",
        )


#: what is left to do when the work changed after the review, and whose part each is
STALE_NEXT = (
    "Record each finding you repaired as fixed with record_finding_recheck, citing the evidence "
    "you checked; the person then completes the Run with a restatement of the repairs."
)


def require_repairs(stale: bool, restatement: str | None, verified: bool) -> None:
    """Refuse to complete a Run whose work changed after its review unless a finding is
    rechecked as fixed with evidence (the agent's part) and the person restates the repairs."""
    missing = [
        *([] if verified else ["a finding rechecked as fixed, with its evidence"]),
        *([] if (restatement or "").strip() else ["the restatement of the repairs"]),
    ]
    if stale and missing:
        raise APIError(
            409,
            "REPAIRS_REQUIRED",
            f"The work changed after the review; missing: {'; '.join(missing)}. {STALE_NEXT}",
        )


#: what follows a finding of a study confirmed with nothing missing to repair it
TO_REPAIR = (
    "Confirmed and still to repair: repair it here and record it as fixed, or record it again "
    "with ``needs`` if the repair takes new rows or something only a person holds."
)
#: the way on from a confirmed blocker, and whose part each step is
BLOCKED_NEXT = (
    "Repair each one, then record it as fixed with record_finding_recheck, citing the evidence "
    "you checked. What only the person can change, such as a choice or a fact they hold, ask "
    "them with ask_researcher; another run of the review does not clear a finding."
)


def _listed(findings: list[dict]) -> str:
    """Each finding by its number, in its words and with what clears it."""
    return "; ".join(
        f"#{f['index']} {f['text'][:240]}"
        + (f" (clears when: {f['clear_when'][:160]})" if f.get("clear_when") else "")
        for f in findings
    )


def require_clear(findings: list[dict]) -> None:
    work = split_review_work(findings)
    if work["pending_rechecks"]:
        raise APIError(
            409,
            "REVIEW_RECHECK_REQUIRED",
            "Recheck these proposed blockers against evidence with record_finding_recheck: "
            + _listed(work["pending_rechecks"]),
        )
    if work["open_blockers"]:
        raise APIError(
            409,
            "REVIEW_BLOCKED",
            f"Confirmed blockers are open: {_listed(work['open_blockers'])}. {BLOCKED_NEXT}",
        )


async def review_report(db, workspace: Workspace) -> dict[str, Any] | None:
    """The latest independent review of a data or question Workspace, as its agent and its tutor
    read it: its id, version, state and findings (each with its answer, for a question); None
    before any review."""
    from logos_question import phases

    from management.workspace.data import critic
    from management.workspace.question import store

    if workspace.kind == "data":
        found = await critic.latest(db, workspace)
        report = (
            None
            if found is None
            else {
                "review_id": found["object_id"],
                "version": found["version"],
                "state": found["state"],
                # each with the number record_finding_recheck takes
                "findings": [
                    {"index": index, **item}
                    for index, item in enumerate(found["critique"].get("disagreements", []))
                ],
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
                "state": phases.critique_state(record),
                "agreement": None
                if found.agreement is None
                else found.agreement.model_dump(mode="json"),
                "findings": [
                    {
                        **item.model_dump(),
                        "answer": answers[index].model_dump() if index in answers else None,
                    }
                    for index, item in enumerate(found.objections)
                ],
                # what only another round can read: no version of it was reviewed
                "new_since_review": phases.beyond_review(record),
            }
        )
    if report is not None and report["state"] == "stale":
        report["next"] = STALE_NEXT
    return report


ONCE = (
    "The independent review of this question ran: record each finding with "
    "record_finding_recheck, citing what you checked; leave what stays open, and what is new "
    "since the review, on the move card with why. Another round is the researcher's to start, "
    "with Re-run critique in the Critique screen: do not ask them whether to review again, and "
    "do not retry this tool; say once that the review waits on Re-run critique."
)


class FindingRecheck(BaseModel):
    """One finding rechecked: as ``record_finding_recheck`` takes it."""

    index: int
    verdict: Literal["confirmed", "dismissed", "fixed"]
    evidence: list[str]
    reason: str
    needs: str = ""


def _reviewed_once(record) -> bool:
    """A question's review is one round by default: one completed review stands."""
    from logos_question import phases

    found = phases.critique_of(record)
    return found is not None and found.state == "done"


def _data_feedback(report: dict[str, Any] | None) -> Result:
    """Only pass critique decisions and references, never replay output or source rows."""
    if report is None:
        return Result({"state": "not run"}, words=["state", "not run"])
    findings = []
    for item in report["findings"]:
        # The independent critic itself runs under CellDisclosure. Keep its prose and
        # evidence IDs, excluding replay payloads and free-form researcher responses.
        finding = {
            key: item[key]
            for key in ("index", "kind", "status", "severity", "text", "clear_when")
            if isinstance(item.get(key), str | int)
        }
        for side in ("critic_evidence", "assistant_evidence"):
            finding[side] = [ref for ref in item.get(side, []) if isinstance(ref, str)]
        finding["decision"] = (item.get("resolved") or {}).get("choice")
        findings.append(json.dumps(finding, ensure_ascii=False))
    data = {
        "review_id": report["review_id"],
        "version": str(report["version"]),
        "state": report["state"],
        "findings": findings,
    }
    if "next" in report:
        data["next"] = STALE_NEXT
    return Result(data, words=[*data, *findings, *(v for v in data.values() if isinstance(v, str))])


def toolkit(context) -> list[ToolSpec]:
    from logos_question import phases, review

    from management.workspace import context as context_engine
    from management.workspace.data import critic
    from management.workspace.exposure import OPEN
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
        """At Verify or Critique, retry an independent review that did not start or failed. The
        Run starts review when it reaches the review phase; if a review is running, wait for it.
        A question's review runs once: after it, record each finding with
        record_finding_recheck, citing what you checked; what stays open, and what you stated
        after it (the report's ``new_since_review``), goes on the move card with why. Another
        round is the researcher's to start, with Re-run critique in the Critique screen; this
        tool refuses it, and asking the researcher whether to review again does not start it."""
        async with study_reads(app_state, workspace_id) as db:
            workspace = await db.get(Workspace, workspace_id)
            reviewed = workspace.kind != "data" and _reviewed_once(await store.load(db, workspace))
        if await _running_review(workspace):
            return Result({"state": "ended"}, words=["ended", "read_review_feedback"])
        if reviewed:
            raise Refused(ONCE)
        try:
            if workspace.kind == "data":
                found = await critic.critique(app_state, workspace_id, user_id)
            else:
                found = await question_critic.critique(app_state, workspace, user_id)
        except APIError as error:
            raise Refused(str(error)) from error
        return Result({"state": found["state"]}, words=[found["state"]])

    async def _running_review(workspace) -> bool:
        """Wait for the review code started in the background; False when none runs."""
        if workspace.kind == "data":
            task = await critic.critics_of(app_state).task_for(app_state, workspace_id)
        else:
            task = background_of(app_state).tasks.get(workspace_id)
        if task is None:
            return False
        await asyncio.gather(task, return_exceptions=True)
        return True

    @tool(
        reads_outcome=False, changes_data=False, decision=False, title="Read final Critic feedback"
    )
    async def read_review_feedback() -> Result:
        """Read the independent review before the handoff and recheck what it proposes. Code
        starts the review when the Workspace reaches its review phase. This waits for a running
        review. If none ran yet, continue the work that precedes the review phase."""
        async with study_reads(app_state, workspace_id) as db:
            workspace = await db.get(Workspace, workspace_id)
        await _running_review(workspace)
        async with study_reads(app_state, workspace_id) as db:
            report = await review_report(db, workspace)
        if workspace.kind == "data" and context.scope != OPEN:
            return _data_feedback(report)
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
        needs: str = "",
        also: list[FindingRecheck] | None = None,
    ) -> Result:
        """Record an independent recheck, citing source, check or analysis IDs actually inspected.
        ``index`` is the finding's ``index`` as read_review_feedback gives it.

        After a repair, cite the checked result and record the finding as fixed. Dismiss incorrect
        feedback with contrary evidence. A finding that is right and that this work can repair (a
        wrong name, a scope too wide, a missing threshold or comparison, a hypothesis no row can
        test) is repaired first and recorded once, as fixed. Record it confirmed only when the
        repair takes what this work does not have, and say what in ``needs`` (which new rows,
        which fact or choice, and who holds it). A finding that asks the data stage for what a
        later stage decides (the split, the models, the metrics, the tuning) is dismissed, citing
        the work that shows the data's own part done; it is not a blocker of this stage.
        ``also``: the other findings of the same review you rechecked, each checked as this one;
        one that does not hold is returned refused with why, the others are recorded.
        This tool records evidence and does not apply changes to data or to a research question.
        """
        if not also:
            done = await _recheck(review_id, version, index, verdict, evidence, reason, needs)
            if context.kind == "data" and context.scope != OPEN:
                data = {key: str(value) for key, value in done.data.items()}
                return Result(data, words=[*data, *data.values()])
            return done
        recorded: list[dict[str, Any]] = []
        refused: dict[int, str] = {}
        first = FindingRecheck(
            index=index, verdict=verdict, evidence=evidence, reason=reason, needs=needs
        )
        for item in [first, *also]:
            try:
                done = await _recheck(
                    review_id, version, item.index, item.verdict, item.evidence, item.reason,
                    item.needs,
                )  # fmt: skip
            except Refused as error:
                refused[item.index] = str(error)
                continue
            recorded.append(done.data)
            # Only advance to the version committed by this call. Concurrent edits
            # must still fail the expected-version check.
            if context.kind == "data":
                version = done.data["version"]
        if context.kind == "data" and context.scope != OPEN:
            saved = [json.dumps(item) for item in recorded]
            rejected = [str(i) for i in refused]
            return Result(
                {"recorded": saved, "refused_indices": rejected, "version": str(version)},
                words=["recorded", "refused_indices", "version", *saved, *rejected, str(version)],
            )
        return Result(
            {"recorded": recorded, **({"refused": refused} if refused else {})},
            words=[*(r["verdict"] for r in recorded), *refused.values()],
        )

    async def _recheck(
        review_id: str,
        version: int,
        index: int,
        verdict: str,
        evidence: list[str],
        reason: str,
        needs: str,
    ) -> Result:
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
                resolved = await critic.resolve(
                    app_state,
                    workspace,
                    user_id,
                    index,
                    {"confirmed": "critic", "dismissed": "assistant", "fixed": "fixed"}[verdict],
                    reason,
                    evidence=evidence,
                    expected=(review_id, version),
                )
                return Result({"index": index, "verdict": verdict, "version": resolved["version"]})
            else:
                # read before the write: the manifest reads the documents
                manifest = await context_engine.assemble(app_state, workspace_id)
                sources = {item.id for item in manifest.items}
                async with study_writes(app_state, workspace_id) as db:
                    record = await store.load(db, workspace)
                    found = phases.critique_of(record)
                    if found is None or found.id != review_id or found.state != "done":
                        raise Refused(
                            "Read the current completed review before recording a recheck"
                        )
                    # what the agent may cite is what it may read: the record's items, the
                    # papers its searches found and every source of its manifest
                    citable = {item.id for item in record.items()} | set(review.found(record))
                    citable |= sources
                    unknown = sorted(set(evidence) - citable)
                    if unknown or review_id in evidence:
                        raise Refused(
                            "Cite what you read other than the Critic report: an item of the "
                            "record, a paper of the searches, or a source of context_index "
                            f"(doc:..., record:..., a pinned input); not found: {unknown}"
                        )
                    subject = (
                        found.objections[index] if 0 <= index < len(found.objections) else None
                    )
                    if (
                        verdict == "fixed"
                        and subject is not None
                        and subject.subject in found.on
                        and subject.by == "critic"
                        and not set(evidence) & phases.made_since(record, found)
                    ):
                        raise Refused(
                            "Nothing cited was made after the review, so nothing shows the "
                            "repair: make it (question_request_correct, "
                            "question_propose_hypothesis with replaces, question_run_code) and "
                            "cite what you made"
                        )
                    phases.resolve(
                        record,
                        needs=needs,
                        objection=index,
                        outcome="disagree" if verdict == "dismissed" else verdict,
                        why=reason,
                        by=actor.label,
                        evidence=evidence,
                    )
                    await store.flush(db, workspace, record, actor)
        except (APIError, ValueError) as error:
            raise Refused(str(error)) from error
        if workspace.kind == "question" and verdict == "confirmed" and not needs.strip():
            return Result({"index": index, "verdict": verdict, "next": TO_REPAIR},
                          words=[verdict, TO_REPAIR])  # fmt: skip
        return Result({"index": index, "verdict": verdict}, words=[verdict])

    return [run_final_review, read_review_feedback, record_finding_recheck]
