"""The independent review every Run of a kind whose review gates its completion ends with
(``WorkspaceKind.review_gates_completion``), before it hands on: code starts it in the background
when the Workspace enters the phase it reviews (each kind's ``entered``), so it is ready, or
nearly, when the agent reaches the end. A Run has a budget of rounds
(``workspace_final_review_max_rounds``); a round after the first reads work that changed since the
last one, so a review never runs twice on the same state, and a repair the budget no longer covers
is recorded with its evidence instead; changed work it no longer covers goes on with no
independent review as a limitation. Outside a Run (a researcher's own action) it runs once,
without the round policy.

Every Workspace's review runs under this module's time limit (``limited``) and ends as ``ran``
says. What stops a handoff is one rule for all (``logos_data.review``)."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Literal
from uuid import UUID

from agents.exceptions import AgentsException
from logos_agent import Refused, Result, Runtime, ToolSpec, tool
from logos_data.review import split_review_work
from pydantic import BaseModel
from sqlalchemy import select

from management.core.errors import APIError
from management.workspace import continuity, kinds, phases, runs
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import Actor, append_record, study_reads, study_writes

STARTED = "final_review.started"
ENDED = "final_review.ended"
REVIEW_TIMEOUT_SECONDS = 900
#: what an automatic start meets without fault: a review already running, or nothing new to read
SKIPPED = frozenset({"REVIEW_RUNNING", "REVIEW_UNCHANGED"})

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

        async def perform_and_log() -> None:
            try:
                await perform()
            except APIError as error:
                if error.code not in SKIPPED:
                    logger.warning("final review did not run: %s", error.code)

        task = asyncio.create_task(perform_and_log())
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
            StudyRecord.kind.in_((STARTED, ENDED)),
        )
        .order_by(StudyRecord.seq)
    )
    return [row for row in rows if row.payload.get("run_id") == run.id]


def _rounds_used(events):
    """Every round that ended counts against the budget, one that failed too: a critic failing
    again and again is not run without end."""
    return len(_ends(events))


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
    workspace = await db.get(Workspace, workspace_id)
    if workspace is None or not kinds.kind_of(workspace.kind).review_gates_completion:
        return None
    return await runs.open_run(db, workspace_id)


async def limited(perform: Callable[[], Awaitable[Any]]) -> Any:
    """``perform``, a review of any Workspace, within the time a review may take."""
    try:
        async with asyncio.timeout(REVIEW_TIMEOUT_SECONDS):
            return await perform()
    except TimeoutError as error:
        raise APIError(
            504, "REVIEW_TIMED_OUT", "The independent review timed out. Retry it."
        ) from error


async def ran(runtime: Runtime, text: str) -> tuple[str, str]:
    """How a run of a reviewer ended, and what it said: a model that calls a tool it does not
    have, or answers out of shape, ends the review ``failed`` on the record, never in an error."""
    try:
        outcome = await runtime.run(text)
    except AgentsException as error:
        return f"an error of the model ({type(error).__name__})", ""
    status = outcome.status if outcome.reason is None else f"{outcome.status}: {outcome.reason}"
    return status, outcome.output or ""


async def review(app_state, workspace_id, user_id, perform, *, changed: bool = True):
    """Run ``perform`` as a review round of the open Run, within its budget of rounds.
    ``changed``: the work changed since the last review; a round after the first needs it.
    ``REVIEW_LIMIT`` tells the kind that no round is left to read the change: it records that."""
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
            if used and not changed:
                raise APIError(
                    409,
                    "REVIEW_UNCHANGED",
                    "Nothing changed since the last review: repair what it found first, then "
                    f"ask for another round. {STALE_NEXT}",
                )
            if used >= budget:
                raise APIError(
                    409, "REVIEW_LIMIT", f"the {budget} review rounds of this Run are spent"
                )
            attempt = await append_record(
                db,
                workspace_id,
                kind=STARTED,
                payload={"run_id": run.id},
                actor_kind="platform",
                actor_user_id=user_id,
            )
    if run is None:
        return await limited(perform)
    state = "failed"
    try:
        result = await limited(perform)
        state = result["state"]
        return result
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
                    actor_kind="platform",
                    actor_user_id=user_id,
                )


def _ends(events) -> list[str]:
    """How each round ended, in order; one a restart of the server cut off read nothing."""
    return [
        row.payload.get("state")
        for row in events
        if row.kind == ENDED and row.payload.get("reason") != continuity.RESTARTED
    ]


async def require_ended(db, workspace, run):
    """No review still runs; whether one is missing, the kind reads from its own record."""
    if _active_attempt(await _events(db, workspace.id, run)):
        raise APIError(409, "REVIEW_RUNNING", "Wait for the final review to finish")


#: what is left to do when the work changed after the review, and whose part each is
STALE_NEXT = (
    "Record each finding you repaired as fixed with record_finding_recheck, citing the evidence "
    "you checked; the person then completes the Run with a restatement of the repairs, or, "
    "after a real change (other rows or columns, another comparison, a stronger claim), another "
    "round reads it (again): say what changed. Clearer words, a narrower claim or a "
    "paper added to answer a finding is a repair, not such a change."
)


#: what follows a finding of a study confirmed with nothing missing to repair it
TO_REPAIR = (
    "Confirmed and still to repair: repair it here and record it as fixed, or record it again "
    "with ``needs`` if the repair takes new rows, the sealed part, a later stage's plan or "
    "something only a person holds; it then travels as a limitation."
)
#: the way on from a confirmed blocker, and whose part each step is
BLOCKED_NEXT = (
    "Repair each one and record it as fixed with record_finding_recheck, or, when the repair "
    "takes what this work does not have (the sealed part, a later stage's plan, a fact or choice "
    "the person holds and may give through ask_researcher, or the person's acceptance of it as a "
    "limitation), record it confirmed again with that in ``needs`` so it travels as a limitation."
)


def _listed(findings: list[dict]) -> str:
    """Each finding by its number, in its words and with what clears it."""
    return "; ".join(
        f"#{f['index']} {f['text'][:240]}"
        + (f" (clears when: {f['clear_when'][:160]})" if f.get("clear_when") else "")
        for f in findings
    )


def require_clear(findings: list[dict], *, review: str = "") -> None:
    """Refuse completion while a blocker of the independent review is not answered on evidence
    (integrity rule: the independent check). ``review`` names the review the rechecks go to."""
    work = split_review_work(findings)
    if work["pending_rechecks"]:
        raise APIError(
            409,
            "REVIEW_RECHECK_REQUIRED",
            "The independent review found the points below. Before this is finished each needs an "
            "answer: repaired, wrong (with what shows it), or right but beyond this work, which "
            "makes it a limitation of the study: "
            + _listed(work["pending_rechecks"])
            + ". The assistant answers them with record_finding_recheck"
            + (f" on {review}" if review else "")
            + ", the last with ``needs``.",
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
    report = await kinds.kind_of(workspace.kind).review.report(db, workspace)
    if report is not None and report["state"] == "stale":
        report["next"] = STALE_NEXT
    return report


def _as_text(name: str, data: Any) -> Result:
    """``data`` as one text under ``name``: the review's and the rechecks' own words about cells,
    never a row. The critic reads the data through the same disclosure and the same seal as the
    assistant, and the assistant reads its review only once it is done, so neither the no-peeking
    rule nor the critic's independence holds any of it back."""
    text = json.dumps(data, ensure_ascii=False, sort_keys=True, default=str)
    return Result({name: text}, words=[name, text])


#: which findings the assistant answers
ASKED = (
    "Recheck the findings with ``asks`` (they break an integrity rule or could change the answer) "
    "and record each. The others travel as limitations with nothing asked; answer one of them only "
    "when you repaired it or can show it wrong."
)
#: what the agent is told when it asks for the review before the phase it belongs to
EARLY_NEXT = (
    "The review reads the finished work once and starts by itself when the study enters its phase. "
    "Go on with what is open; no round was spent."
)
#: what the agent is told when it asks to review a version the review already read
UNCHANGED_NEXT = (
    "The review already reads this version: nothing changed since. Answer what it asks with "
    "record_finding_recheck; ask for another round after a real change, saying what changed."
)


class FindingRecheck(BaseModel):
    """One finding rechecked: as ``record_finding_recheck`` takes it."""

    index: int
    verdict: Literal["confirmed", "dismissed", "fixed"]
    evidence: list[str]
    reason: str
    needs: str = ""


def toolkit(context) -> list[ToolSpec]:
    app_state, workspace_id, user_id = context.app_state, context.workspace_id, context.user_id
    actor = Actor("agent", user_id, f"{context.role}:{context.model}")

    async def _another() -> dict[str, Any]:
        """Start a round when there is something new to read: what came of asking for it."""
        async with study_reads(app_state, workspace_id) as db:
            workspace = await db.get(Workspace, workspace_id)
            of = kinds.kind_of(workspace.kind).review
            current = of.current is not None and await of.current(db, workspace)
        if current:
            return {"state": "current", "next": UNCHANGED_NEXT}
        if (open_ := await _open_before(workspace)) is not None:
            return {"state": "not_yet", "still_open": open_, "next": EARLY_NEXT}
        try:
            return {"state": (await of.perform(app_state, workspace, user_id))["state"]}
        except APIError as error:
            raise Refused(str(error)) from error

    async def _open_before(workspace) -> list[str] | None:
        """What is open from the current phase up to the one the review belongs to; None once the
        study is there: a round is for finished work."""
        if kinds.kind_of(workspace.kind).phases is None:
            return None
        steps = (await phases.progress(app_state, workspace, actor))["phases"]
        at = next((p["phase"] for p in steps if "read_review_feedback" in p["tools"]), 0)
        now = next(p["phase"] for p in steps if p["current"])
        left = [f"{p['name']}: {c['text']}" for p in steps[now:at] for c in p["exit"]
                if not c["met"]]  # fmt: skip
        return left if now < at else None

    async def _running_review(workspace) -> bool:
        """Wait for the review code started in the background; False when none runs."""
        task = kinds.kind_of(workspace.kind).review.task(app_state, workspace_id)
        if task is None:
            return False
        await asyncio.gather(task, return_exceptions=True)
        return True

    async def _feedback(again: bool) -> Result:
        async with study_reads(app_state, workspace_id) as db:
            workspace = await db.get(Workspace, workspace_id)
        # a round that was running is the one asked for
        waited = await _running_review(workspace)
        asked = await _another() if again and not waited else None
        async with study_reads(app_state, workspace_id) as db:
            report = await review_report(db, workspace)
        if asked is None:
            return _as_text("review", report)
        return _as_text("review", {"round": asked, "report": report})

    labels = tool(
        reads_outcome=False, changes_data=False, decision=False, title="Read final Critic feedback"
    )
    if kinds.kind_of(context.kind).review_gates_completion:

        @labels
        async def read_review_feedback(again: bool = False) -> Result:
            """The independent review, to read before the handoff and recheck what it asks. Code
            starts it when the Workspace reaches its review phase; this waits for a running one.

            ``again`` asks for another round, which costs a full review: only when the review
            failed or never started, or after a real change to what was reviewed (other rows or
            columns, another comparison, a stronger claim; the report is ``stale`` or shows
            ``new_since_review``), and you tell the researcher what changed. Clearer words, a
            narrower claim or a paper added to answer a finding is a repair: record it as fixed.
            ``round`` says what came of it: on unchanged work (``current``) or before the review
            phase (``not_yet``) none runs."""
            return await _feedback(again)

    else:

        @labels
        async def read_review_feedback() -> Result:
            """The independent review, to read before the handoff and recheck what it asks. Code
            starts it when the work is verified; this waits for a running one."""
            return await _feedback(False)

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Record evidence from a finding recheck",
    )
    async def record_finding_recheck(answers: list[FindingRecheck], review_id: str = "") -> Result:
        """Answer findings of the independent review, all you are ready to answer in one call: each
        by its ``index``, with the ids of the sources, checks or analyses you looked at.
        ``review_id``: the latest review when left out.

        Read all the findings before the first repair, so one repair answers every one it touches.
        ``fixed``: you repaired it (a wrong name, a scope too wide, a missing threshold or
        comparison); cite the checked result. ``dismissed``: contrary evidence shows it wrong; a
        repair that rests on your measurement stands against a doubt that brings none, and a
        choice that belongs to a later stage (the split, the models, the metrics) is not this
        stage's. ``confirmed``: it is right and the repair takes what this work does not have: say
        what in ``needs`` (new rows, a later stage's plan, a fact and who holds it), and it travels
        as a limitation. An answer that does not hold comes back in ``refused`` with why; the
        others are recorded. This changes no data and no question."""
        async with study_reads(app_state, workspace_id) as db:
            workspace = await db.get(Workspace, workspace_id)
            report = await review_report(db, workspace)
        if report is None:
            raise Refused("No review ran yet: read_review_feedback waits for it")
        version = report["version"]
        recorded: list[dict[str, Any]] = []
        refused: dict[int, str] = {}
        for item in answers:
            try:
                done = await _recheck(
                    review_id or report["review_id"], version, item.index, item.verdict,
                    item.evidence, item.reason, item.needs,
                )  # fmt: skip
            except Refused as error:
                refused[item.index] = str(error)
                continue
            # a recheck of a data review makes a new version of it: the next one goes to that
            version = done.get("version", version)
            recorded.append(done)
        if not recorded:
            raise Refused("; ".join(f"{i}: {why}" for i, why in refused.items()) or "no answer")
        return _as_text(
            "recheck", {"recorded": recorded, **({"refused": refused} if refused else {})}
        )

    async def _recheck(
        review_id: str,
        version: int,
        index: int,
        verdict: str,
        evidence: list[str],
        reason: str,
        needs: str,
    ) -> dict[str, Any]:
        if not evidence or not reason.strip():
            raise Refused("Cite evidence from the recheck and explain what it shows")
        async with study_reads(app_state, workspace_id) as db:
            workspace = await db.get(Workspace, workspace_id)
        out: dict[str, Any] = {"index": index, "verdict": verdict}
        try:
            out |= await kinds.kind_of(workspace.kind).review.recheck(
                context, actor, workspace, review_id, version, index, verdict, evidence, reason,
                needs,
            )  # fmt: skip
        except (APIError, ValueError) as error:
            raise Refused(str(error)) from error
        if verdict == "confirmed" and not needs.strip():
            return {**out, "next": TO_REPAIR}
        if verdict == "confirmed":
            return {**out, "carried_as_limitation": needs.strip()}
        return out

    return [read_review_feedback, record_finding_recheck]
