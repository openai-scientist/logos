"""The independent review every Run of a kind whose review gates its completion ends with
(``WorkspaceKind.review_gates_completion``), before it hands on: code starts it in the background
when the Workspace enters the phase it reviews (each kind's ``entered``), so it is ready, or
nearly, when the agent reaches the end. A Run has a budget of rounds
(``workspace_final_review_max_rounds``); a round after the first reads work that changed since the
last one, so a review never runs twice on the same state, and a repair the budget no longer covers
is recorded with its evidence instead. Outside a Run (a researcher's own action) it runs once,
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
from logos_data.review import ENDED as REVIEWED
from logos_data.review import failures, gave_up, split_review_work
from pydantic import BaseModel
from sqlalchemy import select

from management.core.errors import APIError
from management.workspace import continuity, runs
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import Actor, append_record, study_reads, study_writes

STARTED = "final_review.started"
ENDED = "final_review.ended"
REVIEW_TIMEOUT_SECONDS = 900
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

        async def perform_and_log() -> None:
            try:
                await perform()
            except APIError as error:
                if error.code not in _SKIPPED:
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
    from management.workspace import kinds

    workspace = await db.get(Workspace, workspace_id)
    if workspace is None or not kinds.kind_of(workspace.kind).review_gates_completion:
        return None
    return await runs.open_run(db, workspace_id)


async def rounds_available(app_state, db, workspace_id):
    run = await _governed(db, workspace_id)
    if run is None:
        return True
    events = await _events(db, workspace_id, run)
    return (
        _active_attempt(events) is None
        and _rounds_used(events) < app_state.settings.workspace_final_review_max_rounds
    )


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
                    actor_kind="user",
                    actor_user_id=user_id,
                )


def _ends(events) -> list[str]:
    """How each round ended, in order; one a restart of the server cut off read nothing."""
    return [
        row.payload.get("state")
        for row in events
        if row.kind == ENDED and row.payload.get("reason") != continuity.RESTARTED
    ]


async def failed_in_a_row(db, workspace_id, run) -> int:
    """How many rounds of ``run`` failed since the last one that ended otherwise."""
    return failures(_ends(await _events(db, workspace_id, run)))


async def require_review(db, workspace, run, *, missing_message: str | None = None):
    events = await _events(db, workspace.id, run)
    if _active_attempt(events):
        raise APIError(409, "REVIEW_RUNNING", "Wait for the final review to finish")
    ends = _ends(events)
    # a review that failed again is a limitation
    if not any(end in REVIEWED for end in ends) and not gave_up(failures(ends)):
        raise APIError(
            409,
            "REVIEW_REQUIRED",
            missing_message or "Complete an independent final review before handing off",
        )


#: what is left to do when the work changed after the review, and whose part each is
STALE_NEXT = (
    "Record each finding you repaired as fixed with record_finding_recheck, citing the evidence "
    "you checked; the person then completes the Run with a restatement of the repairs, or, "
    "after a real change (other rows or columns, another comparison, a stronger claim), another "
    "round reads it (run_final_review): say what changed. Clearer words, a narrower claim or a "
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
    from logos_question import phases

    from management.workspace.data import critic
    from management.workspace.question import store

    if workspace.kind == "data":
        found = await critic.latest(db, workspace)
        asked = {p.index for p in critic.points((found or {}).get("critique") or {}) if p.asks}
        report = (
            None
            if found is None
            else {
                "review_id": found["object_id"],
                "version": found["version"],
                "state": found["state"],
                # each with the number record_finding_recheck takes
                "findings": [
                    {"index": index, "asks": index in asked, **item}
                    for index, item in enumerate(found["critique"].get("disagreements", []))
                    if item["status"] == critic.OPEN
                ],
                # said, never as work: a live agent undid a right repair on one of these
                "not_supported": [
                    {"text": item["text"], "why": item.get("reason") or item["status"]}
                    for item in found["critique"].get("disagreements", [])
                    if item["status"] != critic.OPEN
                ],
                "how_to_read": READ_FINDINGS,
            }
        )
    else:
        record = await store.load(db, workspace)
        found = phases.critique_of(record)
        answers = phases.resolutions(record, found) if found else {}
        asked = {p.index for p in phases.review_points(record, found) if p.asks} if found else set()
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
                        "asks": index in asked,
                        "answer": answers[index].model_dump() if index in answers else None,
                    }
                    for index, item in enumerate(found.objections)
                ],
                "how_to_read": ASKED,
                # what only another round can read: no version of it was reviewed
                "new_since_review": phases.beyond_review(record),
            }
        )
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
#: how the assistant of a data Workspace weighs the review
READ_FINDINGS = (
    f"{ASKED} Those of not_supported came without evidence that "
    "holds: nothing to recheck, and no reason to change the work. That no document confirms a "
    "correction is a limitation, not a proof against it. Undo or replace an approved step only on "
    "a new measurement or a fact that goes against it, and say which; otherwise it stands and the "
    "doubt travels as a limitation."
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


def _reviewed_once(record) -> bool:
    """A question's review is one round by default: one completed review stands."""
    from logos_question import phases

    found = phases.critique_of(record)
    return found is not None and found.state == "done"


def toolkit(context) -> list[ToolSpec]:
    from logos_question import phases, review

    from management.workspace import context as context_engine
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
        """At Verify or Critique, retry an independent review that did not start or failed. The
        Run starts review when it reaches the review phase; if a review is running, wait for it.
        After a review, answer the findings with ``asks`` with record_finding_recheck, citing
        what you checked. Ask for another round only after a real change to what was reviewed: other
        rows or columns, another comparison, a stronger claim (the report is ``stale``, or
        shows ``new_since_review``), and tell the researcher what changed. Clearer words, a
        narrower claim or a paper added to answer a finding is a repair: record it as fixed
        and hand on, saying what changed. On unchanged work no
        round runs and the answer is ``state: current`` with what to do next, and another
        round does not clear a finding by itself."""
        async with study_reads(app_state, workspace_id) as db:
            workspace = await db.get(Workspace, workspace_id)
            record = None if workspace.kind == "data" else await store.load(db, workspace)
        if await _running_review(workspace):
            return Result({"state": "ended"}, words=["ended", "read_review_feedback"])
        if (
            record is not None
            and phases.critique_state(record) in REVIEWED
            and not phases.beyond_review(record)
        ):
            # the review already reads this version: another round would read the same
            return Result({"state": "current", "next": UNCHANGED_NEXT}, words=["current"])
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
            task = critic.critics_of(app_state).tasks.get(workspace_id)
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
        """Read the independent review before the handoff and recheck what it asks. Code
        starts the review when the Workspace reaches its review phase. This waits for a running
        review. If none ran yet, continue the work that precedes the review phase."""
        async with study_reads(app_state, workspace_id) as db:
            workspace = await db.get(Workspace, workspace_id)
        await _running_review(workspace)
        async with study_reads(app_state, workspace_id) as db:
            report = await review_report(db, workspace)
        return _as_text("review", report)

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
        ``review_id``, ``version`` and ``index`` are as read_review_feedback gives them.

        After a repair, cite the checked result and record the finding as fixed. Dismiss
        incorrect feedback with contrary evidence. When it doubts a repair that rests on your
        measurement and brings no measurement against it, the repair stands: dismiss it citing
        your run, keep what stays unsure as a limitation, and do not ask the researcher to undo
        what they approved. If you must ask, the card gives what you measured. A finding that is
        right and that this work can repair (a wrong name, a scope too wide, a missing threshold
        or comparison, a hypothesis no row can test) is repaired first and recorded once, as
        fixed. Record it confirmed only when the repair takes what this work does not have, and
        say what in ``needs`` (which new rows, the sealed part or a later stage's plan, which
        fact or choice, and who holds it, or that the researcher accepted it as a limitation); a
        finding confirmed with ``needs`` travels on the label as a limitation and does not stop
        the handoff. A further check, a column to adjust for or a decision rule belongs to the
        design's plan: confirm it with that in ``needs``, and do not ask the researcher to
        approve the question again for it. Read all the findings before the first repair, so one
        correction answers every one it touches. A finding that asks the data stage for what a
        later stage decides (the split, the models, the metrics, the tuning) is dismissed,
        citing the work that shows the data's own part done; it is not a blocker of this stage.
        ``also``: the other findings of the same review you rechecked, each checked as this one;
        one that does not hold is returned refused with why, the others are recorded.
        This tool records evidence and does not apply changes to data or to a research question.
        """
        if not also:
            done = await _recheck(review_id, version, index, verdict, evidence, reason, needs)
            return _as_text("recheck", done)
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
            # a recheck of a data review makes a new version of it: the next one goes to that
            version = done.get("version", version)
            recorded.append(done)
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
                    given = {
                        i: await critic._work_on(
                            context, actor,
                            lambda record, i=i: critic._evidence(
                                record, rows, [i], ("assistant", "library")
                            ),
                        )
                        for i in evidence
                    }  # fmt: skip
                    unfit = ", ".join(i for i, ok in given.items() if not ok)
                    raise Refused(
                        f"not usable as evidence: {unfit}. A run of the reviewer is its own side "
                        "of the point: run the check yourself, or cite a finding, a step or a "
                        "source of this Workspace"
                    )
                made = await critic.resolve(
                    app_state,
                    workspace,
                    user_id,
                    index,
                    {"confirmed": "critic", "dismissed": "assistant", "fixed": "fixed"}[verdict],
                    reason,
                    evidence=evidence,
                    expected=(review_id, version),
                    needs=needs,
                    by_agent=actor.label,
                )
                out["version"] = made["version"]  # the review's version after this recheck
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
                            "repair: make it (question_run_code, question_propose_hypothesis "
                            "with replaces, or question_request_correct when the question itself "
                            "means something else) and cite what you made. A check or a rule the "
                            "plan decides is confirmed, with needs naming the design"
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
        if verdict == "confirmed" and not needs.strip():
            return {**out, "next": TO_REPAIR}
        if verdict == "confirmed":
            return {**out, "carried_as_limitation": needs.strip()}
        return out

    return [run_final_review, read_review_feedback, record_finding_recheck]
