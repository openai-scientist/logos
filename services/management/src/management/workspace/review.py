"""The one independent review of a Workspace, for all four kinds: when it may run, its rounds and
its time, how it ends, what the reviewer writes with, how its points are answered, and the report.
Each kind's ``critic`` holds only what its reviewer reads and looks for, and how that is stored
(``kinds.ReviewOf``); what a point is and what it stops is ``logos_data.review``.

Every review goes through ``run``: one at a time on a subject, each attempt on the record, given up
once it failed twice in a row on the same work since the person last wrote. Data and Question start
none by themselves while the study goes on (``WHEN``): the plan is reviewed in Design and the
conclusion in Execution. Where a Run completes by its handoff
(``WorkspaceKind.completes_by_handoff``) it has a budget of rounds
(``workspace_final_review_max_rounds``) and a round after the first reads work that changed; changed
work it no longer covers goes on with that as a limitation. The other kinds ask again only when the
main part of the work changed."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
from collections.abc import Awaitable, Callable, Iterable
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Literal
from uuid import UUID

from agents.exceptions import AgentsException
from logos_agent import Refused, Result, Runtime, ToolSpec, tool
from logos_data.review import ASKED, SAID, Answer, Point, counts, failures, gave_up
from pydantic import BaseModel
from sqlalchemy import func, select

from management.core.errors import APIError
from management.workspace import continuity, kinds, phases, runs
from management.workspace.model_errors import ended, run_or_busy
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import (
    Actor,
    append_record,
    study_reads,
    study_writes,
    work_of,
)
from management.workspace.run_scope import run_key

STARTED, ENDED = continuity.REVIEW_STARTED, continuity.REVIEW_ENDED
REVIEW_TIMEOUT_SECONDS = 900
#: what an automatic start meets without fault: a review already running, nothing new to
#: read, or a study a person ended
SKIPPED = frozenset({"REVIEW_RUNNING", "REVIEW_UNCHANGED", "RUN_FINISHED"})

#: the attempts this process runs, by the id of their start (``continuity.end_lost_jobs``)
reading: set[str] = set()

logger = logging.getLogger("management.workspace.review")


@dataclass
class Background:
    """The reviews code started in this process, by Workspace and Run: one at a time in each,
    awaited by the agent's review tools instead of refused while it runs. The literature survey
    runs in one of its own (``question.survey``)."""

    tasks: dict[tuple[UUID, str | None], asyncio.Task] = field(default_factory=dict)
    #: what reads the work now in each Workspace, whoever started it: a person's stop ends it
    reading: dict[tuple[UUID, str | None], set[asyncio.Task]] = field(default_factory=dict)

    @contextmanager
    def at_work(self, workspace_id: UUID):
        task = asyncio.current_task()
        held = self.reading.setdefault(run_key(workspace_id), set())
        held.add(task)
        try:
            yield
        finally:
            held.discard(task)

    async def stop(self, workspace_id: UUID) -> bool:
        """End the work running in the Workspace; False when none does."""
        key = run_key(workspace_id)
        held = {*self.reading.get(key, ()), *filter(None, [self.tasks.get(key)])}
        found = [t for t in held if t is not asyncio.current_task()]
        for task in found:
            task.cancel()
        await asyncio.gather(*found, return_exceptions=True)
        return bool(found)

    def running(self, workspace_id: UUID) -> bool:
        return run_key(workspace_id) in self.tasks

    def start(self, workspace_id: UUID, perform: Callable[[], Awaitable[Any]]) -> bool:
        """Start ``perform`` (a kind's review, its round policy included); False when one runs."""
        if self.running(workspace_id):
            return False

        async def perform_and_log() -> None:
            try:
                await perform()
            except APIError as error:
                if error.code not in SKIPPED:
                    logger.warning("the review did not run: %s", error.code)

        task = asyncio.create_task(perform_and_log(), name=work_of(workspace_id))
        key = run_key(workspace_id)
        self.tasks[key] = task

        def done(t: asyncio.Task) -> None:
            self.tasks.pop(key, None)
            if not t.cancelled() and t.exception() is not None:
                logger.warning("the review failed: %r", t.exception())

        task.add_done_callback(done)
        return True

    async def wait(self, workspace_id: UUID) -> bool:
        """Until the review running for ``workspace_id`` ends (its own timeout bounds it); False
        when it was stopped. A turn that ends while it waits leaves the work running: ``stop`` is
        what ends it."""
        task = self.tasks.get(run_key(workspace_id))
        if task is not None:
            await asyncio.wait({task})
        return task is None or not task.cancelled()

    async def settle(self) -> None:
        while self.tasks:
            await asyncio.gather(*list(self.tasks.values()), return_exceptions=True)


def background_of(app_state) -> Background:
    found = getattr(app_state, "workspace_reviews", None)
    if found is None:
        found = app_state.workspace_reviews = Background()
    return found


async def _events(db, workspace_id, run, subject="") -> list[StudyRecord]:
    rows = await db.scalars(
        select(StudyRecord)
        .where(
            StudyRecord.workspace_id == workspace_id,
            StudyRecord.seq > (run.start_seq if run else 0),
            StudyRecord.kind.in_((STARTED, ENDED)),
        )
        .order_by(StudyRecord.seq)
    )
    of = run.id if run else None, subject
    return [r for r in rows if (r.payload.get("run_id"), r.payload.get("subject", "")) == of]


def _rounds_used(events):
    """A round counts once a reviewer read the finished work: one that failed on the way read
    nothing, an ``early`` one read a draft."""
    whole = [e for e in events if not e.payload.get("early")]
    return sum(state != "failed" for state in _ends(whole))


async def _failures(db, workspace_id: UUID, events, work: str) -> int:
    """How many attempts at ``work`` failed in a row since the person last said something: in a
    message, or in the answer to a question put to them."""
    wrote = await db.scalar(
        select(func.max(StudyRecord.seq)).where(
            StudyRecord.workspace_id == workspace_id,
            ((StudyRecord.kind == "turn.started")
             & StudyRecord.payload["said"].as_string().is_not(None))
            | ((StudyRecord.kind == "ask.resolved")
               & StudyRecord.payload["answer"].as_string().is_not(None)),
        )
    )  # fmt: skip
    since = [e for e in events if e.seq > (wrote or 0) and e.payload.get("work", "") == work]
    return failures(_ends(since))


async def rounds_of(app_state, db, workspace_id: UUID) -> dict[str, int] | None:
    """The review rounds the open Run has used and may use; None where they are not counted."""
    workspace = await db.get(Workspace, workspace_id)
    if workspace is None or not kinds.kind_of(workspace.kind).completes_by_handoff:
        return None
    if (run := await runs.open_run(db, workspace_id)) is None:
        return None
    used = _rounds_used(await _events(db, workspace_id, run))
    return {"used": used, "max": app_state.settings.workspace_final_review_max_rounds}


async def given_up(db, workspace_id: UUID, work: str) -> bool:
    """Whether ``run`` would refuse another attempt at ``work`` nobody asked for."""
    events = await _events(db, workspace_id, await runs.open_run(db, workspace_id))
    return gave_up(await _failures(db, workspace_id, events, work))


def _active_attempt(events):
    if not events or events[-1].kind != STARTED:
        return None
    last = events[-1]
    started = (
        last.created_at.replace(tzinfo=UTC) if last.created_at.tzinfo is None else last.created_at
    )
    lease = timedelta(seconds=REVIEW_TIMEOUT_SECONDS + 60)
    return last if datetime.now(UTC) - started < lease else None


async def ran(runtime: Runtime, text: str, turn_id: str | None = None) -> tuple[str, str]:
    """How a run of a reviewer ended, and what it said: a model that calls a tool it does not
    have, or answers out of shape, ends the review ``failed`` on the record, never in an error."""
    try:
        outcome = await run_or_busy(runtime, getattr(runtime, "model", None), text, turn_id=turn_id)
    except AgentsException as error:
        return f"an error of the model ({type(error).__name__})", ""
    status, said = ended(outcome)
    return status if outcome.reason is None else f"{status}: {outcome.reason}", said


async def run(
    app_state,
    workspace_id: UUID,
    user_id: UUID,
    perform: Callable[[], Awaitable[dict[str, Any]]],
    *,
    by: runs.Starter,
    changed: bool = True,
    subject: str = "",
    work: str = "",
    early: bool = False,
    retry: bool = False,
) -> dict[str, Any]:
    """``perform`` as one attempt at the review of ``subject`` (one of the works a Workspace holds;
    empty: all of it), within the time a review may take; what it gives, whose ``state`` is how it
    ended. ``changed``: the work changed since the last review; a round after the first needs it.
    ``REVIEW_LIMIT`` tells the kind that no round is left to read the change, or that the last ones
    all failed on this ``work`` (the digest of what is read) since the person last wrote
    (``given_up``): it records that, a limitation, and new work gets another try. ``early``: a
    reading of a draft, which spends no round. ``retry``: somebody asked for this
    very attempt, so it is made whatever failed before; ``REVIEW_LIMIT`` only if it fails too.
    ``by``: who starts it (``runs.may_work``)."""
    async with study_writes(app_state, workspace_id) as db:
        workspace = await db.get(Workspace, workspace_id, with_for_update=True)
        within = await runs.may_work(db, workspace_id, by)
        events = await _events(db, workspace_id, within, subject)
        if _active_attempt(events):
            raise APIError(409, "REVIEW_RUNNING", "The review is already running")
        gated = kinds.kind_of(workspace.kind).completes_by_handoff and not early
        if within is not None and gated:
            used = _rounds_used(events)
            budget = app_state.settings.workspace_final_review_max_rounds
            if used and not changed:
                raise APIError(
                    409,
                    "REVIEW_UNCHANGED",
                    "Nothing changed since the last review: repair what it found first, then "
                    f"ask for another round. {STALE_NEXT}",
                )
        else:
            used, budget = 0, 1
        failed = await _failures(db, workspace_id, events, work)
        if gave_up(failed) and not retry:
            raise _limit(failed)
        if used >= budget:
            raise APIError(409, "REVIEW_LIMIT", f"the {budget} review rounds of this Run are spent")
        about = {
            "run_id": within.id if within else None,
            **({"subject": subject} if subject else {}),
            **({"work": work} if work else {}),
            **({"early": True} if early else {}),
        }
        attempt = await append_record(
            db, workspace_id, kind=STARTED, payload=about,
            actor_kind="platform", actor_user_id=user_id,
        )  # fmt: skip
        key = str(attempt.id)
    state = "failed"
    reading.add(key)
    try:
        try:
            with background_of(app_state).at_work(workspace_id):
                async with asyncio.timeout(REVIEW_TIMEOUT_SECONDS):
                    result = await perform()
        except TimeoutError as error:
            raise APIError(
                504, "REVIEW_TIMED_OUT", "The independent review timed out. Retry it."
            ) from error
        state = result["state"]
        return result
    except Exception as error:
        refused = isinstance(error, APIError) and error.status_code < 500
        if not retry or refused:
            raise
        why = error.message if isinstance(error, APIError) else type(error).__name__
        if gave_up(failed + 1):
            raise _limit(failed + 1, f": {why}") from error
        if isinstance(error, APIError) and error.code == "AI_SERVICE_BUSY":
            raise  # it says when to try again
        raise APIError(503, "CRITIC_UNAVAILABLE", f"The review did not finish: {why}") from error
    finally:
        reading.discard(key)
        async with study_writes(app_state, workspace_id) as db:
            await db.get(Workspace, workspace_id, with_for_update=True)
            events = await _events(db, workspace_id, within, subject)
            if events and events[-1].id == attempt.id:
                await append_record(
                    db, workspace_id, kind=ENDED,
                    payload={**about, "state": state, "attempt_id": key},
                    actor_kind="platform", actor_user_id=user_id,
                )  # fmt: skip


def _limit(failed: int, why: str = "") -> APIError:
    return APIError(
        409, "REVIEW_LIMIT", f"it was started {failed} times in a row and never completed{why}"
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
        raise APIError(409, "REVIEW_RUNNING", "Wait for the review to finish")


#: what is left to do when the work changed after the review, and whose part each is
STALE_NEXT = (
    "Answer each point you repaired as fixed with answer_review, citing the evidence "
    "you checked; the person then completes the Run with a restatement of the repairs, or, "
    "after a real change (other rows or columns, another comparison, a stronger claim), another "
    "round reads it (again): say what changed. Clearer words, a narrower claim or a "
    "paper added to answer a finding is a repair, not such a change."
)


def require_clear(blockers: list[dict]) -> None:
    """Refuse completion while a point that breaks an integrity rule has no answer (the independent
    check). ``blockers``: ``logos_data.review.open_blockers``."""
    if not blockers:
        return
    listed = "; ".join(
        f"#{p['id']} {p['text'][:240]} (clears when: {p['clear_when'][:160]})" for p in blockers
    )
    raise APIError(
        409,
        "REVIEW_RECHECK_REQUIRED",
        f"The independent review found the points below. Each needs an answer first: {listed}. "
        "The assistant gives it with answer_review: fixed (what was repaired), disagree (what "
        "shows it wrong), or limit (it stands and travels as a limitation of the study).",
    )


async def review_report(db, workspace: Workspace) -> dict[str, Any] | None:
    """The latest independent review of a Workspace, as its agent and its tutor read it: how it
    ended, each point with its answer and how it stands, and the points in one line; None before
    any."""
    found = await kinds.kind_of(workspace.kind).review.report(db, workspace)
    if found is None:
        return None
    points, detail = found["points"], found.pop("detail", {})
    return {
        "how_to_read": ASKED,
        **found,
        "points": [{**detail.get(p.id, {}), **p.row()} for p in points],
        "counts": counts(points),
        **({"next": STALE_NEXT} if found["state"] == "stale" else {}),
    }


def _as_text(name: str, data: Any) -> Result:
    """``data`` as one text under ``name``: the review's and the answers' own words about cells,
    never a row. The critic reads the data through the same disclosure and the same seal as the
    assistant, and the assistant reads its review only once it is done, so neither the no-peeking
    rule nor the critic's independence holds any of it back."""
    text = json.dumps(data, ensure_ascii=False, sort_keys=True, default=str)
    return Result({name: text}, words=[name, text])


#: when a Workspace before the plan is reviewed, told to its agent
WHEN = (
    "No independent review starts by itself here while the study goes on: the plan is reviewed "
    "before it is locked, and the conclusion before the researcher approves it. When the "
    "researcher says their study ends with this Workspace, ask for one once the work is finished "
    "(read_review_feedback, again), and tell them it takes some minutes. Only a table prepared for "
    "others to use is reviewed at its verification without being asked. Handed on without a "
    "review, the work says it was not reviewed independently."
)
#: what the agent is told when it asks for the review before the phase it belongs to
EARLY_NEXT = (
    "The review reads the finished work once. Go on with what is open, then ask again; no round "
    "was spent."
)
#: what the agent is told when it asks to review a version the review already read
UNCHANGED_NEXT = (
    "The review already reads this version: nothing changed since. Answer what it asks with "
    "answer_review; ask for another round after a real change, saying what changed."
)


class PointAnswer(BaseModel):
    point: str
    answer: Answer
    reason: str
    evidence: list[str] = []


def answer_tool(context, *, waits=None, preview=None) -> ToolSpec:
    """``answer_review``, the one tool that answers a review; ``ReviewOf.answer`` records each
    answer. ``waits`` and ``preview``: for a kind whose person settles some points on a card."""
    app_state, workspace_id = context.app_state, context.workspace_id
    actor = Actor("agent", context.user_id, f"{context.role}:{context.model}")

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=waits is not None,
        title="Answer the points of the review",
        waits=waits,
        preview=preview,
    )
    async def answer_review(answers: list[PointAnswer], on: str = "") -> Result:
        """Answer the points of the independent review, all you are ready to answer in one call:
        each by its id (``point``), always with the reason in plain words, and with the ids of what
        you looked at (``evidence``).

        Read all the points before the first repair, so one repair answers every one it touches.
        ``fixed``: you repaired it: say what changed. ``disagree``: the reviewer is wrong: say what
        shows it; a repair that rests on your measurement stands against a doubt that brings none.
        ``limit``: it is right and stays, as a limitation of the study: say what a repair would take
        (new rows, a later stage's plan, a fact and who holds it). Your answer closes nothing: only
        the reviewer does, when it reads again. An answer that does not hold comes back in
        ``refused`` with why; the others are recorded. ``on``: the plan, in a Workspace with more
        than one."""
        async with study_reads(app_state, workspace_id) as db:
            workspace = await db.get(Workspace, workspace_id)
        recorded: list[dict[str, Any]] = []
        refused: dict[str, str] = {}
        for given in answers:
            try:
                if not given.reason.strip():
                    raise Refused("say why")
                made = await kinds.kind_of(workspace.kind).review.answer(
                    context, actor, workspace, given, on
                )
            except (Refused, APIError, ValueError) as error:
                refused[given.point] = str(error)
                continue
            recorded.append({"point": given.point, "answer": given.answer, **made})
        if not recorded:
            raise Refused("; ".join(f"{i}: {why}" for i, why in refused.items()) or "no answer")
        return _as_text(
            "answered", {"recorded": recorded, **({"refused": refused} if refused else {})}
        )

    return answer_review


def reviewer_tools(
    notes: list[dict[str, Any]],
    checks: dict[str, dict[str, Any]],
    standing: Iterable[Point],
    accept: Callable[[dict[str, Any]], Any],
) -> list[ToolSpec]:
    """What a reviewer writes with (``logos_data.review.NOTING``, ``AGAIN``): a new point goes to
    ``notes`` as ``accept`` (which may be async) makes it, or is refused by it; its word on each
    point ``standing`` goes to ``checks`` by id, where one it says nothing of still stands, and
    ``now`` is one as it puts it now (``logos_data.review.read_again``)."""
    checks.update(
        {str(p.id): {"closed": False, "why": "", "answer": p.answer, "reason": p.reason}
         for p in standing}
    )  # fmt: skip
    labels = {"reads_outcome": False, "changes_data": False, "decision": False}

    def known(point: str) -> str:
        if point not in checks:
            raise Refused(f"no standing point {point}: one of {', '.join(checks) or 'none'}")
        return point

    @tool(**labels, words=["noted"], title="Record a point of the review")
    async def review_point(
        where: str,
        text: str,
        harm: str,
        evidence: list[str],
        level: Literal["important", "minor"],
        rule: str | None = None,
        clear_when: str = "",
        check: str = "",
        same_as: str | None = None,
    ) -> Result:
        """Note one point: the sentence, number or column it is on (``where``), what is wrong
        (``text``), what a reader would then believe or decide wrongly (``harm``), the ids it rests
        on (``evidence``) and its ``level``. ``rule``: the integrity rule it breaks, only where your
        instructions name them, with what would clear it (``clear_when``). ``check``: the item of
        your checklist it fails, where they give one. ``same_as``: the id of a standing point this
        says again: all you give here takes the place of what it said."""
        # where no point stands there is none to say again: it is a new one
        again = known(same_as) if same_as and checks else None
        if not (where.strip() and text.strip() and harm.strip()):
            raise Refused("say where it is, what is wrong and what harm it does")
        cited = [e.strip() for e in evidence if e.strip()]
        if not cited:
            raise Refused("cite what the point rests on")
        said = {
            "where": where.strip(), "text": text.strip(), "harm": harm.strip(),
            "evidence": cited, "important": level == "important", "rule": rule,
            "clear_when": clear_when.strip(), "check": check.strip(),
        }  # fmt: skip
        made = accept(said)
        made = await made if inspect.isawaitable(made) else made
        if again is None:
            notes.append(made)
        else:
            now = said | (made if isinstance(made, dict) else {})
            checks[again] |= {"closed": False, "why": said["text"]}
            checks[again]["now"] = {k: now[k] for k in SAID}
        return Result({"noted": {"n": len(notes)}})

    @tool(**labels, words=["closed"], title="Close a point of the review")
    async def review_close(point: str, because: str) -> Result:
        """Close a standing point: the work as it is now settles it, or bears out the answer it got
        (a reason alone is no repair). ``because``: what in the work shows it, in one sentence."""
        checks[known(point)] |= {"closed": True, "why": because.strip()}
        return Result({"closed": {"n": sum(c["closed"] for c in checks.values())}})

    return [review_point, *([review_close] if checks else [])]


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
            made = await continuity.stoppable(
                workspace_id, of.perform(app_state, workspace, user_id, "code")
            )
            return {"state": made["state"]}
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

    async def _feedback(again: bool) -> Result:
        async with study_reads(app_state, workspace_id) as db:
            workspace = await db.get(Workspace, workspace_id)
        # a round that was running is the one asked for
        waited = background_of(app_state).running(workspace_id)
        await background_of(app_state).wait(workspace_id)
        asked = await _another() if again and not waited else None
        async with study_reads(app_state, workspace_id) as db:
            report = await review_report(db, workspace)
        if asked is None:
            return _as_text("review", report)
        return _as_text("review", {"round": asked, "report": report})

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Read the review")
    async def read_review_feedback(again: bool = False) -> Result:
        """The independent review, to read before the handoff and answer what it asks; it waits for
        a running one, and is empty when none ran.

        ``again`` asks for a round, which costs a full review: only when the study ends in this
        Workspace and none ran, when it failed, when the researcher asks for it, or after a real
        change to what was reviewed (other rows or columns, another comparison, a stronger claim;
        the report is ``stale`` or shows ``new_since_review``), and you tell the researcher why.
        Clearer words, a narrower claim or a paper added to answer a finding is a repair: answer it
        as fixed. ``round`` says what came of it: on unchanged work (``current``) or before the
        review phase (``not_yet``) none runs."""
        return await _feedback(again)

    return [read_review_feedback, answer_tool(context)]
