"""What keeps the work going when no person is there to say so.

- ``resume``: a turn cut off by the model's provider, a restart of the server or the safety net of
  model calls goes on by itself, a few times and later each time; one a usage limit stopped goes
  on when the limit is lifted, a restart in between or not.
- ``recover``: at the start of the server, every job and turn its process took with it is ended on
  the record, so nothing reads as running that no process runs, and what the platform had started
  by itself starts again.
- ``deliver``: a request between Workspaces, and its answer, reach the assistant that can act on
  them. What a person decides (approvals, the link to the next Workspace) is not touched."""

import asyncio
import inspect
import itertools
import json
import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from uuid import UUID

from logos_agent import Refused, Result, Role, ToolSpec, tool
from logos_agent.events import (
    APPROVAL_DECIDED,
    FINISHED,
    TURN_FINISHED,
    TURN_STARTED,
    USER_MESSAGE_DELIVERED,
    VERSION,
)
from sqlalchemy import or_, select

from management.core.errors import APIError
from management.workspace import kinds, objects, requests, runs
from management.workspace.models import AgentSession, StudyRecord, Workspace
from management.workspace.record import append_record, study_reads, study_writes

logger = logging.getLogger(__name__)

#: The ends of a turn that did not come from the work or from a person.
CUT = ("interrupted", "incomplete")
#: How long each try waits, in seconds; after the last one a turn the provider did not cut off
#: waits for the researcher, one it did goes on every ``LIMIT_WAIT``.
DELAYS = (15.0, 60.0, 180.0)
#: How long the provider is waited for when it does not say, and how many times in a row.
LIMIT_WAIT, LIMIT_TRIES = 600.0, 12
#: The longest limit waited for: past it the researcher says when to go on.
LIMIT_LONGEST = 24 * 3600.0
RESUME = "[platform] The turn before was cut off, not finished. Go on from where it stopped."
#: Why a turn was cut off when the server stopped under it.
RESTARTED = "server_restarted"

#: An answer to a request, in the records of the Workspace that asked.
ANSWERED = requests.ANSWERED
#: The Data step published a version after the one this Workspace pinned (``question.follow``).
NEWER_DATA = "data.newer"
#: A request, or its answer, that an assistant was given.
TOLD = "request.told"

ASKED_TEXT = (
    "[platform] Workspace {name} asks this Workspace (request {id}): {what}\nWhy: {why}\n"
    "Check it against your inputs and evidence. When it holds, do the work, then ask to hand on "
    "the new version as usual. Then answer with answer_request, also when it cannot be done, "
    "and end the turn there: the rest of this Workspace's own work is not part of the request."
)
REQUEST_ID = re.compile(r"asks this Workspace \(request ([^)\s]+)\)")
DONE_TEXT = (
    "[platform] Your request {id} was answered, done: {text}\nA new version made for it "
    "reaches you by itself. Go on with what does not depend on it."
)
NOT_DONE_TEXT = (
    "[platform] Your request {id} was answered, not done: {text}\nGo on without it: change the "
    "plan, or carry it as a limitation, which the researcher reads with the result. What the "
    "sources do not "
    "say, asking again in other words does not bring."
)
#: the same where the plan is locked: it cannot be changed there
NOT_DONE_LOCKED_TEXT = (
    "[platform] Your request {id} was answered, not done: {text}\nGo on without it: the locked "
    "plan stays as it is, and what is missing is a limitation of the result. Asking again in "
    "other words does not bring what the sources do not say."
)

#: added where an answer comes after the researcher opened the rows kept aside
OPENED = (
    "\n\nThe researcher has opened the sealed rows meanwhile, and the platform runs the "
    "confirmation: do not ask to keep them closed, nor say that they are."
)

#: What the researcher said after an answer was written: it waited for the turn to end, so without
#: this it reads as news. A live design undid what the researcher had settled 11 minutes before.
SINCE_TEXT = (
    "[platform] These answers waited while you worked. After they were written the researcher "
    "said:\n{said}\nWhere the two meet, the researcher's later word stands: a point it settles is "
    "not open again because a source is silent on it."
)

#: the Workspaces whose cut turn goes on by itself in this process, and why one did not: who is
#: waited for is read here, never guessed from the time that passed (``waiting.on_cut``)
going_on: set[UUID] = set()
stopped_by: dict[UUID, str] = {}

_tasks: set[asyncio.Task] = set()
_telling: dict[UUID, asyncio.Lock] = {}


def _spawn(work, what: str) -> None:
    async def run() -> None:
        try:
            await work
        except APIError as error:
            # the researcher went first, the budget is spent or no model: the work stands
            logger.info("%s did not start: %s", what, error.code)
        except Exception as error:  # noqa: BLE001 - its message may quote data: its type only
            logger.warning("%s failed: %s", what, type(error).__name__)

    task = asyncio.create_task(run())
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)


# ---- a turn that was cut off -------------------------------------------------------------------


async def _ends(db, workspace_id: UUID) -> list[StudyRecord]:
    """The latest ends of the assistant's turns, the last first: as many as may go on in a row,
    of both kinds (``goes_on``), and one more."""
    return list(
        await db.scalars(
            select(StudyRecord)
            .where(
                StudyRecord.workspace_id == workspace_id,
                StudyRecord.kind == TURN_FINISHED,
                StudyRecord.payload["role"].as_string() == Role.ASSISTANT.value,
            )
            .order_by(StudyRecord.seq.desc())
            .limit(LIMIT_TRIES + len(DELAYS) + 1)
        )
    )


async def _waited_on(db, workspace_id: UUID, ends: list[StudyRecord]) -> bool:
    """Whether the researcher wrote or decided something in the turns cut off in a row."""
    cut = itertools.takewhile(lambda row: row.payload.get("status") in CUT, ends)
    theirs = select(StudyRecord.id).where(
        StudyRecord.workspace_id == workspace_id,
        StudyRecord.payload["turn_id"].as_string().in_([r.payload.get("turn_id") for r in cut]),
        or_(
            StudyRecord.kind == APPROVAL_DECIDED,
            (StudyRecord.kind == TURN_STARTED)
            & StudyRecord.payload["said"].as_string().is_not(None),
        ),
    )
    return await db.scalar(theirs.limit(1)) is not None


async def goes_on(app_state, workspace_id: UUID, provider: Mapping | None) -> str | None:
    """When a turn cut off now goes on by itself (``resume_at`` on its end), None when it waits for
    the researcher: past ``LIMIT_TRIES`` cuts of the provider or as many others as ``DELAYS`` in a
    row. ``provider``: what the provider said when it was the one to stop."""
    async with study_reads(app_state, workspace_id) as db:
        ends = await _ends(db, workspace_id)
    cut = itertools.takewhile(lambda row: row.payload.get("status") in CUT, ends)
    tries = sum(bool(row.payload.get("provider")) == bool(provider) for row in cut)
    if tries >= (LIMIT_TRIES if provider else len(DELAYS)):
        return None
    # a usage limit says how long to wait, or that it does not know
    known = DELAYS[tries] if tries < len(DELAYS) else None
    wait = (provider or {}).get("wait_s", known)
    wait = LIMIT_WAIT if wait is None else wait
    if wait > LIMIT_LONGEST:
        return None
    return (datetime.now(UTC) + timedelta(seconds=wait)).isoformat()


async def _resume(app_state, workspace_id: UUID, session_id: UUID, user_id: UUID) -> None:
    from management.workspace.turns import start, turns_of

    async with study_reads(app_state, workspace_id) as db:
        ends = await _ends(db, workspace_id)
        if await runs.open_run(db, workspace_id) is None:
            return
    at = ends[0].payload.get("resume_at") if ends else None
    if at is None:
        return
    left = datetime.fromisoformat(at) - datetime.now(UTC)
    await asyncio.sleep(max(0.0, left.total_seconds()))
    async with study_reads(app_state, workspace_id) as db:
        latest = await _ends(db, workspace_id)
        session = await db.get(AgentSession, session_id)
        workspace = await db.get(Workspace, workspace_id)
        waited_on = await _waited_on(db, workspace_id, latest)
        # the researcher may have gone on, or closed the Run, meanwhile
        if (
            latest[0].id != ends[0].id
            or session is None
            or turns_of(app_state).status_of(session) != "idle"
            or await runs.open_run(db, workspace_id) is None
        ):
            return
    await start(app_state, workspace, session, user_id, RESUME, waited_on=waited_on)


def resume(app_state, workspace_id: UUID, session_id: UUID, user_id: UUID) -> None:
    """Go on with the turn that was cut off, unless it was cut off too many times in a row."""

    async def work() -> None:
        try:
            await _resume(app_state, workspace_id, session_id, user_id)
        except APIError as error:
            stopped_by[workspace_id] = error.message
            raise
        finally:
            going_on.discard(workspace_id)

    stopped_by.pop(workspace_id, None)
    going_on.add(workspace_id)
    _spawn(work(), "a turn cut off")


def wait_with(row: AgentSession, texts: list[str]) -> None:
    """The researcher's messages into the state a waiting turn goes on from."""
    saved = json.loads(row.run_state)
    row.run_state = json.dumps({**saved, "inbox": [*saved.get("inbox", []), *texts]})


async def _unread(db, session: AgentSession) -> list[str]:
    """The researcher's messages the lost turn never gave the model; for a turn that goes back to
    its saved state, every one that state does not hold."""
    rows = await db.scalars(
        select(StudyRecord)
        .where(
            StudyRecord.workspace_id == session.workspace_id,
            StudyRecord.kind.in_(("user.message.queued", USER_MESSAGE_DELIVERED)),
            StudyRecord.payload["turn_id"].as_string() == session.turn_id,
        )
        .order_by(StudyRecord.seq)
    )
    sent, read = [], []
    for row in rows:
        (read if row.kind == USER_MESSAGE_DELIVERED else sent).append(row.payload["text"])
    if session.run_state is not None:
        saved = json.loads(session.run_state)
        read = [*(m["text"] for m in saved.get("told", [])), *saved.get("inbox", [])]
    for text in read:  # the same words may be sent twice
        if text in sent:
            sent.remove(text)
    return sent


@dataclass(frozen=True)
class Job:
    """Work that runs in the server's process beside the turns: the record that says it started,
    those that say it ended, the one a restart ends it with, and the field of an end that names
    the job (``job_id``, which its start holds too, or the id of the start's own record)."""

    what: str
    started: str
    ended: tuple[str, ...]
    lost: str
    names: str = "job_id"


#: the records of a review, under the name they were first given
REVIEW_STARTED, REVIEW_ENDED = "final_review.started", "final_review.ended"
#: every job a Workspace records the start of
JOBS = (
    Job("a run of the locked plan", "execution.run_started",
        ("execution.run_done", "execution.run_lost"), "execution.run_lost"),
    Job("the independent review", REVIEW_STARTED, (REVIEW_ENDED,), REVIEW_ENDED,
        names="attempt_id"),
    Job("a job on the data", "job.queued", ("job.finished", "job.failed"), "job.failed"),
    Job("the rehearsal of the plan", "design.dry_run_started",
        ("design.dry_run", "design.dry_run_lost"), "design.dry_run_lost"),
)  # fmt: skip


def held_jobs(app_state) -> set[str]:
    """The jobs this process runs, by id, those of every kind (``WorkspaceKind.jobs``)."""
    of = [k.jobs for k in kinds.registry().values() if k.jobs is not None]
    return {job for jobs in of for job in jobs(app_state)}


async def end_lost_jobs(app_state) -> list[StudyRecord]:
    """End on the record every job that started, has no end and is not held by this process: the
    starts of those ended. One rule for every kind of job, so none is waited for that nobody
    does."""
    from management.workspace.review import reading

    held = held_jobs(app_state) | reading
    lost = []
    for job in JOBS:
        async with app_state.session_factory() as db:
            starts = list(
                await db.scalars(
                    select(StudyRecord)
                    .where(StudyRecord.kind == job.started)
                    .order_by(StudyRecord.seq)
                )
            )
            ended = set(
                await db.scalars(
                    select(StudyRecord.payload[job.names].as_string()).where(
                        StudyRecord.kind.in_(job.ended),
                        StudyRecord.workspace_id.in_({row.workspace_id for row in starts}),
                    )
                )
            )
        for row in starts:
            name = row.payload.get(job.names) or str(row.id)
            if name in ended or name in held:
                continue
            async with study_writes(app_state, row.workspace_id) as db:
                await append_record(
                    db, row.workspace_id, kind=job.lost, actor_kind="platform",
                    actor_user_id=row.actor_user_id, object_id=row.object_id,
                    object_kind=row.object_kind,
                    payload={**row.payload, job.names: name, "state": "interrupted",
                             "reason": RESTARTED, "stopped_by": "restart",
                             "error": "the server restarted before it ended",
                             "summary": f"The server restarted and cut off {job.what}."},
                )  # fmt: skip
            lost.append(row)
    return lost


async def _start_again(app_state, lost: list[StudyRecord]) -> None:
    """Each kind starts again what the platform had started by itself (``restarted``), in the Run
    it was started in."""
    by_workspace: dict[UUID, list[StudyRecord]] = {}
    async with app_state.session_factory() as db:
        # what Execution does after its runs (the reading, its review) has no start on the
        # record: it reads what is due, unless a turn about to go on does that at its end
        recent = await db.scalars(
            select(StudyRecord)
            .where(
                StudyRecord.kind == "execution.run_started",
                StudyRecord.created_at >= datetime.now(UTC) - timedelta(seconds=LIMIT_LONGEST),
            )
            .order_by(StudyRecord.seq)
        )
        for row in recent:
            if row.workspace_id not in going_on:
                by_workspace[row.workspace_id] = [row]
    for row in lost:
        by_workspace.setdefault(row.workspace_id, []).append(row)
    for workspace_id, rows in by_workspace.items():
        async with study_reads(app_state, workspace_id) as db:
            workspace = await db.get(Workspace, workspace_id)
            run = await runs.open_run(db, workspace_id)
        again = kinds.kind_of(workspace.kind).restarted
        rows = [r for r in rows if run and r.payload.get("run_id") in (None, run.id)]
        if again is None or not rows:
            continue
        try:
            await again(app_state, workspace, rows)
        except Exception as error:  # noqa: BLE001 - one Workspace never stops the server's start
            logger.warning("work cut off did not start again: %s", type(error).__name__)


async def recover(app_state) -> int:
    """End the jobs and the turns an earlier process of the server left running and go on with
    them; the count of the turns. One process serves the Workspaces, so none of its work runs yet
    when this is called."""
    jobs = await end_lost_jobs(app_state)
    if jobs:
        logger.info("ended %s jobs an earlier start left running", len(jobs))
    await _end_turns_under(app_state)
    turns = await _recover_turns(app_state)
    await _start_again(app_state, jobs)
    return turns


async def _end_turns_under(app_state) -> None:
    """End on the record the turns of a critic or a reader that the restart cut off: they have no
    session of their own, so nothing goes on with them; who asked for them does."""
    async with app_state.session_factory() as db:
        starts = list(
            await db.scalars(
                select(StudyRecord)
                .where(
                    StudyRecord.kind == TURN_STARTED,
                    StudyRecord.payload["role"].as_string().in_((Role.CRITIC, Role.READER)),
                )
                .order_by(StudyRecord.seq)
            )
        )
        over = set(
            await db.scalars(
                select(StudyRecord.payload["turn_id"].as_string()).where(
                    StudyRecord.kind == TURN_FINISHED,
                    StudyRecord.workspace_id.in_({row.workspace_id for row in starts}),
                )
            )
        )
        over |= set(await db.scalars(select(AgentSession.turn_id)))  # ``_recover_turns`` has them
    for row in starts:
        turn = row.payload["turn_id"]
        if turn in over:
            continue
        async with study_writes(app_state, row.workspace_id) as db:
            await append_record(
                db, row.workspace_id, kind=TURN_FINISHED, actor_kind="platform",
                actor_user_id=row.actor_user_id,
                payload={"v": VERSION, "type": TURN_FINISHED, "turn_id": turn,
                         "role": row.payload["role"], "status": "interrupted",
                         "reason": RESTARTED, "summary": FINISHED["interrupted"]},
            )  # fmt: skip


async def _recover_turns(app_state) -> int:
    from management.workspace.turns import memory_of, scoped

    async with app_state.session_factory() as db:
        lost = list(await db.scalars(select(AgentSession).where(AgentSession.status == "running")))
        since = datetime.now(UTC) - timedelta(seconds=LIMIT_LONGEST)
        ends = list(
            await db.scalars(
                select(StudyRecord)
                .where(
                    StudyRecord.kind == TURN_FINISHED,
                    StudyRecord.created_at >= since,
                    StudyRecord.payload["status"].as_string().in_(CUT),
                    StudyRecord.payload["role"].as_string() == Role.ASSISTANT.value,
                )
                .order_by(StudyRecord.seq)
            )
        )
        # a turn that waited to go on (a usage limit, a try after a cut) waits on: ``_resume``
        # leaves it when more came since
        waiting = {row.workspace_id: row.payload.get("session_id") for row in ends}
        found = [await db.get(AgentSession, UUID(i)) for i in waiting.values() if i]
    busy = {session.workspace_id for session in lost}
    for session in found:
        if (
            session is not None
            and session.workspace_id not in busy
            and session.created_by is not None
            and not scoped(session)
        ):
            resume(app_state, session.workspace_id, session.id, session.created_by)
    for session in lost:
        main = session.role == Role.ASSISTANT and not scoped(session) and session.created_by
        at = await goes_on(app_state, session.workspace_id, None) if main else None
        async with study_writes(app_state, session.workspace_id) as db:
            row = await db.get(AgentSession, session.id)
            ended = await db.scalar(
                select(StudyRecord.id).where(
                    StudyRecord.workspace_id == row.workspace_id,
                    StudyRecord.kind == TURN_FINISHED,
                    StudyRecord.payload["turn_id"].as_string() == row.turn_id,
                    StudyRecord.payload["status"].as_string() != "waiting_approval",
                )
            )
            # a call that waited for the researcher still waits, on its saved state
            waits = row.run_state is not None
            row.status = "waiting_approval" if waits else "idle"
            unread = [] if ended is not None else await _unread(db, row)
            if waits and unread:
                wait_with(row, unread)
            if ended is None and not waits:
                await append_record(
                    db, row.workspace_id, kind=TURN_FINISHED, actor_kind="platform",
                    actor_user_id=row.created_by,
                    payload={"v": VERSION, "type": TURN_FINISHED, "turn_id": row.turn_id,
                             "session_id": str(row.id), "role": row.role,
                             "status": "interrupted", "reason": RESTARTED, "resume_at": at,
                             "summary": FINISHED["interrupted"]},
                )  # fmt: skip
        if unread and not waits:
            await memory_of(app_state, session.id).add_items(
                [{"role": "user", "content": text} for text in unread]
            )
        if main and not waits:
            resume(app_state, session.workspace_id, session.id, session.created_by)
    return len(lost)


# ---- a request between Workspaces --------------------------------------------------------------


async def _waiting(db, data: dict, request_id: str) -> bool:
    """Whether the Workspace that sent the request (its ``data``) still waits for its answer."""
    asked = await requests.sent_by(db, UUID(data["from_workspace_id"]))
    return request_id in asked and asked[request_id].state == "waiting"


async def _untold(db, workspace: Workspace) -> list[tuple[str, str, UUID | None]]:
    """What the assistant was not told yet, oldest first: (the record, its text, who acts)."""
    rows = list(
        await db.scalars(
            select(StudyRecord)
            .where(
                StudyRecord.workspace_id == workspace.id,
                StudyRecord.kind.in_(
                    (
                        "object.proposed",
                        ANSWERED,
                        requests.DECIDED,
                        TOLD,
                        NEWER_DATA,
                        "ask.resolved",
                    )
                ),
                (StudyRecord.kind != "object.proposed")
                | StudyRecord.object_kind.in_(objects.REQUEST_KINDS),
            )
            .order_by(StudyRecord.seq)
        )
    )
    told = {str(x) for r in rows if r.kind == TOLD for x in r.payload["records"]}
    out = []
    since: list[str] = []
    for row in rows:
        if row.kind == "ask.resolved":
            if any(kind == ANSWERED for kind, _ in out) and row.payload.get("answer"):
                since.append(f"- {row.payload['question']} {row.payload['answer']}")
            continue
        if row.kind == TOLD or str(row.id) in told:
            continue
        if row.kind == ANSWERED:
            shape = (
                DONE_TEXT if row.payload["done"]
                else NOT_DONE_LOCKED_TEXT if workspace.kind == "execution"
                else NOT_DONE_TEXT
            )  # fmt: skip
            text = shape.format(id=row.payload["request_id"], text=row.payload["text"])
        elif row.kind == requests.DECIDED:
            if row.payload.get("status") != "rejected":
                continue  # an approved one still waits for its answer
            shape = NOT_DONE_LOCKED_TEXT if workspace.kind == "execution" else NOT_DONE_TEXT
            asked = next(r["id"] for r in row.refs if r["kind"] != "workspace")
            text = shape.format(id=asked, text="a person of that Workspace said no to it.")
        elif row.kind == NEWER_DATA:
            text = row.payload["text"]
        else:
            data = row.payload["data"]
            if not await _waiting(db, data, row.object_id):
                continue
            source = await db.get(Workspace, UUID(data["from_workspace_id"]))
            text = ASKED_TEXT.format(
                name=source.name if source else "(removed)", id=row.object_id,
                what=data["message"], why=data.get("why") or "not said",
            )  # fmt: skip
        out.append((row.kind, (str(row.id), text, row.actor_user_id)))
    items = [item for _, item in out]
    if since:
        record, text, user_id = items[-1]
        items[-1] = (record, f"{text}\n\n{SINCE_TEXT.format(said=chr(10).join(since))}", user_id)
    return items


async def _deliver(app_state, workspace_id: UUID) -> None:
    # one at a time: a turn that ends at once must not be told the same again
    async with _telling.setdefault(workspace_id, asyncio.Lock()):
        await _tell(app_state, workspace_id)


async def _tell(app_state, workspace_id: UUID) -> None:
    from management.workspace.turns import free_session, start

    async with study_writes(app_state, workspace_id) as db:
        workspace = await db.get(Workspace, workspace_id, with_for_update=True)
        if workspace is None or workspace.kind not in ("data", "question", "design", "execution"):
            return
        waiting = await _untold(db, workspace)
        user_id = next((u for _, _, u in waiting if u is not None), None)
        if user_id is None:
            return
        session = await free_session(db, app_state, workspace_id, user_id)
        if session is None:
            return  # told when that turn ends
    text = "\n\n".join(t for _, t, _ in waiting)
    if workspace.kind == "execution":
        async with study_reads(app_state, workspace_id) as db:
            opened = await db.scalar(
                select(StudyRecord.id).where(
                    StudyRecord.workspace_id == workspace_id,
                    StudyRecord.kind == "execution.seal_opened",
                ).limit(1)
            )  # fmt: skip
        if opened is not None:
            text += OPENED
    await start(app_state, workspace, session, user_id, text, title="Request")
    async with study_writes(app_state, workspace_id) as db:
        await append_record(
            db, workspace_id, kind=TOLD, actor_kind="platform", actor_user_id=user_id,
            payload={"records": [i for i, _, _ in waiting],
                     "summary": "The assistant was given what another Workspace sent."},
        )  # fmt: skip


def deliver(app_state, workspace_id: UUID) -> None:
    """Give the assistant of the Workspace what other Workspaces sent it, once it is free."""
    _spawn(_deliver(app_state, workspace_id), "a request between Workspaces")


def once_answered(app_state, workspace_id: UUID, settle):
    """The settle hook of a turn that another Workspace's request started: once each request it
    was given has its answer the turn may end, as the request says; before that, ``settle``."""

    async def check() -> str | None:
        async with study_reads(app_state, workspace_id) as db:
            turn = await db.scalar(
                select(StudyRecord)
                .where(
                    StudyRecord.workspace_id == workspace_id, StudyRecord.kind == "turn.started",
                    StudyRecord.payload["role"].as_string() == Role.ASSISTANT.value,
                )
                .order_by(StudyRecord.seq.desc())
                .limit(1)
            )  # fmt: skip
            text = str((turn.payload if turn else {}).get("text") or "")
            asked = REQUEST_ID.findall(text) if text.startswith("[platform]") else []
            made = [await objects.creation(db, turn.study_id, i, 1) for i in asked]
            left = [
                r for r in made
                if r is not None and await _waiting(db, r.payload["data"], r.object_id)
            ]  # fmt: skip
        if asked and not left:
            return None
        told = None if settle is None else settle()
        return await told if inspect.isawaitable(told) else told

    return check


def toolkit(context) -> list[ToolSpec]:
    """``answer_request``, for the assistants other Workspaces ask."""

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Answer a request")
    async def answer_request(request_id: str, done: bool, answer: str) -> Result:
        """Answer a request another Workspace sent to this one. ``done``: the work is made and its
        new version is handed on, or asked to be. False when it cannot be done here. ``answer``:
        what was found or changed, or what is missing; it goes to who asked."""
        text = answer.strip()
        if not text:
            raise Refused("say what was found or changed, or what is missing")
        label = f"{context.role}:{context.model}"
        async with study_writes(context.app_state, context.workspace_id) as db:
            row = await objects.creation(db, context.study_id, request_id, 1)
            if (
                row is None
                or row.workspace_id != context.workspace_id
                or row.object_kind not in objects.REQUEST_KINDS
            ):
                raise Refused("no request with that id came to this Workspace: its id stands in "
                              "the message that brought it")  # fmt: skip
            before = await objects.status_of(db, context.study_id, request_id, 1)
            try:
                # decided before (by a person, or "not done" and done since): the asker still
                # gets the answer
                if before == "proposed":
                    await objects.transition(
                        db, context.study_id, request_id, 1, "approved" if done else "rejected",
                        actor_kind="agent", actor_user_id=context.user_id, actor_label=label,
                    )  # fmt: skip
            except APIError as error:
                raise Refused(error.message) from error
            source_id = UUID(row.payload["data"]["from_workspace_id"])
            await append_record(
                db, source_id, kind=ANSWERED, actor_kind="agent",
                actor_user_id=context.user_id, actor_label=label,
                payload={"request_id": request_id, "done": done, "text": text,
                         "summary": f"A request was answered: {text[:200]}"},
                refs=[objects.ref(row.object_kind, request_id, 1)],
            )  # fmt: skip
        deliver(context.app_state, source_id)
        return Result({"answered": request_id, "done": done}, words=["answered", request_id])

    return [answer_request]
