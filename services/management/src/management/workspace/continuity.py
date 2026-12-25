"""What keeps the work going when no person is there to say so.

- ``resume``: a turn cut off by the model's provider, a restart of the server or the safety net of
  model calls goes on by itself, a few times and later each time.
- ``recover``: at the start of the server, a turn its process took with it is ended on the record
  and its session given back, so a Workspace is never left busy with no turn.
- ``deliver``: a request between Workspaces, and its answer, reach the assistant that can act on
  them. What a person decides (approvals, the link to the next Workspace) is not touched."""

import asyncio
import inspect
import logging
import re
from contextlib import contextmanager
from uuid import UUID

from logos_agent import Refused, Result, Role, ToolSpec, tool
from logos_agent.events import FINISHED, TURN_FINISHED, VERSION
from sqlalchemy import select

from management.core.errors import APIError
from management.workspace import objects, runs
from management.workspace.models import AgentSession, StudyRecord, Workspace
from management.workspace.record import append_record, study_reads, study_writes
from management.workspace.run_scope import finished_run, requested_run, selected_run_id
from management.workspace.session_scope import current_sessions, session_is_current

logger = logging.getLogger(__name__)

#: The ends of a turn that did not come from the work or from a person.
CUT = ("interrupted", "incomplete")
#: How long each try waits, in seconds; after the last one the turn waits for the researcher.
DELAYS = (15.0, 60.0, 180.0)
RESUME = "[platform] The turn before was cut off, not finished. Go on from where it stopped."
#: Why a turn was cut off when the server stopped under it.
RESTARTED = "server_restarted"

#: An answer to a request, in the records of the Workspace that asked.
ANSWERED = "request.answered"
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

_tasks: set[asyncio.Task] = set()
_telling: dict[UUID, asyncio.Lock] = {}


@contextmanager
def _in_run(workspace_id: UUID, run_id: str | None):
    """Read and write as the Run ``run_id`` of the Workspace; None: outside any Run, where what
    comes from another Workspace is recorded."""
    token = requested_run.set((workspace_id, run_id) if run_id else None)
    try:
        yield
    finally:
        requested_run.reset(token)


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


async def ends_of(db, workspace_id: UUID) -> list[StudyRecord]:
    """The latest ends of the assistant's turns, the last first."""
    return list(
        await db.scalars(
            select(StudyRecord)
            .where(
                StudyRecord.workspace_id == workspace_id,
                StudyRecord.kind == TURN_FINISHED,
                StudyRecord.payload["role"].as_string() == Role.ASSISTANT.value,
            )
            .order_by(StudyRecord.seq.desc())
            .limit(len(DELAYS) + 1)
        )
    )


def _in_a_row(ends: list[StudyRecord]) -> int:
    count = 0
    for row in ends:
        if row.payload.get("status") not in CUT:
            break
        count += 1
    return count


def gave_up(ends: list[StudyRecord]) -> bool:
    """Whether the last turn was cut off once more than it is gone on with by itself."""
    return _in_a_row(ends) > len(DELAYS)


async def _resume(app_state, workspace_id: UUID, session_id: UUID, user_id: UUID) -> None:
    from management.workspace.design.assistant import start

    async with study_reads(app_state, workspace_id) as db:
        ends = await ends_of(db, workspace_id)
    tries = _in_a_row(ends)
    if not 0 < tries <= len(DELAYS):
        return
    await asyncio.sleep(DELAYS[tries - 1])
    async with study_reads(app_state, workspace_id) as db:
        latest = await ends_of(db, workspace_id)
        session = await db.get(AgentSession, session_id)
        workspace = await db.get(Workspace, workspace_id)
        # the researcher may have gone on, or closed the Run, meanwhile
        if (
            latest[0].id != ends[0].id
            or session is None
            or session.status != "idle"
            or not await session_is_current(db, workspace_id, session_id)
            or await runs.open_run(db, workspace_id) is None
        ):
            return
    try:
        await start(app_state, workspace, session, user_id, RESUME)
    except APIError:
        # no model or no budget: it waits for a person now, not for the next try
        from management.workspace import attention

        attention.watch(app_state, workspace_id, session.run_id, given_up=True)
        raise


def resume(app_state, workspace_id: UUID, session_id: UUID, user_id: UUID) -> None:
    """Go on with the turn that was cut off, unless it was cut off too many times in a row."""
    _spawn(_resume(app_state, workspace_id, session_id, user_id), "a turn cut off")


async def recover(app_state) -> int:
    """End the turns an earlier process of the server left running and go on with them. One
    process serves the Workspaces, so none of its turns runs yet when this is called."""
    async with app_state.session_factory() as db:
        lost = list(await db.scalars(select(AgentSession).where(AgentSession.status == "running")))
        # a Run that ended takes no more records: only its session is given back
        closed = {
            s.id for s in lost
            if s.run_id and await finished_run(db, s.workspace_id, s.run_id)
        }  # fmt: skip
    count = 0
    for session in lost:
        try:
            run_id = None if session.id in closed else session.run_id
            with _in_run(session.workspace_id, run_id):
                await _recover(app_state, session, session.id in closed)
            count += 1
        except Exception as error:  # noqa: BLE001 - one Workspace must not keep the server down
            logger.warning("a lost turn was not ended: %s", type(error).__name__)
    return count


async def _recover(app_state, session: AgentSession, closed: bool) -> None:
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
        if ended is None and not waits and not closed:
            await append_record(
                db, row.workspace_id, kind=TURN_FINISHED, actor_kind="platform",
                actor_user_id=row.created_by,
                payload={"v": VERSION, "type": TURN_FINISHED, "turn_id": row.turn_id,
                         "role": row.role, "status": "interrupted", "reason": RESTARTED,
                         "summary": FINISHED["interrupted"]},
            )  # fmt: skip
    if (
        not waits
        and not closed
        and session.role == Role.ASSISTANT
        and session.design_id is None
        and session.created_by is not None
    ):
        resume(app_state, session.workspace_id, session.id, session.created_by)


# ---- a request between Workspaces --------------------------------------------------------------


async def _untold(
    db, workspace: Workspace, run_id: str | None = None
) -> list[tuple[str, str, UUID | None]]:
    """What the assistant of the Run ``run_id`` was not told yet, oldest first: (the record, its
    text, who acts). What another Workspace asked is recorded outside any Run; an answer goes to
    the Run that asked."""
    rows = list(
        await db.scalars(
            select(StudyRecord)
            .where(
                StudyRecord.workspace_id == workspace.id,
                StudyRecord.kind.in_(("object.proposed", ANSWERED, TOLD, "ask.resolved")),
                (StudyRecord.kind != "object.proposed")
                | StudyRecord.object_kind.in_(objects.REQUEST_KINDS),
            )
            .order_by(StudyRecord.seq)
            .execution_options(include_all_runs=True)
        )
    )
    told = {str(x) for r in rows if r.kind == TOLD for x in r.payload["records"]}
    out = []
    since: list[str] = []
    for row in rows:
        asker = row.payload.get("run_id") if row.kind == ANSWERED else None
        if row.run_id not in (None, run_id) or asker not in (None, run_id):
            continue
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
        else:
            with _in_run(workspace.id, None):
                status = await objects.status_of(db, row.study_id, row.object_id, row.version)
            if status != "proposed":
                continue
            data = row.payload["data"]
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


async def _deliver(app_state, workspace_id: UUID, run_id: str | None = None) -> None:
    if run_id is not None:  # this task's own context
        requested_run.set((workspace_id, run_id))
    # one at a time: a turn that ends at once must not be told the same again
    async with _telling.setdefault(workspace_id, asyncio.Lock()):
        await _tell(app_state, workspace_id)


async def _tell(app_state, workspace_id: UUID) -> None:
    from management.workspace.design.assistant import start

    async with study_writes(app_state, workspace_id) as db:
        workspace = await db.get(Workspace, workspace_id, with_for_update=True)
        if workspace is None or workspace.kind not in ("data", "question", "design", "execution"):
            return
        run_id = await selected_run_id(db, workspace_id)
        if run_id is None:  # all work is a Run's: told once one is open
            return
        requested_run.set((workspace_id, run_id))  # the turn stays in this Run
        waiting = await _untold(db, workspace, run_id)
        user_id = next((u for _, _, u in waiting if u is not None), None)
        if user_id is None:
            return
        query = select(AgentSession).where(
            AgentSession.workspace_id == workspace_id,
            AgentSession.role == Role.ASSISTANT,
            AgentSession.design_id.is_(None),
        )
        query = await current_sessions(db, workspace_id, query)
        sessions = list(await db.scalars(query.order_by(AgentSession.created_at.desc())))
        if any(s.status != "idle" for s in sessions):
            return  # told when that turn ends
        session = next((s for s in sessions if s.created_by == user_id), None)
        if session is None:
            session = AgentSession(
                workspace_id=workspace_id, run_id=run_id, role=Role.ASSISTANT, status="idle",
                created_by=user_id,
            )  # fmt: skip
            db.add(session)
            await db.flush()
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


def deliver(app_state, workspace_id: UUID, run_id: str | None = None) -> None:
    """Give the assistant of the Workspace what other Workspaces sent it, once it is free.
    ``run_id``: the Run it is for; None: the open one."""
    work = _deliver(app_state, workspace_id, run_id) if run_id else _deliver(app_state, workspace_id)
    _spawn(work, "a request between Workspaces")


async def _asking_run(db, source_id: UUID, request_id: str) -> str | None:
    """The Run of the Workspace that sent the request, or None when it was sent outside one."""
    rows = await db.scalars(
        select(StudyRecord)
        .where(StudyRecord.workspace_id == source_id, StudyRecord.kind == "request.sent")
        .order_by(StudyRecord.seq.desc())
        .execution_options(include_all_runs=True)
    )
    return next((r.run_id for r in rows if any(x["id"] == request_id for x in r.refs)), None)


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
            with _in_run(workspace_id, None):
                left = [
                    i for i in asked
                    if await objects.status_of(db, turn.study_id, i, 1) == "proposed"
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
        text = answer.strip()[:2000]
        if not text:
            raise Refused("say what was found or changed, or what is missing")
        label = f"{context.role}:{context.model}"
        # the request stands outside any Run, whichever Run answers it
        with _in_run(context.workspace_id, None):
            async with study_writes(context.app_state, context.workspace_id) as db:
                row = await objects.creation(db, context.study_id, request_id, 1)
                if (
                    row is None
                    or row.workspace_id != context.workspace_id
                    or row.object_kind not in objects.REQUEST_KINDS
                ):
                    raise Refused("no request with that id came to this Workspace")
                before = await objects.status_of(db, context.study_id, request_id, 1)
                try:
                    # decided before (by a person, or "not done" and done since): the asker still
                    # gets the answer
                    if before == "proposed":
                        await objects.transition(
                            db, context.study_id, request_id, 1,
                            "approved" if done else "rejected", actor_kind="agent",
                            actor_user_id=context.user_id, actor_label=label,
                        )  # fmt: skip
                except APIError as error:
                    raise Refused(error.message) from error
                source_id = UUID(row.payload["data"]["from_workspace_id"])
                run_id = await _asking_run(db, source_id, request_id)
                ended = run_id is not None and await finished_run(db, source_id, run_id)
                payload = {"request_id": request_id, "done": done, "text": text,
                           "summary": f"A request was answered: {text[:200]}"}  # fmt: skip
                if run_id is not None:
                    payload["run_id"] = run_id
                with _in_run(source_id, None if ended else run_id):
                    await append_record(
                        db, source_id, kind=ANSWERED, actor_kind="agent",
                        actor_user_id=context.user_id, actor_label=label, payload=payload,
                        refs=[objects.ref(row.object_kind, request_id, 1)],
                    )  # fmt: skip
        if not ended:  # the Run that asked is over: the answer only stays on the record
            deliver(context.app_state, source_id, *([run_id] if run_id else []))
        return Result({"answered": request_id, "done": done}, words=["answered", request_id])

    return [answer_request]
