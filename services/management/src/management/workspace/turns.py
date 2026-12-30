"""Agent turns in a Workspace, run in the background.

A turn uses only the tools of its Workspace's kind (``app.state.workspace_toolkits``, kind →
factory of tools) and ``read_input``, which reads the Workspace's own objects and the pinned
versions of its inputs, and nothing else of the Study. Each event of the turn goes into the Study
Record before it is sent (``StudyRecordPort``); the live text goes to the open streams only.

The models come from the Workspace's configuration (``configuration.model_of``); with no critic
model, or the assistant's own, the critic does not run and the record says so.

A turn spends the project's model budget through ``app.state.workspace_spending`` (``Spending``,
wired by the app: this layer may not import research, which keeps the budget). Before a turn,
``ensure_turn_allowed`` refuses it with the budget's own errors; its ``usage`` event is booked
in the cost ledger, in the transaction that writes the event, and sent to monitoring.
"""

import asyncio
import json
import logging
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID, uuid4

from agents.extensions.memory import SQLAlchemySession
from logos_agent import (
    Refused,
    Result,
    Role,
    Runtime,
    SkillSource,
    ToolSpec,
    tool,
)
from logos_agent.events import (
    APPROVAL_REQUESTED,
    FINISHED,
    MESSAGE_DONE,
    PLAN_UPDATED,
    TOOL_FINISHED,
    TOOL_STARTED,
    TURN_FINISHED,
    TURN_STARTED,
    USAGE,
)
from logos_agent.events import VERSION as EVENTS_VERSION
from logos_agent.framing import RULE as OUTSIDE_TEXT
from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.core.responses import request_id_context
from management.core.telemetry import emit
from management.datasets.personal_columns import NOT_SENT_AGAIN, shown
from management.workspace import (
    attention,
    configuration_proposal,
    continuity,
    intake,
    kinds,
    objects,
    products,
    show,
    tutor,
    walk,
)
from management.workspace import context as context_engine
from management.workspace import phases as phase_service
from management.workspace import review as reviews
from management.workspace.ask import blocked_of
from management.workspace.configuration import EXPLAIN, agent_model, in_use
from management.workspace.exposure import (
    EXPOSURE,
    STRICT,
    ScopedDisclosure,
    columns_read,
    exposure,
    may_see,
    personal_now,
    study_columns,
)
from management.workspace.models import AgentSession, StudyRecord, Workspace
from management.workspace.record import (
    CAUSATION,
    CORRELATION,
    SEAL_DECIDED,
    Actor,
    append_record,
    core_id,
    hub_of,
    study_reads,
    study_writes,
)
from management.workspace.record import (
    object_id as record_object_id,
)
from management.workspace.run_scope import data_floor, requested_run, selected_run_id
from management.workspace.runs import (
    Starter,
    ensure_open,
    instructions_for,
    may_work,
    open_run,
    runs_of,
    turn_key,
)
from management.workspace.session_scope import current_sessions, session_is_current
from management.workspace.settled import for_a_critic
from management.workspace.skill_context import skill_source

logger = logging.getLogger("management.workspace.turns")

#: What every agent of a Workspace is told, the one at work and the tutor alike.
INSTRUCTIONS_COMMON = (
    "Use only your tools. You may read this Workspace's objects and the pinned versions of its "
    "inputs, nothing else. " + OUTSIDE_TEXT
)
INSTRUCTIONS = (
    f"You are the agent of one Workspace of a research Study. {INSTRUCTIONS_COMMON} What you state"
    " as found rests on the record: write it there with its evidence before you tell it. Each "
    "step of yours is slow: make the calls that do not depend on one another in one step, with "
    "run_together, and give a tool that takes a list every item you have ready. Every word you "
    "write takes time: on the record and in a tool's arguments cite evidence by its id or ref, "
    "and never quote again what the record already holds. When the researcher must choose, say "
    "what you recommend. Decide a matter of method yourself, say it in one line and let them "
    "object."
)
#: What an assistant is told of the points of the independent review it reads.
RECHECK = (
    "answer the points it asks (answer_review), each checked first against the source, the data or "
    "a fresh check. The reviewer may be wrong, and so may you."
)
#: Where a turn's text goes on after the summary of an unfinished turn (``continuation``):
#: the researcher's words follow it.
NOW_SAYS = "The researcher now says: "
#: the tool of the data agent that reads what was decided so far
STUDY_RECORD = "study_record"
#: how long the end of a turn waits, in seconds, between tries to write it
END_WAITS = (1.0, 5.0, 15.0)


def reasons_of(context) -> Any:
    """What marks, on a card, the numbers of its reasons that no record gives (``show.marked``)."""

    async def read(about: Any) -> Any:
        if not isinstance(about, dict) or not about.get("evidence"):
            return about
        marked = await show.marked(context.app_state, context.workspace_id, about["evidence"])
        return {**about, "evidence": marked}

    return read


@dataclass(frozen=True)
class Spending:
    """The project's budget, as the research layer keeps it: ``ensure_within_budget(db,
    project_id)`` raises once the month's enforced limit is spent, ``frozen(db, project_id)`` and
    ``frozen_error()`` refuse work while the budget account is frozen, and ``record_usage``
    books a turn's running totals (``cost_ledger.record_workspace_usage``), sending the budget
    alerts and freezing the account past its cap. ``record_explore`` books one request of
    Explore (``cost_ledger.record_explore_usage``)."""

    ensure_within_budget: Callable[..., Awaitable[None]]
    frozen: Callable[..., Awaitable[bool]]
    frozen_error: Callable[[], Exception]
    record_usage: Callable[..., Awaitable[None]]
    record_explore: Callable[..., Awaitable[None]]


def spending_of(app_state) -> Spending:
    return app_state.workspace_spending


async def ensure_turn_allowed(app_state, db, project_id: UUID) -> None:
    """Refuse a turn once the project spent its enforced monthly limit or its budget account is
    frozen. A turn holds no tokens beforehand, so the turn that crosses the limit is booked in
    full when it ends."""
    spending = spending_of(app_state)
    await spending.ensure_within_budget(db, project_id)
    if await spending.frozen(db, project_id):
        raise spending.frozen_error()


def budget_of(context: "WorkspaceContext") -> Callable[[], Awaitable[bool]]:
    """Whether the turn's budget is spent: the project's own check, read before each call of a
    tool (``Spending.ensure_within_budget`` refuses once the enforced limit is spent). The runtime
    pauses the turn on it; the assistant, the critic and the agents under it spend this one."""

    async def over() -> bool:
        spending = spending_of(context.app_state)
        async with study_reads(context.app_state, context.workspace_id) as db:
            try:
                await spending.ensure_within_budget(db, context.study_id)
            except APIError:
                return True
            return bool(await spending.frozen(db, context.study_id))

    return over


def scoped(session: AgentSession) -> bool:
    """Whether a session keeps to its own records: a researcher's tutor, or a
    conversation about one design (none is made now: it is kept to be read). The other
    sessions of a Workspace share its records, its plan and its Run."""
    return getattr(session, "design_id", None) is not None or session.role == Role.TUTOR


def _session_records(query, own_session_id: UUID | None):
    """The records of one scoped session, or (None) those of the Workspace's shared sessions."""
    if own_session_id is None:
        role = StudyRecord.payload["role"].as_string()
        return query.where(
            StudyRecord.payload["design_id"].as_string().is_(None),
            # a tutor's are its own; those of a reader under a call are no turn of the session, and
            # would push the assistant's out of the window a caller reads
            or_(role.is_(None), role.not_in((Role.TUTOR.value, Role.READER.value))),
        )
    return query.where(StudyRecord.payload["session_id"].as_string() == str(own_session_id))


async def continuation(
    app_state,
    workspace_id: UUID,
    text: str,
    running: frozenset[str] = frozenset(),
    *,
    own_session_id: UUID | None = None,
) -> str:
    """``text``, or ``text`` after a summary of the turn before when it ended ``incomplete`` or
    was ``interrupted`` (it started, never finished and is not among the ``running`` ones: its
    process died): what it did (title and why of each call, how each ended), what it had
    started and not finished, and the runs it made (``Run``, reused by their hash). The agent
    has no memory of the turn: this summary, built from the Study Record, is all it gets."""
    query = select(StudyRecord.kind, StudyRecord.payload).where(
        StudyRecord.workspace_id == workspace_id,
        StudyRecord.kind.in_(("turn.started", "turn.finished", "tool.started", "tool.finished")),
    )
    query = _session_records(query, own_session_id)
    async with study_reads(app_state, workspace_id) as db:
        query = query.where(StudyRecord.seq > await data_floor(db, workspace_id))
        rows = (await db.execute(query.order_by(StudyRecord.seq.desc()).limit(400))).all()
    rows.reverse()
    turn_id = next(
        (
            r.payload.get("turn_id")
            for r in reversed(rows)
            if r.kind == "turn.started"
            and r.payload.get("turn_id") not in running
            # a critic works beside the assistant: theirs are not the turn before
            and r.payload.get("role") != Role.CRITIC
        ),
        None,
    )
    if turn_id is None:
        return text
    mine = [r for r in rows if r.payload.get("turn_id") == turn_id]
    ends = [r.payload.get("status") for r in mine if r.kind == "turn.finished"]
    status = ends[-1] if ends else "interrupted"
    if status not in ("incomplete", "interrupted"):
        return text
    asked = next((r.payload.get("text") for r in mine if r.kind == "turn.started"), None)
    started: dict[str, dict] = {}
    ended: dict[str, str] = {}
    for r in mine:
        call = str(r.payload.get("call_id"))
        if r.kind == "tool.started":
            started[call] = r.payload
        elif r.kind == "tool.finished":
            ended[call] = str(r.payload.get("status"))
    lines = [
        f"- {p.get('title') or p.get('tool')} ({p.get('why') or 'no reason given'}): "
        + ended.get(call, "started, not finished")
        for call, p in started.items()
    ]
    done = "\n".join(lines) or "- nothing yet"
    return (
        f"The turn before ended {status}. Your request then: "
        f"{asked or '(unknown)'}\nWhat it did:\n{done}\n"
        "What a finished call wrote stands. "
        f"Go on from here.\n\n{NOW_SAYS}{text}"
    )


async def book_usage(db, context: "WorkspaceContext", event: Mapping[str, Any]) -> None:
    """A ``usage`` event into the project's cost ledger and into monitoring. Its tokens are the
    SDK's running totals of the turn; only what is past the booked totals is charged."""
    await spending_of(context.app_state).record_usage(
        db,
        context.study_id,
        turn_key(event["turn_id"]),
        user_id=context.user_id,
        report=int(event.get("requests") or 0),
        role=str(event.get("role")),
        model=event.get("model"),
        input_tokens=int(event.get("input_tokens") or 0),
        output_tokens=int(event.get("output_tokens") or 0),
    )
    timing = event.get("timing") or {}
    emit(
        "agent.turn.completed",
        project_id=str(context.study_id),
        actor_id=str(context.user_id),
        duration_ms=timing.get("total_ms"),
        attributes={
            "model": event.get("model"),
            "role": event.get("role"),
            **{
                key: event.get(key)
                for key in (
                    "requests",
                    "input_tokens",
                    "output_tokens",
                    "cached_tokens",
                    "reasoning_tokens",
                )
            },
            **{
                key: timing.get(key)
                for key in ("model_ms", "tool_ms", "first_token_ms", "tokens_per_s")
            },
        },
    )


@dataclass
class WorkspaceContext:
    """What a toolkit gets: the Workspace and a way to write its objects."""

    app_state: Any
    workspace_id: UUID
    study_id: UUID
    kind: str
    user_id: UUID
    role: str
    model: str
    #: what the model may see (``exposure.scope_of``): ``open`` or ``strict``
    scope: str = STRICT
    #: the fewest rows a cell it sees may rest on, unless ``open`` (``exposure.may_see``)
    min_cell: int | None = None
    #: how its question Run reads the literature (``Settings.question_reading``)
    reading: str | None = None
    #: the plan an independent critic reads: its records are kept apart by it
    design_id: str | None = None
    session_id: UUID | None = None

    @property
    def disclosure(self) -> ScopedDisclosure:
        """The check of what its tools return to the model."""
        return ScopedDisclosure(self)

    async def create_object(
        self,
        *,
        object_kind: str,
        data: Mapping[str, Any],
        status: str = "committed",
        based_on=(),
        object_id: str | None = None,
    ) -> dict[str, Any]:
        """A new object, or a new version, of this Workspace; returns its ref."""
        async with study_writes(self.app_state, self.workspace_id) as db:
            workspace = await db.get(Workspace, self.workspace_id)
            row = await objects.create_object(
                db,
                workspace,
                object_kind=object_kind,
                data=data,
                status=status,
                actor_kind="agent",
                actor_user_id=self.user_id,
                actor_label=f"{self.role}:{self.model}",
                based_on=based_on,
                object_id=object_id,
            )
            return objects.ref(object_kind, row.object_id, row.version)


class StudyRecordPort:
    """The runtime's ``Record``: each event becomes one record of the Workspace."""

    def __init__(self, context: WorkspaceContext) -> None:
        self.context = context
        #: the ``turn.finished`` record of the last turn: what code writes from the turn's result
        #: names it as its cause (``record.caused_by``)
        self.finished: UUID | None = None
        #: the cause each call started under, given back when it finishes
        self._before: dict[str, UUID | None] = {}
        #: the arguments of each call under way: the exposure ledger reads the columns they name
        self._arguments: dict[str, Any] = {}

    async def append(self, event: Mapping[str, Any]) -> None:
        asked_in = CORRELATION.get() or request_id_context.get()
        if event.get("turn_id"):
            # every record of a turn shares its correlation: the turn
            CORRELATION.set(str(event["turn_id"]))
        payload = dict(event)
        if self.context.design_id is not None:
            payload["design_id"] = self.context.design_id
        if self.context.session_id is not None:
            payload["session_id"] = str(self.context.session_id)
        async with study_writes(self.context.app_state, self.context.workspace_id) as db:
            if event["type"] == TURN_STARTED and CAUSATION.get() is None and asked_in:
                # a critic is always asked for by something: by the code of a request, whose
                # last record of this Workspace is what asked
                if event.get("role") == str(Role.CRITIC):
                    CAUSATION.set(await _asked_by(db, self.context.workspace_id, asked_in))
            refs = event.get("refs") or []
            if event["type"] in (MESSAGE_DONE, APPROVAL_REQUESTED):
                # what its words name, so the screen shows a source and not a code
                said = json.dumps(event, ensure_ascii=False, default=str).replace("\\n", " ")
                refs = await objects.named_in(db, self.context.study_id, said)
            row = await append_record(
                db,
                self.context.workspace_id,
                kind=str(event["type"]),
                payload=payload,
                actor_kind="agent",
                actor_user_id=self.context.user_id,
                actor_label=f"{event.get('role')}:{event.get('model')}",
                refs=refs,
            )
            if event["type"] == TOOL_STARTED:
                # what the tool writes was caused by this call
                self._before[str(event.get("call_id"))] = CAUSATION.get()
                self._arguments[str(event.get("call_id"))] = event.get("arguments")
                CAUSATION.set(row.id)
            elif event["type"] == TOOL_FINISHED:
                CAUSATION.set(self._before.pop(str(event.get("call_id")), None))
            elif event["type"] == TURN_FINISHED:
                self.finished = row.id
            if event["type"] == USAGE:
                await book_usage(db, self.context, event)
            if event["type"] == TOOL_FINISHED:  # what reached the model: one line of the ledger
                sealed = await study_sealed(db, self.context.study_id)
                arguments = self._arguments.pop(str(event.get("call_id")), None)
                columns = (
                    columns_read(event, arguments, await study_columns(db, self.context.study_id))
                    if event.get("reads_outcome") is not False
                    else None
                )
                await append_record(
                    db,
                    self.context.workspace_id,
                    kind=EXPOSURE,
                    payload={
                        **exposure(event, self.context.scope, sealed, columns),
                        **(
                            {"session_id": payload["session_id"]} if "session_id" in payload else {}
                        ),
                    },
                    actor_kind="agent",
                    actor_user_id=self.context.user_id,
                    actor_label=f"{event.get('role')}:{event.get('model')}",
                    refs=event.get("refs") or [],
                )

    async def lookup(self, object_id: str) -> dict[str, Any] | None:
        async with study_reads(self.context.app_state, self.context.workspace_id) as db:
            return await objects.lookup(db, self.context.study_id, object_id)


async def _asked_by(db, workspace_id: UUID, correlation: str) -> UUID | None:
    """The last record of the Workspace written under ``correlation``: a request or a turn."""
    return await db.scalar(
        select(StudyRecord.id)
        .where(StudyRecord.workspace_id == workspace_id, StudyRecord.correlation_id == correlation)
        .order_by(StudyRecord.seq.desc())
        .limit(1)
    )


async def study_sealed(db, study_id: UUID) -> bool:
    found = await db.scalar(
        select(StudyRecord.id)
        .where(StudyRecord.study_id == study_id, StudyRecord.kind == SEAL_DECIDED)
        .limit(1)
        .execution_options(include_all_runs=True)
    )
    return found is not None


def _said_once(data: dict[str, Any]) -> dict[str, Any]:
    """A data publication as its reader is sent it: the contract and the product repeat its facts
    word for word (120 of 300 KB in a live study), so what they repeat is left out of them."""
    facts = data.get("facts")
    if not isinstance(facts, dict):
        return data
    kept = dict(data)
    contract = data.get("research_contract")
    if isinstance(contract, dict) and isinstance(contract.get("facts"), dict):
        own = {k: v for k, v in contract["facts"].items() if k not in facts or facts[k] != v}
        kept["research_contract"] = {**contract, "facts": own}
    product = data.get("product")
    if isinstance(product, dict) and product.get("exposure") == facts.get("looks"):
        kept["product"] = {k: v for k, v in product.items() if k != "exposure"}
    return kept


#: What ``read_input`` says in every Workspace.
READ_INPUT = """Read a source or an object by its id: a document (doc:), a decision or limitation
        (record:), a pinned input (input:…@version) or an object of this Workspace. With no id it
        lists every source you may read now, its status and why. A long document comes in parts and
        says where to go on: give its ``next_page`` as ``cursor`` and its ``start``; never take a
        part for the whole. ``also``: more ids to read in the same call, each unavailable one
        named with why."""
#: What it adds where the data handoff is read by topic.
BY_TOPIC = """

        The pinned data handoff opens with a short overview; ``topic`` reads one part of it:
        dictionary, profile, findings, analyses, patterns, transformations, candidates, constraints
        or exposure. ``query`` narrows the topic and ``cursor`` reads its next page.
        topic=publication is the whole of it, a very long text that stays in the conversation: the
        topics hold the same."""


def read_input_tool(context: WorkspaceContext, *, blind: bool = False) -> ToolSpec:
    """The one reader of a Workspace. ``blind``: a review that must not see the assistant's work
    reads the documents and the pinned inputs alone."""

    async def one(
        name: str,
        topic: str | None,
        query: str | None,
        cursor: int,
        start: int = 0,
    ) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
        """Resolve context locators without taking the lock twice."""
        project_doc = (
            name.startswith(context_engine.DOC) and len(name) == len(context_engine.DOC) + 12
        )
        if project_doc or name.startswith(context_engine.RECORD):
            result = await context_engine.read_source(
                context, name, max(1, cursor), start, blind=blind
            )
            return result.data, objects.ref("source", name, None), list(result.words)
        if blind and not name.startswith(context_engine.INPUT):
            raise Refused("A blind review reads the documents and the pinned inputs alone.")
        async with study_reads(context.app_state, context.workspace_id) as db:
            return *await read_object(db, name, topic, query, cursor), []

    async def read_object(db, name: str, topic: str | None, query: str | None, cursor: int):
        object_id = name
        wanted = None
        if name.startswith(context_engine.INPUT):
            object_id, _, number = name.removeprefix(context_engine.INPUT).rpartition("@")
            if not object_id or not number.isdecimal():
                raise Refused("use the context input ref, including its version")
            wanted = int(number)
        version = await objects.latest_version(db, context.study_id, object_id)
        if version is None and context.kind == "question" and wanted is None:
            workspace = await db.get(Workspace, context.workspace_id)
            run = await intake.current(db, workspace)
            if run is not None and core_id(object_id) == object_id:
                own = [UUID(r.id) for r in reversed(await runs_of(db, workspace.id))
                       if r.start_seq >= run.since]  # fmt: skip
                for scope in (*own, workspace.id):
                    candidate = record_object_id(object_id, scope)
                    if version := await objects.latest_version(db, context.study_id, candidate):
                        object_id = candidate
                        break
        if version is None and core_id(object_id) == object_id:  # the core id of an object here
            candidate = record_object_id(object_id, context.workspace_id)
            if version := await objects.latest_version(db, context.study_id, candidate):
                object_id = candidate
        if version is None:
            # the agent knows no id it was not shown: the refusal names what it may read
            known = await objects.readable(db, context.workspace_id)
            handed = None
            if context.kind == "question":
                workspace = await db.get(Workspace, context.workspace_id)
                for i in await intake.inputs(db, workspace):
                    made = await objects.creation(db, context.study_id, i.object_id, i.version)
                    if made is not None and made.object_kind == objects.DATA_HANDOFF:
                        handed = i.object_id
            if handed:
                raise Refused(
                    f"{object_id} is not an object by itself. If it is an item inside the data "
                    f"handoff, read it there with object_id {handed}, topic findings, patterns, "
                    f"analyses or transformations, and query {core_id(object_id)}"
                )
            settled = (
                f"What was decided so far is not an object: read it with `{STUDY_RECORD}`. "
                if context.kind == "data"
                else ""
            )
            raise Refused(
                f"no object {object_id!r}: object_id is an id, not a kind. {settled}"
                f"Newest id of each kind: {known or 'none yet'}. Findings, coverage, steps, "
                "documents and columns have their own tools."
            )
        first = await objects.creation(db, context.study_id, object_id, 1)
        if first is None:
            raise Refused(f"{object_id} has no first version on the record: read another id")
        if first.workspace_id != context.workspace_id or wanted is not None:
            workspace = await db.get(Workspace, context.workspace_id)
            pinned = [
                item
                for item in await intake.inputs(db, workspace)
                if item.object_id == object_id and (wanted is None or item.version == wanted)
            ]
            if not pinned:
                raise Refused(
                    "this object belongs to another Workspace and is not a pinned input; "
                    "only pinned inputs may be read: to read it, ask the researcher to pin it "
                    "(accept a link from that Workspace, or pin its version under this "
                    "Workspace's inputs)"
                )
            version = pinned[-1].version
        row = await objects.creation(db, context.study_id, object_id, version)
        if row is None:
            raise Refused(f"{object_id} has no version {version}: read it without a version")
        if row.object_kind == "question.proposedsources":
            raise Refused("Approve the proposed papers before citing them as evidence.")
        if context.kind == "question" and row.workspace_id == context.workspace_id:
            workspace = await db.get(Workspace, context.workspace_id)
            run = await intake.current(db, workspace)
            if run is not None and not run.holds(row.seq):
                raise Refused("This object was produced outside the current Research Run.")
        data = row.payload.get("data", {})
        if context.kind == "data":  # an item on a column of personal data: what it is, no more
            workspace = await db.get(Workspace, context.workspace_id)
            personal = await personal_now(db, workspace)
            hidden = personal.withheld
            on = data.get("columns") if isinstance(data.get("columns"), list) else []
            if not shown([{"columns": on}], hidden):
                data = {k: data.get(k) for k in ("id", "kind", "columns", "status")}
            if row.object_kind == "data.run" and not personal.may_go_again(data.get("columns")):
                kept = ("id", "columns", "execution_status", "output_status")
                data = {**{k: data.get(k) for k in kept}, "output": NOT_SENT_AGAIN}
            data = {k: shown(v, hidden) if k in ("recipe", "steps") and isinstance(v, list) else v
                    for k, v in data.items()}  # fmt: skip
        try:
            manifest = products.verified(row)
            read_package = kinds.kind_of(context.kind).read_package
            if read_package is not None and row.object_kind == "execution.package":
                workspace = await db.get(Workspace, context.workspace_id)
                facts = await read_package(db, workspace, object_id, version)
                return facts, objects.ref(row.object_kind, object_id, version)
            read_pinned = kinds.kind_of(context.kind).read_pinned
            if read_pinned is not None and row.object_kind == objects.DATA_HANDOFF:
                workspace = await db.get(Workspace, context.workspace_id)
                facts = await read_pinned(db, workspace, object_id, version, topic, query, cursor)
                if facts is not None:
                    return facts, objects.ref(row.object_kind, object_id, version)
                topic = None
        except APIError as error:
            raise Refused(str(error)) from error
        if topic is not None and row.object_kind == objects.DATA_HANDOFF:
            raise Refused(
                "topics are read in the Question Workspace: read the whole object without topic, "
                "or use this Workspace's own tools for its columns and limits"
            )
        if manifest is not None:
            data = {**data, "product": manifest}
        if row.object_kind == objects.DATA_HANDOFF:
            data = _said_once(data)
        if context.role == Role.CRITIC:
            data = for_a_critic(data)
        return data, objects.ref(row.object_kind, object_id, version)

    async def reading(
        object_id: str,
        also: list[str] | None,
        topic: str | None = None,
        query: str | None = None,
        cursor: int = 0,
        start: int = 0,
    ) -> Result:
        if not object_id and not also:
            return await context_engine.listed(context, blind=blind)
        if not also:
            data, ref, words = await one(object_id, topic, query, cursor, start)
            return Result(data, refs=[ref], words=words)
        read: dict[str, Any] = {}
        refused: dict[str, str] = {}
        refs, words = [], []
        for name in dict.fromkeys([object_id, *also] if object_id else also):
            first = name == object_id  # where a read goes on is said of the first id alone
            try:
                data, ref, own = await one(
                    name, topic if first else None, query,
                    cursor if first else 0, start if first else 0,
                )  # fmt: skip
            except Refused as error:
                refused[name] = str(error)
                continue
            read[name] = data
            refs.append(ref)
            words += own
        return Result(
            {"objects": read, **({"refused": refused} if refused else {})},
            refs=refs, words=[*words, *read, *refused, *refused.values()],
        )  # fmt: skip

    labels = tool(
        reads_outcome=False, changes_data=False, decision=False,
        words=["objects", "refused", "items"], title="Read an item of the record",
    )  # fmt: skip
    if kinds.kind_of(context.kind).read_pinned is not None:

        @labels
        async def read_input(
            object_id: str = "",
            also: list[str] | None = None,
            topic: str | None = None,
            query: str | None = None,
            cursor: int = 0,
            start: int = 0,
        ) -> Result:
            return await reading(object_id, also, topic, query, cursor, start)

        read_input.fn.__doc__ = READ_INPUT + BY_TOPIC
        return read_input

    @labels
    async def read_input(  # noqa: F811 - the same tool where no input is read by topic
        object_id: str = "", also: list[str] | None = None, cursor: int = 0, start: int = 0
    ) -> Result:
        return await reading(object_id, also, cursor=cursor, start=start)

    read_input.fn.__doc__ = READ_INPUT
    return read_input


MEMORY_SESSIONS = "agent_memory_sessions"
MEMORY_ITEMS = "agent_memory_items"


def memory_of(app_state, session_id: UUID) -> SQLAlchemySession:
    """The conversation the agent remembers in this session: the SDK's Session on the Study's
    own database. It holds what the model saw, so every tool result in it passed ``Disclosure``."""
    return SQLAlchemySession(
        str(session_id),
        engine=app_state.engine,
        sessions_table=MEMORY_SESSIONS,
        messages_table=MEMORY_ITEMS,
        ensure_ascii=False,
    )


async def plan_of(
    app_state, workspace_id: UUID, *, own_session_id: UUID | None = None
) -> list[dict[str, Any]]:
    """The latest agent task list in the Workspace or in a scoped session."""
    query = select(StudyRecord.payload).where(
        StudyRecord.workspace_id == workspace_id, StudyRecord.kind == PLAN_UPDATED
    )
    query = _session_records(query, own_session_id)
    async with study_reads(app_state, workspace_id) as db:
        query = query.where(StudyRecord.seq > await data_floor(db, workspace_id))
        payload = await db.scalar(query.order_by(StudyRecord.seq.desc()).limit(1))
    return list((payload or {}).get("steps") or [])


async def require_active_run(db, workspace: Workspace) -> None:
    """Require research work to name an active run before changing its session."""
    if workspace.kind in ("data", "question", "design", "execution"):
        if await selected_run_id(db, workspace.id) is None:
            raise APIError(409, "RUN_ID_REQUIRED", "Start and select a Run before starting work")


def mark_running(app_state, row: AgentSession, *, waiting: bool) -> None:
    """Change a locked session only after validating its turn state."""
    turns = turns_of(app_state)
    busy, status = turns.busy(row.id), turns.status_of(row)
    if waiting:
        if status != "waiting_approval" or row.run_state is None or busy:
            raise APIError(409, "NOTHING_WAITING", "No call of this session waits for a decision")
    elif status != "idle" or busy:
        raise APIError(409, "SESSION_BUSY", f"The session is {status}")
    else:
        row.turn_id = str(uuid4())
    row.status = "running"


async def set_running(
    app_state,
    workspace_id: UUID,
    session_id: UUID,
    *,
    waiting: bool,
    run_actor: UUID | None = None,
    run_title: str | None = None,
    also: Callable[[AsyncSession], Awaitable[None]] | None = None,
) -> AgentSession:
    """Check the session's status and set it ``running`` in one transaction, its row locked (and
    the Study Record's lock held in this process): of two requests at once, one goes on and the
    other is refused. ``waiting``: the session must wait for a decision, else be idle.
    ``also``: what is written with it, or not at all."""
    async with study_writes(app_state, workspace_id) as writes:
        if run_title is not None:
            workspace = await writes.get(Workspace, workspace_id, with_for_update=True)
            await ensure_open(
                writes, app_state, workspace, actor_user_id=run_actor, title=run_title
            )
        row = await writes.scalar(
            select(AgentSession).where(AgentSession.id == session_id).with_for_update()
        )
        if row is None or not await session_is_current(writes, workspace_id, session_id):
            raise APIError(404, "NOT_FOUND", "Session was not found")
        mark_running(app_state, row, waiting=waiting)
        if also is not None:
            await also(writes)
        turns_of(app_state).starting[session_id] = asyncio.current_task()
    return row


async def make_runtime(app_state, workspace: Workspace, session: AgentSession, user_id: UUID):
    """``build_runtime``, with the data sandbox when the data Workspace runs its default
    toolkit: the sandbox's tables are read from the Study Record first. The runtime remembers
    the session's conversation and goes on with the Workspace's plan."""
    own = scoped(session)
    tutor = session.role == Role.TUTOR
    # a tutor keeps no plan: it explains the work, it does not do it
    plan = (
        None
        if tutor
        else await plan_of(app_state, workspace.id, own_session_id=session.id if own else None)
    )
    sees, names_note = await may_see(app_state, workspace, user_id)
    async with study_reads(app_state, workspace.id) as db:
        active_run = await open_run(db, workspace.id)
        run_note = None if own else instructions_for(active_run)
        in_run = active_run is not None
        until = (active_run.data.get("plan") or {}).get("until") if in_run and not own else None
        environment = (active_run.data.get("environment") or {}) if in_run else {}
        used = await in_use(db, workspace)
        explanation = used["agent.explanation"]
    run_note = "\n\n".join(x for x in (run_note, names_note) if x) or None
    role = Role(session.role)
    kind = kinds.kind_of(workspace.kind)
    chosen = await agent_model(app_state, workspace.id, role)
    model, settings = chosen.model, chosen.settings
    context = _context(app_state, workspace, session, user_id, model, **sees)
    # every kind's agent reads the Skills of its stage, the platform's shared ones among them
    actor = Actor("agent", user_id, f"{context.role}:{context.model}")
    skills = await skill_source(app_state, workspace, actor)
    # the manifest of what the agent may read, assembled for this turn (``context``)
    shown = await context_engine.assembled(app_state, workspace.id) if kind.context else None
    if tutor or kind.sandbox is None or _toolkit_of(app_state, workspace) is not kind.toolkit:
        return build_runtime(
            app_state, workspace, session, user_id, model=model, skills=skills, plan=plan,
            run_note=run_note, **sees, context_index=shown,
            in_run=in_run, model_settings=settings, explanation=explanation, until=until,
            reading=environment.get("question_reading"),
        )  # fmt: skip
    sandbox = await kind.sandbox.make(context)
    return build_runtime(
        app_state,
        workspace,
        session,
        user_id,
        model=model,
        sandbox=sandbox,
        skills=skills,
        plan=plan,
        run_note=run_note,
        **sees,
        in_run=in_run,
        until=until,
        model_settings=settings,
        explanation=explanation,
    )


def _context(
    app_state,
    workspace: Workspace,
    session: AgentSession,
    user_id: UUID,
    model,
    scope=STRICT,
    reading: str | None = None,
    min_cell: int | None = None,
):
    return WorkspaceContext(
        app_state=app_state,
        workspace_id=workspace.id,
        study_id=workspace.project_id,
        kind=workspace.kind,
        user_id=user_id,
        role=str(Role(session.role)),
        model=getattr(model, "model", None) or type(model).__name__,
        scope=scope,
        min_cell=min_cell,
        reading=reading,
        session_id=session.id,
    )


def _toolkit_of(app_state, workspace: Workspace):
    """The tools of the Workspace's kind (``kinds``), unless app.state sets its own. With the data
    kind's default toolkit come the agent's own tools (``data.agent``) and the sandbox."""
    toolkits = getattr(app_state, "workspace_toolkits", None) or kinds.toolkits()
    return toolkits.get(workspace.kind)


def build_runtime(
    app_state,
    workspace: Workspace,
    session: AgentSession,
    user_id: UUID,
    *,
    model,
    sandbox: Any = None,
    skills: SkillSource | None = None,
    plan: list[dict[str, Any]] | None = None,
    run_note: str | None = None,
    context_index: str | None = None,
    scope: str = STRICT,
    min_cell: int | None = None,
    in_run: bool = False,
    until: str | None = None,
    model_settings=None,
    explanation: str = "standard",
    reading: str | None = None,
):
    """The agent of a session. ``skills``: the
    Workspace's Skills from the Registry (``make_runtime`` reads them; none when not given).
    ``run_note``: what it is told of the Run it works in (``runs.instructions_for``).
    ``explanation``: how much it explains to the researcher (``configuration.EXPLAIN``).
    ``reading``: as ``WorkspaceContext`` holds it."""
    role = Role(session.role)
    context = _context(app_state, workspace, session, user_id, model, scope, reading, min_cell)
    kit = _toolkit_of(app_state, workspace)
    tools = [read_input_tool(context), *(kit(context) if kit else [])]
    if role == Role.TUTOR:
        return _tutor_runtime(
            app_state, workspace, session, user_id, context, tools, model=model, skills=skills,
            context_index=context_index, model_settings=model_settings,
        )  # fmt: skip
    instructions = INSTRUCTIONS
    if workspace.kind == "data" and role == Role.ASSISTANT:
        instructions += (
            "\nIf the pinned dataset and research goal conflict, call data_review_goal once "
            "and end the turn. Do not ask for a replacement upload or use ask_researcher for "
            "this mismatch. Missing documentation alone is not a goal mismatch."
        )
    kind = kinds.kind_of(workspace.kind)
    if kind.instructions and kit is kind.toolkit:
        instructions = f"{instructions}\n\n{kind.instructions}"
    if role != Role.CRITIC and (
        (in_run and kind.completes_by_handoff) or (workspace.kind == "data" and kit is kind.toolkit)
    ):
        tools += reviews.toolkit(context)
        instructions += f"\n{reviews.WHEN} When one ran, {RECHECK}"
    if in_run and role != Role.CRITIC and workspace.kind != "explore":
        tools += configuration_proposal.toolkit(context)
    if role == Role.ASSISTANT and in_run:
        tools += show.toolkit(context)
    if role == Role.ASSISTANT and workspace.kind in ("data", "question", "design"):
        tools += continuity.toolkit(context)
    if role != Role.CRITIC and (depth := EXPLAIN.get(explanation)) is not None:
        instructions = f"{instructions}\n\n{depth}"
    # a tool waits while a question it depends on is put off, whatever the Workspace's kind
    blocked = blocked_of(app_state, workspace.id) if kit is not None else None
    settle = None
    phase = None
    if kind.agent_tools is not None and kit is kind.toolkit:
        tools += kind.agent_tools(context)
        if role != Role.CRITIC:
            actor = Actor("agent", user_id, f"{context.role}:{context.model}")
            phase = phase_service.reader(app_state, workspace.id, actor)
            tools += phase_service.toolkit(context)
            settle = walk.settle_of(app_state, workspace, actor, phase, until)
            if kind.holding is not None:
                blocked = kind.holding(app_state, workspace.id, actor, phase, blocked)
    elif kit and kinds.kind_of(workspace.kind).phases and role != Role.CRITIC:
        actor = Actor("agent", user_id, f"{context.role}:{context.model}")
        phase = phase_service.reader(app_state, workspace.id, actor)
        if kind.plan is None or not kind.plan.by_code:
            tools += phase_service.toolkit(context)
        settle = walk.settle_of(app_state, workspace, actor, phase, until)

    if settle is not None:
        settle = continuity.once_answered(app_state, workspace.id, settle)
    holder: list[Runtime] = []
    if sandbox is not None:
        # the SDK's own shell tool asks the runtime's budget before it runs
        sandbox.budget = lambda _ctx, _params, call_id: holder[0]._spent(call_id)
        sandbox.context = context
        tools += sandbox.tools()
        told = kind.sandbox
        shown = told.instructions if scope == STRICT else told.open_instructions
        instructions = f"{instructions}\n\n{shown}"
    if kinds.kind_of(workspace.kind).context:
        tools += [context_engine.search_tool(context)]
        if context_index:
            instructions = f"{instructions}\n\n{context_index}"
    if run_note:
        instructions = f"{instructions}\n\n{run_note}"
    runtime = Runtime(
        model=model,
        tools=tools,
        instructions=instructions,
        sandbox=sandbox.sandbox() if sandbox is not None and sandbox.available else None,
        record=StudyRecordPort(context),
        disclosure=context.disclosure,
        reasons=reasons_of(context),
        role=role,
        skills=skills,
        budget=budget_of(context),
        session=memory_of(app_state, session.id),
        plan=plan,
        blocked=blocked,
        settle=settle,
        model_settings=model_settings,
        phase=phase,
        goes_on=(lambda provider: continuity.goes_on(app_state, workspace.id, provider))
        if role == Role.ASSISTANT and not scoped(session)
        else None,
    )
    holder.append(runtime)
    return runtime


def _tutor_runtime(
    app_state, workspace: Workspace, session: AgentSession, user_id: UUID, context, tools,
    *, model, skills, context_index, model_settings,
) -> Runtime:  # fmt: skip
    """The researcher's tutor (``tutor``): the tools of its kind that write nothing, the phase the
    study is in, and no plan, Run, question card, settle hook or sandbox of the agent at work."""
    kind = kinds.kind_of(workspace.kind)
    if kind.agent_tools is not None and _toolkit_of(app_state, workspace) is kind.toolkit:
        tools = [*tools, *kind.agent_tools(context)]
    if kind.context:
        tools = [*tools, context_engine.search_tool(context)]
    tools = [*tools, tutor.review_tool(context)]
    instructions = f"{INSTRUCTIONS_COMMON}\n\n{tutor.INSTRUCTIONS}"
    if kind.context and context_index:
        instructions = f"{instructions}\n\n{context_index}"
    phase = None
    if kind.phases is not None:
        actor = Actor("agent", user_id, f"{context.role}:{context.model}")
        phase = phase_service.reader(app_state, workspace.id, actor)
    return Runtime(
        model=model,
        tools=tutor.tools_of(workspace.kind, tools),
        instructions=instructions,
        record=StudyRecordPort(context),
        disclosure=context.disclosure,
        reasons=reasons_of(context),
        role=Role.TUTOR,
        skills=skills,
        # no budget pause: a paused call would leave a card and the tutor waiting on it; the
        # budget is checked before each question (``ensure_turn_allowed``)
        budget=None,
        session=memory_of(app_state, session.id),
        model_settings=model_settings,
        phase=phase,
    )


@dataclass
class _Running:
    task: asyncio.Task
    runtime: Runtime
    turn_id: str


@dataclass
class Turns:
    """The turns running in this process, by session."""

    running: dict[UUID, _Running] = field(default_factory=dict)
    #: the task that set a session ``running`` and has not started its turn yet
    starting: dict[UUID, asyncio.Task | None] = field(default_factory=dict)

    def busy(self, session_id: UUID) -> bool:
        return session_id in self.running

    def status_of(self, row: AgentSession) -> str:
        """The session's status. One marked ``running`` whose turn neither runs nor starts here
        was left so by a failure (one process runs the turns): it is free again, or waits still."""
        starter = self.starting.get(row.id)
        if (
            row.status != "running"
            or self.busy(row.id)
            or (starter is not None and not starter.done())
        ):
            return row.status
        return "waiting_approval" if row.run_state is not None else "idle"

    def start(
        self,
        app_state,
        session_id: UUID,
        runtime: Runtime,
        workspace_id: UUID,
        *,
        text: str | None = None,
        state: str | None = None,
        decisions: Mapping[str, Any] | None = None,
        turn_id: str | None = None,
        own: bool = False,
        said: str | None = None,
        waited_on: bool = False,
        given: Sequence[str] = (),
    ) -> str:
        """Start a turn on ``text`` (or resume one from ``state``). ``said``: the researcher's own
        words in ``text``, the only words of the turn the agent may quote as theirs; None when
        the platform wrote ``text``. ``waited_on``, ``given``: as ``Runtime.stream`` reads
        them."""
        if self.busy(session_id):
            raise APIError(409, "SESSION_BUSY", "A turn of this session is already running")
        turn_id = turn_id or str(uuid.uuid4())
        if text is not None:
            live = frozenset({turn_id, *(r.turn_id for r in self.running.values())})
            events = self._briefed(
                app_state,
                workspace_id,
                runtime,
                text,
                turn_id,
                live,
                own_session_id=session_id if own else None,
                said=said,
                waited_on=waited_on,
                given=given,
            )
        else:
            events = runtime.resume_stream(state, **(decisions or {}))
        task = asyncio.create_task(self._run(app_state, session_id, runtime, workspace_id, events))
        self.running[session_id] = _Running(task, runtime, turn_id)
        self.starting.pop(session_id, None)
        return turn_id

    @staticmethod
    async def _briefed(
        app_state,
        workspace_id,
        runtime: Runtime,
        text: str,
        turn_id: str,
        live,
        *,
        own_session_id: UUID | None = None,
        **stream: Any,
    ):
        brief = await continuation(
            app_state, workspace_id, text, live, own_session_id=own_session_id
        )
        async for event in runtime.stream(brief, turn_id=turn_id, **stream):
            yield event

    async def _run(self, app_state, session_id, runtime: Runtime, workspace_id, events) -> None:
        hub = hub_of(app_state)
        scope = requested_run.get()
        run_id = scope[1] if scope and scope[0] == workspace_id else None
        error: str | None = None
        session = ended = None
        try:
            async for event in events:
                if event["type"] == "message.delta":
                    hub.publish(workspace_id, ("delta", event, run_id))
        except Exception as exc:
            # the message of an exception may quote data: only its type is logged
            error = type(exc).__name__
            logger.warning("workspace turn failed: %s", error)
        finally:
            outcome = runtime.outcome
            try:
                for wait in (*END_WAITS, None):
                    try:
                        session, workspace = await self._ended(
                            app_state, session_id, runtime, workspace_id, error
                        )
                        break
                    except APIError:  # its Run ended under it: that takes no more
                        raise
                    except Exception as exc:  # a blip of the database must not lose the turn
                        if wait is None:
                            raise
                        logger.warning("the end of a turn: %s, again", type(exc).__name__)
                        await asyncio.sleep(wait)
                ended = kinds.kind_of(workspace.kind).turn_ended if workspace else None
            finally:
                mine = self.running.get(session_id)
                if mine is not None and mine.task is asyncio.current_task():
                    del self.running[session_id]
                if session is not None and session.created_by is not None:
                    main = session.role == Role.ASSISTANT and not scoped(session)
                    cut = main and outcome is not None and outcome.status in continuity.CUT
                    # a person stopped it: nothing starts another until they write again
                    stopped = main and outcome is not None and outcome.status == "cancelled"
                    if cut:
                        continuity.resume(app_state, workspace_id, session_id, session.created_by)
                    # the steps of Execution are code: they go on whatever cut the assistant off
                    if (
                        ended is not None
                        and (workspace.kind != "design" or not scoped(session))
                        # the walks carry on from the assistant's own turns, not a reviewer's
                        and (main or workspace.kind in ("design", "execution"))
                        and (workspace.kind == "execution" or not (cut or stopped))
                    ):
                        ended(app_state, workspace_id, session.created_by)
                    if main:
                        continuity.deliver(app_state, workspace_id, starts=not stopped)
                        if not stopped:
                            attention.watch(app_state, workspace_id, run_id)

    async def _ended(self, app_state, session_id, runtime: Runtime, workspace_id, error):
        """Give the session back as its turn left it; the session (None when another turn has it,
        or it is of another Run) and its Workspace."""
        outcome = runtime.outcome
        async with study_writes(app_state, workspace_id) as db:
            session = await db.get(AgentSession, session_id)
            workspace = await db.get(Workspace, workspace_id)
            mine = self.running.get(session_id)
            if session is not None and (
                mine is None
                or mine.turn_id != session.turn_id
                or not await session_is_current(db, workspace_id, session_id)
            ):
                session = None
            if session is not None:
                if outcome is not None:
                    waiting = outcome.state is not None
                    # a turn paused for its budget waits like one waiting for an approval
                    session.status = "waiting_approval" if waiting else "idle"
                    session.run_state = outcome.state if waiting else None
                else:
                    # it failed before it had an outcome: a call that waited still
                    # waits, on its saved state, and nothing is lost
                    waiting = session.run_state is not None
                    session.status = "waiting_approval" if waiting else "idle"
                if outcome is None and error is not None:
                    await append_record(
                        db,
                        workspace_id,
                        kind=TURN_FINISHED,
                        payload=_failed(runtime, session.turn_id, error),
                        actor_kind="agent",
                        actor_user_id=session.created_by,
                        actor_label=f"{runtime.role}:{runtime.model_name}",
                    )
        return session, workspace

    def send(self, session_id: UUID, text: str) -> bool:
        """A message for the running turn of the session, before its next model call."""
        running = self.running.get(session_id)
        if running is None:
            return False
        return running.runtime.send(text)

    async def cancel(self, session_id: UUID) -> bool:
        running = self.running.get(session_id)
        if running is None:
            return False
        await running.runtime.cancel()
        await asyncio.gather(running.task, return_exceptions=True)
        return True


def _failed(runtime: Runtime, turn_id: str | None, error: str) -> dict[str, Any]:
    """The end of a turn that failed before the runtime could end it, as the runtime writes it."""
    return {
        "v": EVENTS_VERSION,
        "type": TURN_FINISHED,
        "summary": FINISHED["failed"],
        "turn_id": turn_id,
        "role": str(runtime.role),
        "model": runtime.model_name,
        "status": "failed",
        "error": error,
    }


def turns_of(app_state) -> Turns:
    turns = getattr(app_state, "workspace_turns", None)
    if turns is None:
        turns = app_state.workspace_turns = Turns()
    return turns


async def main_sessions(db, workspace_id: UUID) -> list[AgentSession]:
    """The conversations of the Workspace's selected Run with its assistant, the latest first:
    never one bound to a design, nor a tutor's."""
    query = select(AgentSession).where(
        AgentSession.workspace_id == workspace_id,
        AgentSession.role == Role.ASSISTANT,
        AgentSession.design_id.is_(None),
    )
    query = await current_sessions(db, workspace_id, query)
    return list(await db.scalars(query.order_by(AgentSession.created_at.desc())))


async def free_session(
    db, app_state, workspace_id: UUID, user_id: UUID, *, alone: bool = True
) -> AgentSession | None:
    """The person's main session a turn may start in, by its true state (``Turns.status_of``):
    their latest, or a new one when they have none. None while the assistant works or
    waits in any main session (``alone``)."""
    sessions = await main_sessions(db, workspace_id)
    free = [s for s in sessions if turns_of(app_state).status_of(s) == "idle"]
    if alone and len(free) < len(sessions):
        return None
    found = next((s for s in free if s.created_by == user_id), None)
    if found is None:
        found = AgentSession(
            workspace_id=workspace_id, run_id=await selected_run_id(db, workspace_id),
            role=Role.ASSISTANT, status="idle", created_by=user_id,
        )  # fmt: skip
        db.add(found)
        await db.flush()
    return found


async def ensure_startable(app_state, workspace: Workspace, role: Role, by: Starter) -> None:
    """Refuse a turn that cannot start now: no budget, no model, or a study a person ended."""
    async with study_reads(app_state, workspace.id) as db:
        await ensure_turn_allowed(app_state, db, workspace.project_id)
        await may_work(db, workspace.id, by)
    await agent_model(app_state, workspace.id, role)


async def start(
    app_state,
    workspace: Workspace,
    session: AgentSession,
    user_id: UUID,
    text: str,
    *,
    title: str = "Design assistant",
    said: str | None = None,
    waited_on: bool = False,
    by: Starter = "person",
    given: Sequence[str] = (),
) -> str:
    """Start a turn of the session on ``text`` in the background, as the workspace's own route
    does: within the project's budget, inside a Run. ``said``: the
    researcher's own words in ``text`` (None: the platform wrote it). ``waited_on``: it goes on
    with a turn of theirs that was cut off. ``by``: who starts it
    (``runs.may_work``). ``given``: the records of other Workspaces ``text`` brings."""
    await ensure_startable(app_state, workspace, Role(session.role), by)
    session = await set_running(app_state, workspace.id, session.id, waiting=False)
    try:
        async with study_writes(app_state, workspace.id) as writes:
            await ensure_open(
                writes,
                app_state,
                await writes.get(Workspace, workspace.id, with_for_update=True),
                actor_user_id=user_id,
                title=title,
                by=by,
            )
        runtime = await make_runtime(app_state, workspace, session, user_id)
    except BaseException:
        async with study_writes(app_state, workspace.id) as writes:
            row = await writes.get(AgentSession, session.id)
            row.status = "idle"
        raise
    turns_of(app_state).start(
        app_state,
        session.id,
        runtime,
        workspace.id,
        text=text,
        turn_id=session.turn_id,
        said=said,
        waited_on=waited_on,
        given=given,
    )
    return str(session.turn_id)
