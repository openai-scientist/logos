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
import logging
import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any
from uuid import UUID, uuid4

from agents.extensions.memory import SQLAlchemySession
from logos_agent import (
    CellDisclosure,
    OpenDisclosure,
    Refused,
    Result,
    Role,
    Runtime,
    SkillSource,
    ToolSpec,
    tool,
)
from logos_agent.events import (
    FINISHED,
    PLAN_UPDATED,
    TOOL_FINISHED,
    TOOL_STARTED,
    TURN_FINISHED,
    TURN_STARTED,
    USAGE,
)
from logos_agent.events import VERSION as EVENTS_VERSION
from logos_agent.framing import RULE as OUTSIDE_TEXT
from logos_dataset.seal import UNSEALED
from sqlalchemy import or_, select

from management.core.errors import APIError
from management.core.responses import request_id_context
from management.core.telemetry import emit
from management.workspace import context as context_engine
from management.workspace import (
    continuity,
    evidence,
    intake,
    kinds,
    objects,
    plain,
    products,
    tutor,
)
from management.workspace import phases as phase_service
from management.workspace.ask import blocked_of, with_asked_back
from management.workspace.configuration import EXPLAIN, agent_model, in_use
from management.workspace.data.agent import NOW_SAYS, STUDY_RECORD, agent_toolkit, hanging_of
from management.workspace.data.sandbox import INSTRUCTIONS as SANDBOX_INSTRUCTIONS
from management.workspace.data.sandbox import OPEN_INSTRUCTIONS as OPEN_SANDBOX_INSTRUCTIONS
from management.workspace.data.sandbox import DataSandbox, data_sandbox
from management.workspace.exposure import (
    EXPOSURE,
    OPEN,
    STRICT,
    columns_read,
    exposure,
    scope_of,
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
from management.workspace.runs import instructions_for, open_run, runs_of, turn_key
from management.workspace.settled import for_a_critic
from management.workspace.skill_context import skill_source

logger = logging.getLogger("management.workspace.turns")

#: What every agent of a Workspace is told, the one at work and the tutor alike.
INSTRUCTIONS_COMMON = (
    "Use only your tools. You may read this Workspace's objects and the pinned versions of its "
    "inputs, nothing else. " + OUTSIDE_TEXT
)
INSTRUCTIONS = (
    "You are the agent of one Workspace of a research Study. Use only your tools. You may read "
    "this Workspace's objects and the pinned versions of its inputs, nothing else. What you state"
    " as found rests on the record: write it there with its evidence before you tell it. Each "
    "step of yours is slow: make the calls that do not depend on one another in one step, with "
    "run_together, and give a tool that takes a list every item you have ready. Every word you "
    "write takes time: give `why` in one line, a reason in two sentences and one more where a "
    "word needs its meaning, a plan step in one line; on the record and in a tool's arguments "
    "cite evidence by its id or ref, and never quote again what the record already holds. When "
    "the researcher must choose, say "
    "what you recommend. Decide a matter of method yourself, say it in one line and let them "
    "object. " + OUTSIDE_TEXT
)
#: how long the end of a turn waits, in seconds, between tries to write it
END_WAITS = (1.0, 5.0, 15.0)


def plain_of(context) -> Any:
    """The door of a session: what its researcher reads, with the codes in words (``plain.say``).
    The columns of the study keep their names; a method the design declared is read by its title."""

    async def said(shown: Any) -> Any:
        from management.workspace import show

        about = shown.get("context") if isinstance(shown, dict) else None
        if isinstance(about, dict) and about.get("evidence"):
            reasons = await show.named(context.app_state, context.workspace_id, about["evidence"])
            shown = {**shown, "context": {**about, "evidence": reasons}}
        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
            columns = await study_columns(db, context.study_id)
            titles = {}
            if workspace.kind == "design":
                from management.workspace.design.service import designs_of

                for design in await designs_of(db, context.workspace_id):
                    if design.decisions is not None:
                        titles |= {m.id: m.label for m in design.decisions.own_methods}
        return plain.say(shown, columns=columns, more=titles)

    return said


#: The tools of each Workspace kind (``kinds``), unless app.state sets its own. With the data
#: kind's default toolkit come the agent's own tools (``data.agent``) and the sandbox.
DEFAULT_TOOLKITS = kinds.toolkits()


@dataclass(frozen=True)
class Spending:
    """The project's budget, as the research layer keeps it: ``ensure_within_budget(db,
    project_id)`` raises once the month's enforced limit is spent, ``frozen(db, project_id)`` and
    ``frozen_error()`` refuse work while the budget account is frozen, and ``record_usage``
    books a turn's running totals (``cost_ledger.record_workspace_usage``), sending the budget
    alerts and freezing the account past its cap."""

    ensure_within_budget: Callable[..., Awaitable[None]]
    frozen: Callable[..., Awaitable[bool]]
    frozen_error: Callable[[], Exception]
    record_usage: Callable[..., Awaitable[None]]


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
    """Whether a session keeps to its own records: a design's conversation, or a researcher's
    tutor. The other sessions of a Workspace share its records, its plan and its Run."""
    return getattr(session, "design_id", None) is not None or session.role == Role.TUTOR


def _session_records(query, own_session_id: UUID | None):
    """The records of one scoped session, or (None) those of the Workspace's shared sessions."""
    if own_session_id is None:
        role = StudyRecord.payload["role"].as_string()
        return query.where(
            StudyRecord.payload["design_id"].as_string().is_(None),
            or_(role.is_(None), role != Role.TUTOR.value),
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
        rows = (await db.execute(query.order_by(StudyRecord.seq.desc()).limit(400))).all()
    rows.reverse()
    turn_id = next(
        (
            r.payload.get("turn_id")
            for r in reversed(rows)
            if r.kind == "turn.started"
            and r.payload.get("turn_id") not in running
            # the critic's checks run beside the assistant's turns: theirs are not the turn before
            and r.payload.get("role") != "critic"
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
        "A call that ended is not made again (the same call answers with its first result). "
        f"Go on from here.\n\n{NOW_SAYS}{text}"
    )


async def book_usage(db, context: "WorkspaceContext", event: Mapping[str, Any]) -> None:
    """A ``usage`` event into the project's cost ledger and into monitoring. Its tokens are the
    SDK's running totals of the turn; only what is past the booked totals is charged."""
    await spending_of(context.app_state).record_usage(
        db,
        context.study_id,
        turn_key(event["turn_id"]),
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
    design_id: str | None = None
    design_base_seq: int | None = None
    session_id: UUID | None = None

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
            row = await append_record(
                db,
                self.context.workspace_id,
                kind=str(event["type"]),
                payload=payload,
                actor_kind="agent",
                actor_user_id=self.context.user_id,
                actor_label=f"{event.get('role')}:{event.get('model')}",
                refs=event.get("refs") or [],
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
    )
    return found is not None


async def looked_before_seal(db, workspace_id: UUID) -> bool:
    """Whether the outcome was read before the seal: those rows confirm nothing any more."""
    payloads = await db.scalars(
        select(StudyRecord.payload).where(
            StudyRecord.workspace_id == workspace_id, StudyRecord.object_kind == "data.look"
        )
    )
    return any(((p or {}).get("data") or {}).get("seal") == UNSEALED for p in payloads)


def claim_of(context: WorkspaceContext) -> Callable[[], Any]:
    """The most a message may claim, read from the graph: confirmatory only after the seal, when
    no look at the outcome came before it, when no claim lowered on everything holds it back (its
    own or one of an input it pins) and when no object of the Workspace and no input it pins
    carries the external label (an input unpinned leaves the objects built on it); the agent
    never sets it."""

    async def claim() -> str:
        async with study_reads(context.app_state, context.workspace_id) as db:
            if not await study_sealed(db, context.study_id):
                return "exploratory"
            if await looked_before_seal(db, context.workspace_id):
                return "exploratory"
            # the researcher left to the system something the whole Workspace rests on, here or
            # in a Workspace it pins an input of (as it stood at the pin)
            if await evidence.lowered(db, context.workspace_id):
                return "exploratory"
            if await objects.labelled(db, context.workspace_id, *objects.EXTERNAL_LABELS):
                return "exploratory"
            for item in await objects.active_inputs(db, context.workspace_id):
                row = await objects.creation(db, context.study_id, item.object_id, item.version)
                if row is not None and set(objects.EXTERNAL_LABELS) & set(row.labels):
                    return "exploratory"
        return "confirmatory"

    return claim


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


def read_input_tool(context: WorkspaceContext) -> ToolSpec:
    async def one(
        name: str,
        topic: str | None,
        query: str | None,
        cursor: int,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Resolve context locators without taking the lock twice."""
        project_doc = (
            name.startswith(context_engine.DOC) and len(name) == len(context_engine.DOC) + 12
        )
        if context.design_id is None and (project_doc or name.startswith(context_engine.RECORD)):
            if topic is not None:
                raise Refused("topic applies to the pinned data publication")
            reader = next(
                t for t in context_engine.context_toolkit(context) if t.name == "context_read"
            )
            result = await reader.fn(name, page=max(1, cursor))
            return result.data, objects.ref("source", name, None)
        async with study_reads(context.app_state, context.workspace_id) as db:
            return await read_object(db, name, topic, query, cursor)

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
                since = run.carries_after
                own = [
                    UUID(r.id) for r in reversed(await runs_of(db, workspace.id))
                    if r.id == run.id or (since is not None and r.start_seq >= since)
                ]  # fmt: skip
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
            if context.design_id is not None:
                raise Refused(f"No readable object {object_id!r} in this design session.")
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
            raise Refused("The input's identity could not be read.")
        if context.design_id is not None and (
            (first.object_kind == "design.protocol" and object_id != context.design_id)
            or first.object_kind == "workspace.run"
        ):
            raise Refused("This session is scoped to its open design.")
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
            raise Refused("the selected input version is unavailable")
        if row.object_kind == "question.proposedsources":
            raise Refused("Approve the proposed papers before citing them as evidence.")
        if context.kind == "question" and row.workspace_id == context.workspace_id:
            workspace = await db.get(Workspace, context.workspace_id)
            run = await intake.current(db, workspace)
            since = run.carries_after if run is not None else None
            carried = since is not None and row.seq > since
            if run is not None and not run.holds(row.seq) and not carried:
                raise Refused("This object was produced outside the current Research Run.")
        data = row.payload.get("data", {})
        try:
            manifest = products.verified(row)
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

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["objects", "refused"],
        title="Read an item of the record",
    )
    async def read_input(
        object_id: str,
        also: list[str] | None = None,
        topic: str | None = None,
        query: str | None = None,
        cursor: int = 0,
    ) -> Result:
        """Read a context ref (doc:, record:, input:…@version) or an object ID. In a question
        Workspace a pinned data publication opens with a compact overview. Read dictionary, profile,
        findings, analyses, patterns, transformations, candidates, constraints, or exposure by
        topic. Query narrows the topic and cursor reads its next page. topic=publication is the
        entire pinned object, a very long text that stays in the conversation: the topics hold
        the same, so read the ones you need. Use also to read additional refs, with errors
        returned for each unavailable item."""
        if not also:
            data, ref = await one(object_id, topic, query, cursor)
            return Result(data, refs=[ref])
        read: dict[str, Any] = {}
        refused: dict[str, str] = {}
        refs = []
        for name in dict.fromkeys([object_id, *also]):
            try:
                data, ref = await one(name, topic if name == object_id else None, query, cursor)
            except Refused as error:
                refused[name] = str(error)
                continue
            read[name] = data
            refs.append(ref)
        return Result(
            {"objects": read, **({"refused": refused} if refused else {})},
            refs=refs, words=[*read, *refused, *refused.values()],
        )  # fmt: skip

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
        payload = await db.scalar(query.order_by(StudyRecord.seq.desc()).limit(1))
    return list((payload or {}).get("steps") or [])


async def set_running(
    app_state,
    workspace_id: UUID,
    session_id: UUID,
    *,
    waiting: bool,
    design_step: str | None = None,
    design_base_seq: int | None = None,
) -> AgentSession:
    """Check the session's status and set it ``running`` in one transaction, its row locked (and
    the Study Record's lock held in this process): of two requests at once, one goes on and the
    other is refused. ``waiting``: the session must wait for a decision, else be idle."""
    async with study_writes(app_state, workspace_id) as writes:
        row = await writes.scalar(
            select(AgentSession).where(AgentSession.id == session_id).with_for_update()
        )
        turns = turns_of(app_state)
        busy, status = turns.busy(session_id), turns.status_of(row)
        if waiting:
            if status != "waiting_approval" or row.run_state is None or busy:
                raise APIError(
                    409, "NOTHING_WAITING", "No call of this session waits for a decision"
                )
        elif status != "idle" or busy:
            raise APIError(409, "SESSION_BUSY", f"The session is {status}")
        else:
            row.turn_id = str(uuid4())
            if row.design_id is not None:
                row.design_step = design_step
                row.design_base_seq = design_base_seq
        row.status = "running"
        turns.starting[session_id] = asyncio.current_task()
    return row


async def make_runtime(app_state, workspace: Workspace, session: AgentSession, user_id: UUID,
                       no_outcome: bool = False):  # fmt: skip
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
    async with study_reads(app_state, workspace.id) as db:
        active_run = await open_run(db, workspace.id)
        run_note = None if own else instructions_for(active_run)
        in_run = active_run is not None
        until = (active_run.data.get("plan") or {}).get("until") if in_run and not own else None
        scope = await scope_of(db, workspace)
        used = await in_use(db, workspace)
        explanation = used["agent.explanation"]
    role = Role(session.role)
    kind = kinds.kind_of(workspace.kind)
    chosen = await agent_model(app_state, workspace.id, role)
    model, settings = chosen.model, chosen.settings
    context = _context(app_state, workspace, session, user_id, model, scope)
    # every kind's agent reads the Skills of its stage, the platform's shared ones among them
    actor = Actor("agent", user_id, f"{context.role}:{context.model}")
    skills = await skill_source(app_state, workspace, actor)
    # the manifest of what the agent may read, assembled for this turn (``context``)
    shown = await context_engine.assembled(app_state, workspace.id) if kind.context else None
    if (
        tutor
        or workspace.kind != "data"
        or _toolkit_of(app_state, workspace) is not DEFAULT_TOOLKITS["data"]
    ):
        return build_runtime(
            app_state, workspace, session, user_id, model=model, skills=skills, plan=plan,
            run_note=run_note, scope=scope, context_index=shown,
            in_run=in_run, model_settings=settings, explanation=explanation, until=until,
        )  # fmt: skip
    sandbox = await data_sandbox(context, no_outcome=no_outcome)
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
        scope=scope,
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
        design_id=getattr(session, "design_id", None),
        design_base_seq=getattr(session, "design_base_seq", None),
        session_id=session.id,
    )


def _toolkit_of(app_state, workspace: Workspace):
    toolkits = getattr(app_state, "workspace_toolkits", None) or DEFAULT_TOOLKITS
    return toolkits.get(workspace.kind)


def build_runtime(
    app_state,
    workspace: Workspace,
    session: AgentSession,
    user_id: UUID,
    *,
    model,
    sandbox: DataSandbox | None = None,
    skills: SkillSource | None = None,
    plan: list[dict[str, Any]] | None = None,
    run_note: str | None = None,
    context_index: str | None = None,
    scope: str = STRICT,
    in_run: bool = False,
    until: str | None = None,
    model_settings=None,
    explanation: str = "standard",
):
    """The agent of a session. ``skills``: the
    Workspace's Skills from the Registry (``make_runtime`` reads them; none when not given).
    ``run_note``: what it is told of the Run it works in (``runs.instructions_for``).
    ``explanation``: how much it explains to the researcher (``configuration.EXPLAIN``)."""
    role = Role(session.role)
    context = _context(app_state, workspace, session, user_id, model, scope)
    kit = _toolkit_of(app_state, workspace)
    tools = [read_input_tool(context), *(kit(context) if kit else [])]
    if role == Role.TUTOR:
        return _tutor_runtime(
            app_state, workspace, session, user_id, context, tools, model=model, skills=skills,
            scope=scope, context_index=context_index,
            model_settings=model_settings,
        )  # fmt: skip
    saved_turn = getattr(session, "run_state", None)
    if workspace.kind == "data" and saved_turn and "data_request_publish" in saved_turn:
        handoff = next((t for t in tools if t.name == "data_request_handoff"), None)
        if handoff is not None:
            # The SDK restores interrupted approvals by their original tool name.
            tools.append(replace(handoff, name="data_request_publish"))
    instructions = INSTRUCTIONS
    kind = kinds.kind_of(workspace.kind)
    kind_instructions = (
        kind.session_instructions
        if context.design_id is not None and kind.session_instructions is not None
        else kind.instructions
    )
    if kind_instructions and kit is kind.toolkit:
        instructions = f"{instructions}\n\n{kind_instructions}"
    if workspace.kind == "question" and role != Role.CRITIC:
        instructions += (
            "\nFollow the scope of this turn. For a focused request, deliver the requested "
            "research result and end the turn. For a request to complete the study, keep working "
            "through the research phases and ask for decisions at the relevant stops. End the "
            "turn after the researcher approves the handoff and the package is published. "
            "In a full student journey, keep several questions open through the literature, each "
            "resting on the data handoff, your own analysis or a paper; the researcher chooses "
            "the main one after the synthesis. Then draft its leading answer "
            "and its rivals, 2 to 4 in all, from the data and the literature together, each a "
            "different explanation and not another outcome of the same test. Give each "
            "an observable prediction and a way to distinguish it. Use literature and evidence "
            "to revise the candidates as you learn."
        )
    if in_run and role != Role.CRITIC and kind.review_gates_completion:
        from management.workspace import final_review

        tools += final_review.toolkit(context)
        instructions += (
            "\nThe Run ends with an independent review, on another model, that code starts by "
            "itself in the background; read its feedback (read_review_feedback waits while it "
            "runs) before the handoff. Recheck each finding it marks ``asks`` against the source, "
            "the data or a fresh check, and record what you found (record_finding_recheck): "
            "fixed, with the check that shows it; confirmed; or dismissed, with the contrary "
            "evidence. The reviewer may be wrong, and so may you. "
            + (
                "The review is there to make the study better, not longer: repair in the study "
                "what a finding shows wrong and the study can repair, the chosen question's own "
                "words included (question_request_correct), and carry as a limitation only what "
                "takes new rows or a decision of a person. "
                "A handoff ready for design still requires current evidence and review."
                if workspace.kind == "question"
                else "Open blockers stop the handoff. Other findings travel as limitations."
            )
        )
    if workspace.kind == "data" and kit is DEFAULT_TOOLKITS["data"] and role != Role.CRITIC:
        # the handoff refuses a blocker of the independent critique nobody rechecked: the agent
        # holds the tools that read and recheck them (its critique is started by verification)
        from management.workspace import final_review

        tools += [
            t
            for t in final_review.toolkit(context)
            if t.name in ("read_review_feedback", "record_finding_recheck")
        ]
        instructions += (
            "\nBefore the handoff, recheck each finding the independent critique marks ``asks`` "
            "against the data or a fresh check and record what you found "
            "(record_finding_recheck): fixed, with the check that shows it; confirmed, with what "
            "the repair needs; or dismissed, with the contrary evidence. The critique may be "
            "wrong, and so may you."
        )
    if in_run and role != Role.CRITIC and workspace.kind != "explore":
        from management.workspace import configuration_proposal

        tools += configuration_proposal.toolkit(context)
    if role == Role.ASSISTANT and in_run:
        from management.workspace import show

        tools += show.toolkit(context)
    if role == Role.ASSISTANT and workspace.kind in ("data", "question", "design"):
        tools += continuity.toolkit(context)
    if role != Role.CRITIC and (depth := EXPLAIN.get(explanation)) is not None:
        instructions = f"{instructions}\n\n{depth}"
    # a tool waits while a question it depends on is put off, whatever the Workspace's kind
    workspace_questions = kit is not None and context.design_id is None
    blocked = blocked_of(app_state, workspace.id) if workspace_questions else None
    settle = None
    phase = None
    if context.design_id is not None and kind.session_phase is not None:
        phase = kind.session_phase(context, session.design_step)
    elif workspace.kind == "data" and kit is DEFAULT_TOOLKITS["data"]:
        tools += agent_toolkit(context)
        if role != Role.CRITIC:
            actor = Actor("agent", user_id, f"{context.role}:{context.model}")
            phase = phase_service.reader(app_state, workspace.id, actor)
            tools += phase_service.toolkit(context)
            settle = hanging_of(app_state, workspace.id, actor, phase, until)
    elif kit and kinds.kind_of(workspace.kind).phases and role != Role.CRITIC:
        actor = Actor("agent", user_id, f"{context.role}:{context.model}")
        phase = phase_service.reader(app_state, workspace.id, actor)
        phased = kinds.kind_of(workspace.kind).plan
        by_code = phased is not None and phased.by_code
        if not by_code:
            tools += phase_service.toolkit(context)
        if workspace.kind == "question" and phased is not None:
            from management.workspace.question.phase_hooks import handing_on

            settle = phase_service.going_on(
                phase, phased.keys[-1], handing_on(app_state, workspace.id)
            )
        elif phased is not None and not by_code:
            settle = phase_service.going_on(phase, phased.keys[-1])

    if workspace.kind in ("data", "question") and settle is not None:
        settle = continuity.once_answered(app_state, workspace.id, settle)
    if workspace_questions and role != Role.CRITIC:
        # a question the researcher asked back about is asked again before the turn ends
        settle = with_asked_back(app_state, workspace.id, settle)
    holder: list[Runtime] = []
    if sandbox is not None:
        # the SDK's own shell tool asks the runtime's budget before it runs
        sandbox.budget = lambda _ctx, _params, call_id: holder[0]._spent(call_id)
        sandbox.context = context
        tools += sandbox.tools()
        shown = OPEN_SANDBOX_INSTRUCTIONS if scope == OPEN else SANDBOX_INSTRUCTIONS
        instructions = f"{instructions}\n\n{shown}"
    if kinds.kind_of(workspace.kind).context:
        tools += context_engine.context_toolkit(context)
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
        disclosure=OpenDisclosure() if scope == OPEN else CellDisclosure(),
        plain=plain_of(context),
        role=role,
        skills=skills,
        claim=claim_of(context),
        budget=budget_of(context),
        # under this many seconds an approval gets a nudge; app.state may set it
        fast_approval_seconds=getattr(app_state, "workspace_fast_approval_seconds", 3.0),
        session=memory_of(app_state, session.id),
        plan=plan,
        blocked=blocked,
        settle=settle,
        model_settings=model_settings,
        phase=phase,
        goes_on=(lambda wait: continuity.goes_on(app_state, workspace.id, wait))
        if role == Role.ASSISTANT and not scoped(session)
        else None,
    )
    holder.append(runtime)
    return runtime


def _tutor_runtime(
    app_state, workspace: Workspace, session: AgentSession, user_id: UUID, context, tools,
    *, model, skills, scope, context_index, model_settings,
) -> Runtime:  # fmt: skip
    """The researcher's tutor (``tutor``): the tools of its kind that write nothing, the phase the
    study is in, and no plan, Run, question card, settle hook or sandbox of the agent at work."""
    if workspace.kind == "data" and _toolkit_of(app_state, workspace) is DEFAULT_TOOLKITS["data"]:
        tools = [*tools, *agent_toolkit(context)]
    kind = kinds.kind_of(workspace.kind)
    if kind.context:
        tools = [*tools, *context_engine.context_toolkit(context)]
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
        disclosure=OpenDisclosure() if scope == OPEN else CellDisclosure(),
        plain=plain_of(context),
        role=Role.TUTOR,
        skills=skills,
        claim=claim_of(context),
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
    ) -> str:
        """Start a turn on ``text`` (or resume one from ``state``). ``said``: the researcher's own
        words in ``text``, the only words of the turn the agent may quote as theirs; None when
        the platform wrote ``text``."""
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
        said: str | None = None,
    ):
        brief = await continuation(
            app_state, workspace_id, text, live, own_session_id=own_session_id
        )
        async for event in runtime.stream(brief, turn_id=turn_id, said=said):
            yield event

    async def _run(self, app_state, session_id, runtime: Runtime, workspace_id, events) -> None:
        hub = hub_of(app_state)
        error: str | None = None
        session = ended = None
        try:
            async for event in events:
                if event["type"] == "message.delta":
                    hub.publish(workspace_id, ("delta", event))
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
                        and (workspace.kind == "execution" or not (cut or stopped))
                    ):
                        ended(app_state, workspace_id, session.created_by)
                    if main and not stopped:
                        continuity.deliver(app_state, workspace_id)

    @staticmethod
    async def _ended(app_state, session_id, runtime: Runtime, workspace_id, error):
        """Give the session back as its turn left it; the session and its Workspace."""
        outcome = runtime.outcome
        async with study_writes(app_state, workspace_id) as db:
            session = await db.get(AgentSession, session_id)
            workspace = await db.get(Workspace, workspace_id)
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
