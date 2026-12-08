"""The agent loop over red contract items: code first (the prelude), then one bounded agent task
per red item, or per outcome when the item belongs to one, every tool call going through the
action pipeline."""

import asyncio
import hashlib
import inspect
import json
import logging
import time
import weakref
from collections.abc import AsyncIterator, Callable, Collection, Iterator, Mapping, Sequence
from contextlib import asynccontextmanager, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any, Literal

from logos_contract.actions import CATALOGUE, ActionGroup, ActionType, Level, Presence
from logos_contract.artifacts import InfoTier, Signal, SignalKind, SignalRefs, SignalSeverity
from pydantic import BaseModel, Field, ValidationError

from ..agent import AgentLimits, Compaction, Finish, Tool, _emit_quietly, run_agent
from ..answering import under_answer
from ..context import Answer, AskOption, RunContext, RunInterrupted
from ..framing import frame, nonce_for
from ..narrate import narrate
from ..redact import scrub
from ..spec import SpecError
from . import requests
from .actions import (
    APPROVE,
    FRAMED_OPTIONS,
    ActionPipeline,
    InboxItem,
    InboxKind,
    Outcome,
    ToolRefused,
    _answer_text,
    entry_owner,
)
from .arguments import NORMALIZED, check_arguments
from .calls import call_limit
from .clock import StageClock, repair_limit
from .contract import (
    Actor,
    ContractItem,
    ContractOutcome,
    ItemState,
    ItemStatus,
    Workspace,
    current_unit,
    evaluate,
)
from .derive import Derivations, bound_derivations, current_derivations
from .journal import CONTINUATION_WORDS, AttemptNote, HarnessState, Journal
from .project import PROJECT_TOOL_NAMES, project_tools
from .questions import Ask, Question, Questions, bound_questions, current_questions
from .review import STABLE_REVIEWS, review_stable
from .schedule import Scheduler, Unit, chain
from .signals import add_signal
from .timing import span

if TYPE_CHECKING:
    from .spec import HarnessSpec

logger = logging.getLogger("logos_engine.harness")


@dataclass(frozen=True)
class HarnessTool:
    tool: Tool[Any]
    action: str  # a catalogue action name, or one of the engine's own actions
    #: The level this call needs at least, from its arguments and the workspace; ``None`` adds
    #: none. It runs before the call, inside the loop, so ``current_workspace`` works.
    hint: Callable[[Any], Level | None] | None = None
    #: The call in plain words for the researcher who approves or reviews it; ``None`` shows the
    #: action and its arguments as JSON.
    describe: Callable[[Any], str] | None = None
    #: Whether the tool leaves work for ``HarnessSpec.settle``: every other call, every look of an
    #: agent and every check of the contract settles that work first, so no one reads a result
    #: that is not yet computed.
    defers: bool = False
    #: The JSON schema of the arguments, built from the workspace each time an agent task starts,
    #: for a choice code can list (a column, an open finding): an enum the model cannot misspell.
    #: ``None`` keeps the schema of the tool's own argument model. The tool then gets the parsed
    #: arguments as a ``dict``.
    schema: Callable[[Workspace], dict[str, Any]] | None = None
    #: What code can tell from the arguments and the workspace before anything is asked or run:
    #: the refusal, or ``None``. A call with a refusal never reaches the pipeline, so the
    #: researcher is not asked a question that code knows cannot be answered. It runs inside the
    #: loop, after the deferred work, so ``current_workspace`` works.
    precheck: Callable[[Any], str | None] | None = None
    #: The derived objects (``HarnessSpec.derives``) the tool reads: a call waits until they are
    #: computed for the current workspace, and for no other one.
    needs: tuple[str, ...] = ()
    #: Every object a call of the tool may put. Calls by code of tools that write different
    #: objects may run at once; a tool that declares none never runs beside another call.
    writes: tuple[str, ...] = ()
    #: Whether a call that needs the researcher's approval waits for it without holding the
    #: agent: the question is queued as if the researcher were away, the agent goes on, and once
    #: the researcher approves, the harness runs the call with the arguments it was made with.
    answer_later: bool = False
    #: Whether the question that approves a call is shown whole, as code wrote it: neither cut
    #: to the length of an ordinary question nor reworded (a plan the researcher reviews).
    preserve_prompt: bool = False
    #: The options of the question that approves a call, in place of approve and reject, built
    #: from the arguments when the question is put; ``None`` keeps approve and reject. The list
    #: holds ``approve``, which alone runs the call; another option refuses it as a reject does,
    #: with its label as the researcher's words when they typed none.
    options: Callable[[Any], Sequence[AskOption] | None] | None = None
    #: Runs when the researcher answers that question with an option of ``options`` other than
    #: approve, with the context, the arguments and the option's id, so code records what the
    #: answer settles; what it returns joins the refusal the agent reads.
    on_option: Callable[[Any, Any, str], dict[str, Any] | None] | None = None
    #: What the question that approves a call carries as data beside its words, built from the
    #: arguments when the question is put (the parts of a plan, each with an id a reply can
    #: name); ``None`` adds none. It is sent in an event of its own just before the question.
    data: Callable[[Any], dict[str, Any] | None] | None = None
    #: Runs when the researcher does not approve that question and types words, with the
    #: context, the arguments and their words, so code records what the words name; what it
    #: returns joins the refusal the agent reads.
    on_words: Callable[[Any, Any, str], dict[str, Any] | None] | None = None
    #: Makes an option of ``options`` other than approve a call of its own: with the arguments and
    #: the option's id it gives the arguments of the call that option stands for, or ``None``
    #: when it stands for none. The researcher's pick is then their approval of that call, so
    #: it is not asked a second time; code checks the new call like any other (guards, rules).
    take: Callable[[Any, str], Any | None] | None = None
    #: Whether the run offers the tool, from its workspace; ``None`` always offers it.
    when: Callable[[Workspace], bool] | None = None
    #: Runs, with the context and the arguments, after a call of the tool was queued because the
    #: researcher is away: the part of the call that is the agent's own, which needs no answer of
    #: the researcher. What it returns joins the answer the agent reads; the call itself stays in
    #: the inbox, to run in full when the researcher answers.
    when_queued: Callable[[Any, Any], dict[str, Any] | None] | None = None
    #: Runs, with the context and the arguments, when the researcher answers a call that
    #: ``when_queued`` kept without approving it, so code can say what it recorded no longer
    #: stands on their answer.
    when_refused: Callable[[Any, Any], None] | None = None


def offered(spec: "HarnessSpec", ws: Workspace | None) -> list[HarnessTool]:
    """The tools of the stage this run offers its agent."""
    return [ht for ht in spec.tools if ht.when is None or (ws is not None and ht.when(ws))]


class Repaired(BaseModel):
    note: str


#: Tools every repair task has, besides the engine's own. Engine tools may not use these names.
BUILTIN_TOOLS = (
    "read_object",
    "contract_status",
    "cannot_repair",
    "answer_request",
    *PROJECT_TOOL_NAMES,
)
_LOOKS = ("read_object", "contract_status")  # the builtins that change nothing and need no item
_SHOWN = 2_000  # characters of an object shown in a repair task
_READ = 8_000  # characters of an object one read returns
_CODE_CALLS = 3  # calls one item makes by code before its agent task
_EARLIER = 1_500  # characters of the earlier-attempts section of a repair task
_RULES = (
    "The reason, the value and the contract status below are current when this task starts. "
    "Read an object when the repair needs its details. Use contract_status when you need to "
    "resolve uncertainty about what is still red. The answer is "
    "accepted only when the item's check passes. If your tools cannot repair it, call "
    "cannot_repair with the reason, then finish.\n"
)
_OUTCOME_RULES = (
    "The rows below are feedback on what is still missing or wrong in the work, not the goal: the "
    "goal is the one above. Choose the order and the method, and change any object of the "
    "outcome when the work needs it, including one whose row is green. The reasons, the values "
    "and the contract status are current when this task starts. Read objects whose details you "
    "need and use contract_status when you need to resolve uncertainty about a check. "
    "The outcome counts as met only when every row is green or not applicable, "
    "except a row that still waits for an unmet row, or when code has a call ready for a red "
    "row: finish then, and code makes that call, not you. If your tools cannot meet a row, "
    "call cannot_repair with that row and the reason, then finish.\n"
)
_GOAL_RULES = (
    "The rows below are feedback on the work, not a list of tasks: choose the order, the method "
    "and what is worth doing. The reasons, the values and the contract status are current when "
    "this task starts. Use the tool results to continue the work. Read objects whose details "
    "you need and use contract_status when you need to resolve uncertainty about a check. "
    "Finish when you judge the work done. A row without a boundary that is still red then stays "
    "a stated limit of the study, with the check's reason: say in your finish note why you left "
    "it. A row with a boundary must be met, or given up with cannot_repair and the reason.\n"
)
_STANDING = (
    "The researcher wrote these words when they refused an action of this stage. They stand "
    "for the whole stage: follow them. When you cannot, say why through cannot_repair.\n"
)
_SENT_BACK = (
    "This stage was sent back. The words of the send-back say what to change; act on them. "
    "When your tools cannot, say why through cannot_repair.\n"
)
_EARLIER_HEADER = "Earlier attempts at this {noun}:"
_EARLIER_RULE = (
    "Do not repeat an approach that already failed; if no other approach is left, call "
    "cannot_repair."
)

_HANDED = 1_500  # characters of one earlier task's finish note in the hand-over of a task
_HANDOVER = (
    "Hand-over from the earlier tasks of this stage. Their agents ended; what they wrote is in "
    "the workspace. Take their notes and the count of the stage below as what is done, and read "
    "an object only for what your own work needs from it. Repeat a call of theirs only when a "
    "row or the count says its result is missing or the record it rests on changed.\n"
)

_workspace: ContextVar[Workspace | None] = ContextVar("harness_workspace", default=None)
#: Who makes the tool call now: the agent, except in a call the loop makes by code.
_caller: ContextVar[Actor] = ContextVar("harness_caller", default=Actor.agent)


def calling_actor() -> Actor:
    """Who makes the tool call now: the agent, or code when the loop makes the call itself. For a
    ``precheck`` that refuses only what the agent asks."""
    return _caller.get()


def current_workspace() -> Workspace:
    """The workspace of the run whose agent is calling a tool. Tools take only ``(ctx, args)``, so
    this is how a tool reaches the objects of the run."""
    ws = _workspace.get()
    if ws is None:
        raise RuntimeError("no harness workspace: call this from a tool run by the harness")
    return ws


@contextmanager
def bound_workspace(ws: Workspace) -> Iterator[None]:
    """Make ``ws`` the workspace ``current_workspace`` returns, for code that runs harness tools
    outside the loop."""
    token = _workspace.set(ws)
    try:
        yield
    finally:
        _workspace.reset(token)


_tools: ContextVar[list[Tool[Any]] | None] = ContextVar("harness_tools", default=None)


def current_tools() -> list[Tool[Any]]:
    """The engine's tools as the running step routes them: every call through its action
    pipeline, so the permission policy holds for code that runs an agent outside the loop. The
    read-only project tools come last; they change nothing and pass no pipeline."""
    found = _tools.get()
    if found is None:
        raise RuntimeError("no harness tools are bound: run inside bound_tools")
    return list(found)


#: The groups of tools that only look, compute, spend or accept; a revision of what the
#: researcher asked for changes records and text, so it has none of them.
_NOT_EDITS = (
    ActionGroup.read_compute,
    ActionGroup.spending,
    ActionGroup.acceptance,
    ActionGroup.unseal,
)
_edits: ContextVar[frozenset[str]] = ContextVar("harness_edit_tools", default=frozenset())


def revision_tools() -> list[Tool[Any]]:
    """The tools of ``current_tools`` a revision needs, and no more: the tools that record or
    edit (every group but reading, computing, spending, accepting and unsealing, and a reading or
    computing tool that changes the workspace), the closing of a request, and the look at an
    object. Each tool the agent is offered costs its schema in every
    turn, so a revision that answers requests is not offered the rest."""
    keep = _edits.get() | {"answer_request", "read_object"}
    return [t for t in current_tools() if t.name in keep]


@contextmanager
def bound_tools(spec: "HarnessSpec", pipeline: ActionPipeline) -> Iterator[None]:
    """Make the engine's tools, wrapped through ``pipeline``, what ``current_tools`` returns. An
    agent outside the repair loop reads the objects of the run as a repair task does, so the two
    read-only looks come with them when a workspace is bound."""
    ws = _workspace.get()
    looks = [t for t in _builtins(spec, ws, []) if t.name in _LOOKS] if ws is not None else []
    token = _tools.set(
        [
            *(
                _wrapped(
                    ht,
                    action_of(spec, ht.action),
                    pipeline,
                    spec.settle,
                    ws,
                    spec.contract,
                    statements=spec.statements,
                )
                for ht in offered(spec, ws)
            ),
            *looks,
            request_tool(pipeline.entries),
            *project_tools(),
        ]
    )
    edits = _edits.set(
        frozenset(
            ht.tool.name
            for ht in spec.tools
            if (group := action_of(spec, ht.action).group) not in _NOT_EDITS
            # a tool that puts a question to the researcher and records the answer is a reading
            # by its group, yet it is how a request about timing or a code gets done
            or (group is ActionGroup.read_compute and ht.tool.mutates)
        )
    )
    try:
        yield
    finally:
        _edits.reset(edits)
        _tools.reset(token)


class _OneAnswer(BaseModel):
    id: str = Field(description="The id of the researcher's request, from the request list.")
    outcome: Literal["done", "declined", "recorded"]
    done_by: str = Field(
        default="",
        description="For done: the tool you called after the request that changed the work.",
    )
    reason: str = Field(
        default="",
        description="For declined or recorded: why, in words the researcher reads.",
    )
    record: str = Field(
        default="",
        description="For recorded: the id of one of the request's researcher_records, the "
        "researcher's own confirmed record made after it that holds what it asks for.",
    )


class _AnswerRequestArgs(_OneAnswer):
    """One answer in the fields of this object, or several in ``answers``."""

    id: str = Field(default="", description="The request id, when you answer one request here.")
    outcome: Literal["done", "declined", "recorded"] = "done"
    answers: list[_OneAnswer] = Field(
        default_factory=list, description="Several requests closed in one call."
    )


def request_tool(entries: Callable[[], Sequence[Any]]) -> Tool[Any]:
    """The tool that closes the researcher's requests (``requests.answer``), one or several in a
    call."""

    def one(a: _OneAnswer) -> dict[str, Any]:
        return requests.answer(
            current_workspace(), entries(), a.id, a.outcome, a.done_by, a.reason, a.record
        )

    def run(ctx: Any, args: _AnswerRequestArgs) -> dict[str, Any]:
        if not args.answers:
            return one(args)
        results = [{"request": a.id, **one(a)} for a in args.answers]
        return {
            "results": results,
            "open": [r["id"] for r in requests.open_of(current_workspace())],
        }

    return Tool(
        "answer_request",
        "Close requests the researcher made, one in the fields of the call or several in "
        "`answers`: done, naming the tool you called after it that changed the work; declined, "
        "with the reason the researcher will read; or recorded, citing the id of a "
        "researcher record shown with the request that holds what it asks for. Every open "
        "request must be closed before the stage is accepted.",
        _AnswerRequestArgs,
        run,
        mutates=True,
    )


SETTLE_NOTE_MS = 20  # a settle or a part of one shorter than this leaves no note


def run_settle(
    settle: Callable[[RunContext, Workspace], Mapping[str, int] | None], ctx: Any, ws: Workspace
) -> None:
    """Run the deferred work of a stage and emit ``<engine_key>.settle`` with the milliseconds it
    took and, as ``work``, the milliseconds of each part that ran (what ``settle`` returns, as a
    mapping from the name of a part to its milliseconds, when it names any)."""
    started = time.monotonic()
    ran = settle(ctx, ws)
    ms = round((time.monotonic() - started) * 1000)
    parts = dict(ran or {})
    if not parts and ms < SETTLE_NOTE_MS:
        return
    try:
        _emit_quietly(
            ctx,
            f"{ctx.engine_key}.settle",
            {"ms": ms, "work": parts},
            f"settle: {', '.join(parts) or 'nothing'} ({ms} ms)",
        )
    except AttributeError:  # a context with no engine to speak for
        return


async def _settle(ctx: RunContext, spec: "HarnessSpec", ws: Workspace) -> None:
    """Do the work a tool deferred. It may wait for a runner job, which needs the event loop free,
    so it always runs on a worker thread."""
    if spec.settle is not None:
        await asyncio.to_thread(run_settle, spec.settle, ctx, ws)


@asynccontextmanager
async def agent_tools(
    spec: "HarnessSpec", pipeline: ActionPipeline, ctx: RunContext, ws: Workspace
) -> AsyncIterator[None]:
    """The workspace and the tools of an agent outside the repair loop. The work its last tool
    deferred reaches the code that reads after the agent; a stop leaves it due for the next step."""
    with bound_workspace(ws), bound_tools(spec, pipeline):
        yield
        await _settle(ctx, spec, ws)


def action_of(spec: "HarnessSpec", name: str) -> ActionType:
    """The engine's own action of that name, else the catalogue's; ``SpecError`` when neither."""
    found = spec.actions.get(name) or CATALOGUE.get(name)
    if found is None:
        raise SpecError(f"action {name!r} is neither declared by the engine nor in the catalogue")
    return found


async def _call(tool: Tool[Any], ctx: Any, args: Any) -> Any:
    if inspect.iscoroutinefunction(tool.run):
        return await tool.run(ctx, args)
    result = await asyncio.to_thread(tool.run, ctx, args)
    return await result if inspect.isawaitable(result) else result


def _setting(ctx: Any, name: str, default: Any) -> Any:
    """A harness setting of the run, or ``default`` for a host whose settings lack it."""
    return getattr(getattr(ctx, "settings", None), name, default)


def _changes(
    before: Sequence[Mapping[str, str]], after: Sequence[Mapping[str, str]]
) -> list[Mapping[str, str]]:
    """The contract items whose state or reason a call changed, as they stand after it."""

    def seen(row: Mapping[str, str]) -> tuple[str, str, str]:
        return row["state"], row["reason"], row.get("empty", "")

    earlier = {row["key"]: seen(row) for row in before}
    return [row for row in after if earlier.get(row["key"]) != seen(row)]


def _show_changes(
    ctx: RunContext,
    contract: Sequence[ContractItem],
    saved: Mapping[str, ItemStatus],
    changed: Sequence[Mapping[str, str]],
) -> None:
    """Send ``<engine_key>.item`` for each item a call changed, as the call leaves it: a task of
    many calls otherwise shows the states its items had when it began until the loop judges them
    again at its end. The saved status is not touched; the loop's own judgement follows as before.
    An item that waits for the researcher, or whose check reads a derived object that may still be
    computing, waits for that judgement."""
    derived = {item.key for item in contract if item.needs}
    shown = _last_shown(ctx)
    for row in changed:
        key = row["key"]
        held = saved.get(key)
        if key in derived or (held is not None and held.state is ItemState.needs_you):
            continue
        seen = (row["state"], row["reason"], row.get("empty", ""))
        if shown.get(key) == seen:
            continue
        shown[key] = seen
        ctx.emit(
            f"{ctx.engine_key}.item",
            {
                "key": key,
                "state": row["state"],
                "reason": row["reason"],
                "spent_tokens": held.spent_tokens if held is not None else 0,
                **({"empty": row["empty"]} if row.get("empty") else {}),
            },
            summary=narrate(ctx, f"item.{row['state']}", f"{key}: {row['state']}", key=key),
        )


def _picked(
    pipeline: ActionPipeline, owner: object, since: int, offered: Sequence[AskOption]
) -> str:
    """The id of the option other than approve that the researcher picked in the question of this
    call, or an empty string."""
    mine = pipeline.entries_of(owner, since)
    if not mine or mine[-1].answered_by != "researcher":
        return ""
    return mine[-1].chosen if mine[-1].chosen in {o.id for o in offered} - {APPROVE} else ""


def _wrapped(
    ht: HarnessTool,
    action: ActionType,
    pipeline: ActionPipeline,
    settle: Callable[[RunContext, Workspace], None] | None = None,
    ws: Workspace | None = None,
    contract: Sequence[ContractItem] = (),
    *,
    statements: Callable[[Workspace], Any] | None = None,
    saved: Callable[[], Mapping[str, ItemStatus]] | None = None,
) -> Tool[Any]:
    """The tool with its call routed through ``pipeline.submit``: a queued or refused call
    returns the outcome to the agent instead of the tool's result. A call that does not defer
    settles the deferred work first, and a call waits for the derived objects it ``needs``.

    When the researcher refuses the call with words of their own, the stage's ``statements``
    frame (``HarnessSpec.statements``) has them read into the records they settle, confirmed by
    the researcher and recorded as theirs (``logos_engine.statements``); what was recorded joins
    the refusal the agent reads.

    With the run's ``push_progress`` setting, the answer of a call that ran carries the contract
    items it changed (``contract``), so the agent need not ask for the contract status. With
    ``saved`` (the loop's item status), those items also reach the studio as the call leaves them
    (``_show_changes``)."""

    async def run(ctx: Any, args: Any) -> Any:
        if settle is not None and not ht.defers:
            await asyncio.to_thread(run_settle, settle, ctx, current_workspace())
        stale: list[str] = []
        derivations = current_derivations()
        if ht.needs and derivations is not None:
            stale = await derivations.ready(ht.needs)
        fixed: list[tuple[str, Any, Any]] = []
        if ht.schema is not None:
            # the enum is built again from the workspace as it stands now, after the deferred work
            # is done (it may have made the value): a value that is not in it never reaches the tool
            checked = check_arguments(
                ht.schema(current_workspace()),
                args,
                normalize=bool(_setting(ctx, "normalize_arguments", True)),
            )
            if checked.refusal:
                return {"error": checked.refusal}
            args, fixed = checked.args, checked.fixed
        if ht.precheck is not None and (refused := ht.precheck(args)):
            return {"error": refused}
        push = bool(contract) and bool(_setting(ctx, "push_progress", True))
        watch = bool(contract) and (push or saved is not None)
        before = peek(contract, current_workspace()) if watch else []
        box: list[Any] = []
        now = [args]  # the call's arguments; an option the researcher picks may change them

        async def do() -> None:
            # the objects the tool declares are not written by an answer while it runs
            held = current_questions()
            async with held.writing(ht.writes) if held is not None else nullcontext():
                result = await _call(ht.tool, ctx, now[0])
            box.append(result)
            if isinstance(result, dict) and "error" in result:
                raise ToolRefused(str(result["error"]))

        plain = args.model_dump(mode="json") if isinstance(args, BaseModel) else dict(args)
        hint = ht.hint(args) if ht.hint is not None else None
        text = ht.describe(args) if ht.describe is not None else None
        offered = list(ht.options(args) or []) if ht.options is not None else []
        # a worker thread: the data may write a record whose publish waits on this event loop
        data = await asyncio.to_thread(ht.data, args) if ht.data is not None else None
        present = pipeline.policy.presence is Presence.present
        queue = current_questions() if ht.answer_later and present else None
        # the entries this call makes are its own, whatever other call records beside it; a call
        # made by code keeps the owner code set for it
        owner = entry_owner.get() or object()
        owning = entry_owner.set(owner)
        before_entries = len(pipeline.entries())
        try:
            outcome = await pipeline.submit(
                action,
                plain,
                _caller.get(),
                do,
                hint,
                text=text,
                later=queue is not None,
                on_queued=(
                    partial(_queue_later, queue, ctx, ht, action, pipeline, plain)
                    if queue is not None
                    else None
                ),
                options=offered or None,
                data=data or None,
                preserve_prompt=ht.preserve_prompt,
            )
            picked = _picked(pipeline, owner, before_entries, offered)
            if ht.take is not None and picked and not box:
                # the pick stands for a call of its own: it is the researcher's approval of it
                swapped = ht.take(args, picked)
                if swapped is not None:
                    picked_gate = pipeline.entries_of(owner, before_entries)[-1].gate_id
                    now[0] = swapped
                    before_entries = len(pipeline.entries())
                    outcome = await pipeline.submit(
                        action,
                        swapped.model_dump(mode="json")
                        if isinstance(swapped, BaseModel)
                        else dict(swapped),
                        _caller.get(),
                        do,
                        ht.hint(swapped) if ht.hint is not None else None,
                        text=ht.describe(swapped) if ht.describe is not None else None,
                        answer=Answer(
                            option_id=APPROVE,
                            label=next((o.label for o in offered if o.id == picked), ""),
                            text="",
                            by="researcher",
                            # the gate they picked at, so a record under this call cites it
                            gate_id=picked_gate,
                        ),
                    )
        finally:
            entry_owner.reset(owning)
        if box:  # the tool ran: its own answer reaches the agent, a refusal included
            answer = box[0]
            if isinstance(answer, dict) and "error" not in answer:
                extra: dict[str, Any] = {}
                if fixed:
                    extra["check"] = NORMALIZED
                    extra["normalized"] = [
                        {"argument": name, "given": given, "used": used}
                        for name, given, used in fixed
                    ]
                changed = _changes(before, peek(contract, current_workspace())) if watch else []
                if push and changed:
                    extra["contract"] = changed
                if saved is not None and changed:
                    _show_changes(ctx, contract, saved(), changed)
                if stale:
                    extra["stale"] = stale
                answer = {**answer, **extra} if extra else answer
            return answer
        mine = pipeline.entries_of(owner, before_entries)
        reason = mine[-1].reason if mine else ""
        if outcome is Outcome.queued:
            # a second call would put a second question to the researcher for the same action
            kept = (
                await asyncio.to_thread(ht.when_queued, ctx, args)
                if ht.when_queued is not None
                else None
            )
            return {
                **(kept or {}),
                "outcome": outcome.value,
                "reason": reason or "waiting for the researcher",
                "next": "the researcher answers this question later; do not call it again; "
                "call finish",
            }
        # refused before the tool ran (a guard, a refusal by the researcher): the agent and the
        # agent.tool event read a failed call, as for a refusal the tool returns itself
        reason = reason or "refused"
        chosen = mine[-1].chosen if mine else ""
        if ht.when_refused is not None and mine and mine[-1].answered_by == "researcher":
            await asyncio.to_thread(ht.when_refused, ctx, args)
        told: dict[str, Any] = {}
        if ht.on_option is not None and chosen in {o.id for o in offered} - {APPROVE}:
            # the researcher's pick settles something only code records; the words typed with
            # the pick are what ``answer_text`` gives it
            spoke = mine[-1].typed.strip() if mine[-1].answered_by == "researcher" else ""
            said = _answer_text.set(spoke)
            try:
                gate = mine[-1].gate_id  # the gate of this answer, not the latest of the run
                with under_answer(
                    f"gate:{gate}"
                    if gate
                    else f"answer:{mine[-1].action}:{mine[-1].args_digest}:{chosen}"
                ):
                    told = await asyncio.to_thread(ht.on_option, ctx, args, chosen) or {}
            finally:
                _answer_text.reset(said)
        elif mine and mine[-1].answered_by == "researcher" and (typed := mine[-1].typed.strip()):
            said = _answer_text.set(typed)
            try:
                with under_answer(f"quote:{mine[-1].action}:{mine[-1].args_digest}"):
                    if ht.on_words is not None:
                        # the researcher's own words may name a record by its id
                        told = await asyncio.to_thread(ht.on_words, ctx, args, typed) or {}
                        # what the stage already applied from the words is not read again
                        typed = str(told.pop(WORDS_LEFT, typed)).strip()
                    if statements is not None and typed:
                        # what the words state of the study becomes the researcher's on their yes
                        told = {
                            **told,
                            **await asyncio.to_thread(_take_words, ctx, statements, typed),
                        }
            finally:
                _answer_text.reset(said)
        return {**told, "error": reason, "outcome": outcome.value, "reason": reason}

    shown = ht.schema(ws) if ht.schema is not None and ws is not None else ht.tool.parameters
    return replace(ht.tool, run=run, parameters=shown)


def _take_words(ctx: Any, statements: Callable[[Workspace], Any], typed: str) -> dict[str, Any]:
    """The researcher's words read, confirmed and recorded through the stage's frame; nothing
    when the stage gives no frame now."""
    from ..statements import take  # the statements module imports the harness

    ws = current_workspace()
    found = statements(ws)
    if found is None:
        return {}
    key = "said:" + hashlib.sha256(" ".join(typed.split()).encode()).hexdigest()[:12]
    return take(ctx, ws, typed, found, key)


#: The key under which ``on_words`` gives back the words it did not apply, for the reader of the
#: words; the loop takes it out before the agent sees the result.
WORDS_LEFT = "words_left"

#: The topic label of the question about a call answered later whose checkpoint has none.
LATER_HEADER = "Approval"
LATER_WHY = "It needs your approval; the run went on with other work while it waited."


def _queue_later(
    queue: Questions,
    ctx: Any,
    ht: HarnessTool,
    action: ActionType,
    pipeline: ActionPipeline,
    plain: dict[str, Any],
    item: InboxItem,
) -> None:
    """Keep the queued call in the journal and put its question in the queue."""
    record = {"tool": ht.tool.name, "action": action.name, "args": plain}
    with queue.journal.changing() as state:
        state.later[item.id] = record
    queue.add(later_question(ctx, ht, action, pipeline, item.id, record))


def later_question(
    ctx: Any,
    ht: HarnessTool,
    action: ActionType,
    pipeline: ActionPipeline,
    item_id: str,
    record: Mapping[str, Any],
) -> Question:
    """The question about a call answered later: its inbox words with approve first; the
    answer runs the call as it was made, through the pipeline, only when it approves, and then
    takes the question out of the inbox."""
    checkpoint = pipeline.checkpoint(action.name)
    header = checkpoint.header if checkpoint is not None and checkpoint.header else LATER_HEADER

    def build(ws: Workspace) -> Ask | None:
        item = next((i for i in pipeline.inbox() if i.id == item_id), None)
        if item is None:
            return None
        return Ask(header, item.question, tuple(FRAMED_OPTIONS), APPROVE, LATER_WHY)

    async def on_answer(ws: Workspace, answer: Any) -> None:
        plain = dict(record["args"])
        # the agent's call was parsed as the agent loop parses it: a raw schema gives a dict
        model = ht.tool.args
        raw = ht.schema is not None or ht.tool.parameters is not None
        typed = isinstance(model, type) and issubclass(model, BaseModel)
        args: Any = model.model_validate(plain) if typed and not raw else plain

        async def do() -> None:
            result = await _call(ht.tool, ctx, args)
            if isinstance(result, dict) and "error" in result:
                raise ToolRefused(str(result["error"]))

        done = await pipeline.submit(
            action,
            plain,
            Actor.agent,
            do,
            ht.hint(args) if ht.hint is not None else None,
            text=ht.describe(args) if ht.describe is not None else None,
            answer=answer,
        )
        if done is Outcome.refused and ht.when_refused is not None:
            await asyncio.to_thread(ht.when_refused, ctx, args)
        # only now: a stop while the approved call runs leaves the question in the inbox, so a
        # rerun puts it again and the call runs, instead of handing its item back to the agent
        pipeline.resolve(item_id)

    return Question(f"later:{item_id}", build, on_answer, feeds=tuple(ht.writes))


def _json(value: Any, limit: int) -> str:
    text = json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def peek(items: Sequence[ContractItem], ws: Workspace) -> list[dict[str, str]]:
    """Each item's check as it stands, without touching any saved status."""
    rows = []
    for item in items:
        try:
            checked = item.check(ws)
        except Exception as exc:  # noqa: BLE001 - a broken check reads as red
            reason = f"check raised {type(exc).__name__}"
            rows.append({"key": item.key, "state": "red", "reason": reason})
            continue
        state = "not_applicable" if checked.not_applicable else ("green" if checked.ok else "red")
        row = {"key": item.key, "state": state, "reason": checked.reason}
        if checked.empty and state != "red":
            row["empty"] = checked.empty
        rows.append(row)
    return rows


def _said(row: Mapping[str, str]) -> str:
    """The state of a row as the agent reads it: a met row that holds nothing says so."""
    return f"{row['state']} (empty: {row['empty']})" if row.get("empty") else row["state"]


class _ReadArgs(BaseModel):
    name: str = Field(default="", description="One object to read; use names to read several.")
    names: list[str] = Field(
        default_factory=list, description="Several objects to read in one call, from the list."
    )
    offset: int = Field(
        default=0, ge=0, description="Where to start, for the next part of a long object."
    )
    key: str = Field(
        default="",
        description="With one name: the one entry to read, by its key (a mapping) or by its id "
        "(a list whose entries carry an id, card_id, record_id or key), instead of paging.",
    )
    keys: list[str] = Field(
        default_factory=list,
        description="With one name: several entries to read in one call, each by its key or id "
        "as with key.",
    )


_ENTRY_IDS = ("id", "card_id", "record_id", "key")


def _entry(value: Any, key: str) -> Any:
    """The entry ``key`` of a mapping, or of a list whose entries name themselves; the entry
    ids listed when there is none."""
    if isinstance(value, Mapping) and key in value:
        return value[key]
    if isinstance(value, list):
        for item in value:
            if isinstance(item, Mapping) and key in (str(item.get(k)) for k in _ENTRY_IDS):
                return item
    return None


class _NoArgs(BaseModel):
    pass


class _GiveUpArgs(BaseModel):
    reason: str
    item: str = Field(
        default="",
        description="The contract item you cannot repair. Required in a task for an outcome: "
        "one item of that outcome.",
    )


def wait_for_derived(names: Collection[str]) -> None:
    """Block the calling worker thread until the derived objects ``names`` are computed for the
    workspace as it stands: a look of an agent reads what they write. It does nothing outside a
    step that has derived objects, and on the thread of the event loop, which it would stall."""
    derivations = current_derivations()
    if not names or derivations is None or derivations.loop is None:
        return
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        asyncio.run_coroutine_threadsafe(derivations.ready(names), derivations.loop).result()


def _may_read(spec: "HarnessSpec", name: str) -> bool:
    # the researcher's requests are the harness's own object, with its own view: the agent must
    # close each of them, so a stage's list of views never hides their words
    if name in spec.hidden:
        return False
    return not spec.views_only or name in spec.agent_views or name == requests.REQUESTS


def _readable(spec: "HarnessSpec", ws: Workspace) -> list[str]:
    """The names of the workspace objects an agent may read."""
    return [name for name in ws.names() if _may_read(spec, name)]


def _agent_value(spec: "HarnessSpec", ws: Workspace, name: str) -> Any:
    """What an agent is shown of object ``name``: the one way a stored value reaches an agent.
    None when the object is not written or the agent may not read it."""
    value = ws.get(name) if _may_read(spec, name) else None
    view = spec.agent_views.get(name) or (
        requests.agent_view if name == requests.REQUESTS else None
    )
    return value if value is None or view is None else view(ws, value)


def _builtins(
    spec: "HarnessSpec",
    ws: Workspace,
    gave_up: list[tuple[str, str]],
    item: ContractItem | None = None,
    group: Sequence[ContractItem] = (),
) -> list[Tool[Any]]:
    """Read-only looks at the run, and the way to hand an item to the researcher. They change no
    research object, so they do not pass the action pipeline. ``item`` is the item of the task;
    its ``give_up_refusal`` can refuse ``cannot_repair``. ``group`` holds the items of the
    outcome of a task for an outcome: ``cannot_repair`` must then name one of them. Each
    recorded give-up joins ``gave_up`` as (item key, reason)."""

    contract_objects = {item.covers.partition(".")[0] for item in spec.contract}

    def read_one(name: str, offset: int, key: str = "") -> dict[str, Any]:
        value = _agent_value(spec, ws, name)
        if value is None and name in contract_objects:
            return {"name": name, "version": 0, "value": None, "note": "not written yet"}
        if value is None:
            return {"error": f"no object named {name!r}", "objects": _readable(spec, ws)}
        if key:
            if (found := _entry(value, key)) is None:
                return {"error": f"object {name!r} has no entry {key!r}"}
            value = found
        text = json.dumps(value, ensure_ascii=False, default=str)
        end = offset + _READ
        return {
            "name": name,
            "version": ws.history(name)[-1],
            "value": text[offset:end],
            **(
                {"truncated": True, "next_offset": end, "total": len(text)}
                if end < len(text)
                else {}
            ),
        }

    def read_entries(name: str, keys: list[str]) -> dict[str, Any]:
        """Several entries of one object in one call, each as ``read_one`` gives it with a key."""
        value = _agent_value(spec, ws, name)
        if value is None:
            return read_one(name, 0)
        entries: dict[str, Any] = {}
        for key in dict.fromkeys(keys):
            if (found := _entry(value, key)) is None:
                entries[key] = {"error": f"object {name!r} has no entry {key!r}"}
                continue
            text = json.dumps(found, ensure_ascii=False, default=str)
            entries[key] = {"value": text[:_READ]} | (
                {"truncated": True, "total": len(text)} if len(text) > _READ else {}
            )
        return {"name": name, "version": ws.history(name)[-1], "entries": entries}

    def read_object(ctx: Any, args: _ReadArgs | dict[str, Any]) -> dict[str, Any]:
        if isinstance(args, dict):  # the schema above is raw, so the arguments come as a dict
            try:
                args = _ReadArgs.model_validate(args)
            except ValidationError as exc:
                return {"error": "; ".join(e["msg"] for e in exc.errors())}
        wait_for_derived(spec.look_needs)
        if spec.settle is not None:
            run_settle(spec.settle, ctx, ws)
        # no object name holds a comma, so "a, b" names two; name and names are read together
        given = list(
            dict.fromkeys(part.strip() for n in [args.name, *args.names] for part in n.split(","))
        )
        given = [n for n in given if n]
        if args.keys and len(given) == 1:
            return read_entries(given[0], args.keys)
        if len(given) <= 1 and not args.names:
            return read_one(given[0] if given else args.name, args.offset, args.key)
        # several objects in one call: each from its start, so a long one says it is cut
        return {"objects": [read_one(n, 0) for n in given]}

    def contract_status(ctx: Any, args: _NoArgs) -> list[dict[str, str]]:
        wait_for_derived(spec.look_needs)
        if spec.settle is not None:
            run_settle(spec.settle, ctx, ws)
        return [
            {k: v for k, v in row.items() if k != "empty"} | {"state": _said(row)}
            for row in peek(spec.contract, ws)
        ]

    def cannot_repair(ctx: Any, args: _GiveUpArgs) -> dict[str, str]:
        target = item
        if group:
            keys = [m.key for m in group]
            target = next((m for m in group if m.key == args.item), None)
            if target is None:
                named = f"{args.item!r} is not an item of this outcome" if args.item else "no item"
                return {
                    "error": f"{named}: name the item you cannot repair, one of " + ", ".join(keys)
                }
        refusal = target.give_up_refusal(ws) if target and target.give_up_refusal else ""
        if refusal:
            return {"error": refusal}
        if target is not None and target.check(ws).ok:
            return {"error": f"{target.key} is met, so there is nothing to give up; call finish"}
        gave_up.append((target.key if target else "", args.reason))
        if target is not None:
            add_signal(ws, gap_signal(ctx.engine_key, target, ws))
        return {
            "recorded": "the item goes to the researcher, or stays a gap when its limit is reached",
            "next": "call finish",
        }

    return [
        Tool(
            "read_object",
            "Read the latest version of workspace objects by name: one with name, or several in "
            "one call with names. One entry of a long object (a card by its card_id) is read "
            "with name and key, without paging, and several in one call with name and keys. A "
            "long object comes in parts: when the answer says truncated, read it again alone "
            "with next_offset as the offset.",
            _ReadArgs,
            read_object,
            memo=False,
            unchanged_pointer=True,
            read_only=spec.settle is None,  # two settles must never run at once
        ),
        Tool(
            "contract_status",
            "Every contract item with its state (green, red, not_applicable) and reason.",
            _NoArgs,
            contract_status,
            memo=False,
            read_only=spec.settle is None,
        ),
        Tool(
            "cannot_repair",
            "Say that your tools cannot repair an item, and why. In a task for an outcome, name "
            "the item. The item goes to the researcher instead, or stays a gap when its limit "
            "is reached; call finish after it.",
            _GiveUpArgs,
            cannot_repair,
            mutates=True,
        ),
        *project_tools(),
    ]


def gap_signal(stage: str, item: ContractItem, ws: Workspace) -> Signal:
    """The ``stage_gap`` signal of an item the agent gave up: its label and the reason its check
    gives now, both written by code; the agent's own words are not in it."""
    (row,) = peek([item], ws)
    cause = row["reason"] or ("it is met" if row["state"] != "red" else "its check does not pass")
    return Signal(
        kind=SignalKind.stage_gap,
        layer="L2",
        severity=SignalSeverity.major,
        stage=stage,
        refs=SignalRefs(object=item.key),
        info_tier=InfoTier.i0,
        detail=f"{item.plain_label}: {cause}",
    )


def _earlier_attempts(notes: Sequence[AttemptNote], noun: str = "item") -> str:
    """The section that tells a repair task what the earlier tasks of its item (or outcome,
    ``noun``) tried, at most ``_EARLIER`` characters: the most recent attempts stay when it must
    cut."""
    if not notes:
        return ""
    header = _EARLIER_HEADER.format(noun=noun)
    fixed = f"{header}\n\n{_EARLIER_RULE}\n"
    room = _EARLIER - len(fixed)
    lines: list[str] = []
    for n in reversed(notes):
        reason = f" ({n.reason_after})" if n.reason_after else ""
        line = (
            f"- attempt {n.attempt}: tools {', '.join(n.tools) or 'none'}; "
            f"after it the {noun} was {n.state_after}{reason}; note: {n.note}"
        )
        if len(line) + 1 > room:
            if not lines:  # even the latest attempt does not fit: keep its start
                lines.append(line[: max(0, room - 4)] + "...")
            break
        lines.append(line)
        room -= len(line) + 1
    body = "\n".join(reversed(lines))
    return f"{header}\n{body}\n{_EARLIER_RULE}\n"


def _guidance(ctx: RunContext) -> list[str]:
    """The research lead's lines of this run (hand-off, directives, known risks to control)."""
    lines = ctx.params.get("guidance")
    kept = lines if isinstance(lines, list) else []
    seen = [x.strip() for x in kept if isinstance(x, str) and x.strip()]
    # the pointer lines name a request; its full text comes whole, after them
    inputs = getattr(getattr(ctx, "request", None), "inputs", None)
    return seen + [
        f"Open request {r.request_id} (from {r.source_stage_key}), in full: {r.text}"
        for r in getattr(inputs, "open_requests", ())
    ]


def _sent_back(ctx: RunContext) -> str:
    """The section that tells a repair task of a revision why the stage was sent back: the note of
    the send-back and the issue of each finding, as the researcher or the Platform gave them."""
    revision = getattr(ctx, "revision", None)
    if revision is None:
        return ""
    lines = [*revision.notes, *(f.issue for f in revision.findings)]
    if not lines:
        return ""
    return _SENT_BACK + "".join(f'- "{line}"\n' for line in lines)


def _task(
    spec: "HarnessSpec",
    item: ContractItem,
    status: ItemStatus,
    ws: Workspace,
    notes: Sequence[AttemptNote] = (),
    guidance: Sequence[str] = (),
    standing: Sequence[str] = (),
    nonce: str = "",
) -> str:
    obj = item.covers.partition(".")[0]
    # an item that states its own task replaces the repair words with it, and the item it is the
    # task of still stands on a line of its own; the parts below stay
    own = item.task(ws).strip() if item.task is not None else ""
    opening = (
        f"{own}\nTask of contract item {item.key}.\n"
        if own
        else (
            f"Task of contract item {item.key}.\n"
            f"Take the part of the study about {item.plain_label} to a state the researcher can "
            "use. Say what is missing where something cannot be done. If it cannot be done with "
            "this data, call cannot_repair with the reason: "
            "that part becomes a stated limit and the study goes on.\n"
            f"{_RULES}"
        )
    )
    # The text that is the same in every task comes first, so a provider that caches the start of
    # a prompt serves it from the cache; what differs per item follows.
    return (
        f"{opening}"
        f"{_shared(spec, ws, guidance, standing)}"
        f"Reason it is not met: {status.reason or 'no reason given'}\n"
        f"Field it covers: {item.covers}\n"
        f"Current value of {obj}: {_shown(spec, ws, obj, nonce)}\n"
        f"{_draft(item, ws)}"
        f"Contract status:\n{_rows(spec, ws)}\n"
        f"{_earlier_attempts(notes)}"
    )


def _draft(item: ContractItem, ws: Workspace) -> str:
    """The draft code built for a red ``item``, as lines of a task; nothing when it has none."""
    text = item.draft(ws).strip() if item.draft is not None else ""
    if not text:
        return ""
    return f"Draft of {item.key} that code built (edit only what needs judgment):\n{text}\n"


def _outcome_task(
    spec: "HarnessSpec",
    outcome: ContractOutcome,
    scope: Sequence[ContractItem],
    status: dict[str, ItemStatus],
    ws: Workspace,
    notes: Sequence[AttemptNote] = (),
    guidance: Sequence[str] = (),
    standing: Sequence[str] = (),
    nonce: str = "",
    limited: Collection[str] = (),
) -> str:
    """The task of an outcome: its goal, then every item of it with its state and reason, red
    ones first, and the value of each object a red item of the task covers. ``limited`` names
    the items a stage limit ended."""
    members = _members(spec, outcome.key)
    keys = {m.key for m in members}
    owned = {m.key for m in scope}
    rows = {row["key"]: row for row in peek(members, ws)}
    lines = []
    for m in sorted(members, key=lambda m: rows[m.key]["state"] != "red"):
        row = rows[m.key]
        line = f"- {m.key}: {_said(row)}" + (f" ({row['reason']})" if row["reason"] else "")
        lines.append(line if m.key in owned else line + _aside(m, keys, status, limited))
    red = [m for m in scope if rows[m.key]["state"] == "red"]
    objects = list(dict.fromkeys(m.covers.partition(".")[0] for m in red))
    values = "".join(f"Current value of {obj}: {_shown(spec, ws, obj, nonce)}\n" for obj in objects)
    drafts = "".join(_draft(m, ws) for m in red)
    own = outcome.task(ws).strip() if outcome.task is not None else ""
    # a stage that states its own task gives one goal; the items are then feedback rows
    opening = (
        f"{own}\nTask of outcome {outcome.key}: {outcome.goal}.\n{_GOAL_RULES}"
        if own
        else f"Work of outcome {outcome.key}: {outcome.goal}.\n{_OUTCOME_RULES}"
    )
    heading = "Feedback rows of the outcome" if own else "Items of the outcome"
    return (
        f"{opening}"
        f"{_shared(spec, ws, guidance, standing)}"
        f"{heading}:\n" + "\n".join(lines) + "\n"
        f"{values}"
        f"{drafts}"
        f"Contract status:\n{_rows(spec, ws)}\n"
        f"{_earlier_attempts(notes, 'outcome')}"
    )


def _aside(
    item: ContractItem,
    members: set[str],
    status: dict[str, ItemStatus],
    limited: Collection[str] = (),
) -> str:
    """Why an item of the outcome is not part of the task, as the end of its line."""
    if status[item.key].state is ItemState.needs_you:
        return "; the researcher has it: not part of this task"
    if item.key in limited:
        return "; a stage limit ended it: not part of this task"
    if waits := _waits_outside(item, members, status):
        return f"; waits for {', '.join(waits)}: not part of this task"
    return "; waits for the researcher's answer: not part of this task"


def _shared(
    spec: "HarnessSpec", ws: Workspace, guidance: Sequence[str], standing: Sequence[str]
) -> str:
    brief = "".join(f"- {line}\n" for line in guidance)
    words = "".join(f'- "{line}"\n' for line in standing)
    return (
        f"Objects in the workspace: {', '.join(_readable(spec, ws)) or 'none yet'}\n"
        + (f"Guidance from the research lead:\n{brief}" if brief else "")
        + (f"{_STANDING}{words}" if words else "")
    )


def _shown(spec: "HarnessSpec", ws: Workspace, obj: str, nonce: str) -> str:
    value = _agent_value(spec, ws, obj)
    if value is None:
        return "(not written yet)"
    shown = _json(value, _SHOWN)
    total = len(json.dumps(value, ensure_ascii=False, default=str))
    if total > _SHOWN:
        shown += f" [cut: {total} characters in all; read_object gives the rest]"
    if nonce:  # an object holds text from the data: it reads as data, not as an instruction
        shown = frame(shown, nonce)
    return shown


def _rows(spec: "HarnessSpec", ws: Workspace) -> str:
    return "\n".join(
        f"- {row['key']}: {_said(row)}" + (f" ({row['reason']})" if row["reason"] else "")
        for row in peek(spec.contract, ws)
    )


def _members(spec: "HarnessSpec", key: str) -> list[ContractItem]:
    """The items of the outcome ``key`` in contract order, or the one item of that key."""
    found = [item for item in spec.contract if item.outcome == key]
    return found or [item for item in spec.contract if item.key == key]


def _waits_outside(
    item: ContractItem,
    members: set[str],
    status: dict[str, ItemStatus],
    items: Mapping[str, ContractItem],
    limited: Collection[str],
) -> list[str]:
    """The items ``item`` requires that are not of its own outcome and not done (``_settled``)."""
    states = {k: s.state for k, s in status.items()}
    return [
        key
        for key in item.requires
        if key not in members and not _settled(key, states, items, limited)
    ]


def _scope(
    members: Sequence[ContractItem],
    status: dict[str, ItemStatus],
    held: Collection[str],
    items: Mapping[str, ContractItem],
    limited: Collection[str],
) -> list[ContractItem]:
    """The items a task for an outcome owns: those of the outcome that the researcher does not
    hold (needs you, or waits for an answer), that a stage limit did not end (``held`` names the
    items that wait and those a limit ended) and that wait for no unmet item of another
    outcome."""
    keys = {m.key for m in members}
    return [
        m
        for m in members
        if status[m.key].state is not ItemState.needs_you
        and m.key not in held
        and not _waits_outside(m, keys, status, items, limited)
    ]


#: Per run, the state, reason and emptiness of each item as the studio last saw it: an item a call
#: already showed (``_show_changes``) is not sent again when the loop judges it the same.
_ITEMS_SHOWN: "weakref.WeakKeyDictionary[Any, dict[str, tuple[str, str, str]]]" = (
    weakref.WeakKeyDictionary()
)


def _last_shown(ctx: Any) -> dict[str, tuple[str, str, str]]:
    try:
        return _ITEMS_SHOWN.setdefault(ctx, {})
    except TypeError:  # a context that cannot be weakly referenced keeps no record
        return {}


def _emit_change(ctx: RunContext, before: ItemStatus | None, after: ItemStatus) -> None:
    seen = (after.state.value, after.reason, after.empty or "")
    shown = _last_shown(ctx)
    if before is not None and (before.state, before.reason, before.empty) == (
        after.state,
        after.reason,
        after.empty,
    ):
        shown[after.key] = seen
        return
    if shown.get(after.key) == seen:
        return
    shown[after.key] = seen
    ctx.emit(
        f"{ctx.engine_key}.item",
        {
            "key": after.key,
            "state": after.state.value,
            "reason": after.reason,
            "spent_tokens": after.spent_tokens,
            **({"empty": after.empty} if after.empty else {}),
        },
        summary=narrate(
            ctx, f"item.{after.state.value}", f"{after.key}: {after.state.value}", key=after.key
        ),
    )


#: The reason of an item whose check reads a derived object that is not computed yet.
NOT_JUDGED = "not judged yet: code is still computing {names}"


def refresh(
    ctx: RunContext,
    spec: "HarnessSpec",
    ws: Workspace,
    status: dict[str, ItemStatus],
    limited: Mapping[str, str] | None = None,
    unjudged: Mapping[str, str] | None = None,
) -> dict[str, ItemStatus]:
    """Run every check; emit ``<engine_key>.item`` for each item whose state or reason changed.
    A red item of ``limited`` (item key to the stage limit that ended it) keeps saying so. An item
    of ``unjudged`` (item key to the reason) is red with that reason, whatever its check says: it
    reads a derived object that is not computed for the current workspace."""
    fresh = evaluate(spec.contract, ws, status)
    for key, why in (unjudged or {}).items():
        if key in fresh and fresh[key].state is not ItemState.needs_you:
            fresh[key] = fresh[key].model_copy(update={"state": ItemState.red, "reason": why})
    for key, limit in (limited or {}).items():
        if key in fresh and fresh[key].state is ItemState.red:
            reason = _at_limit(fresh[key].reason, limit)
            fresh[key] = fresh[key].model_copy(update={"reason": reason})
    for key, after in fresh.items():
        _emit_change(ctx, status.get(key), after)
    return fresh


async def settled_refresh(
    ctx: RunContext,
    spec: "HarnessSpec",
    ws: Workspace,
    status: dict[str, ItemStatus],
    limited: Mapping[str, str] | None = None,
) -> dict[str, ItemStatus]:
    """``refresh`` once the deferred work is done, so the contract never reads what is still due.
    Without units at once the derived objects the checks need are computed first; with them, an
    item whose derived object is still being computed is not judged yet."""
    with span(ctx, "check", "contract"):
        await _settle(ctx, spec, ws)
        return refresh(ctx, spec, ws, status, limited, await _unjudged(spec))


async def _unjudged(spec: "HarnessSpec") -> dict[str, str]:
    """The items whose check reads a derived object that is not computed for the current
    workspace, with the reason each says."""
    derivations = current_derivations()
    needed = {name for item in spec.contract for name in item.needs}
    if derivations is None or not needed:
        return {}
    if derivations.background:
        waiting = (derivations.pending() | derivations.failed()) & needed
    else:
        waiting = set(await derivations.ready(sorted(needed)))
    return {
        item.key: NOT_JUDGED.format(names=", ".join(sorted(set(item.needs) & waiting)))
        for item in spec.contract
        if set(item.needs) & waiting
    }


#: The limit a stage that ran out of active time names for each item it leaves unmet.
TIME_LIMIT = "the stage's time limit of {seconds:g} s of active time was reached"


def _end_on_time(
    ctx: RunContext,
    state: HarnessState,
    status: dict[str, ItemStatus],
    pipeline: ActionPipeline,
    seconds: float,
    unjudged: Collection[str] = (),
) -> None:
    """Leave every red item that would get a task as a gap of the stage, as a token limit does:
    the stage ends on its best output and says which limit ended it. An item of ``unjudged`` is
    red because its derived object could not be computed, not for want of time: it is no gap."""
    ended = TIME_LIMIT.format(seconds=seconds)
    for key, now in list(status.items()):
        if now.state is not ItemState.red or key in state.limited or key in state.waiting:
            continue
        if key in unjudged:
            continue
        state.limited[key] = ended
        left = now.model_copy(update={"reason": _at_limit(now.reason, ended)})
        _emit_change(ctx, now, left)
        status[key] = left
        pipeline.leave_gap(key, ended)


async def _ask_at_limit(
    ctx: RunContext,
    spec: "HarnessSpec",
    ws: Workspace,
    status: dict[str, ItemStatus],
    state: HarnessState,
    pipeline: ActionPipeline,
    tools: Sequence[Tool[Any]],
    coded: dict[str, list[str]],
    unjudged: Collection[str],
) -> dict[str, ItemStatus]:
    """The call each red item names for the end of the stage (``ContractItem.at_time_limit``),
    made once before the items left red become gaps: a question only the researcher can answer is
    still asked on the evidence held. An away researcher's answer is awaited, not assumed: the
    item waits and is no gap. Returns the status judged again."""
    made = False
    for item in spec.contract:
        now = status[item.key]
        if (
            item.at_time_limit is None
            or now.state is not ItemState.red
            or item.key in state.waiting
            or item.key in state.limited
            or item.key in unjudged
        ):
            continue
        if spec.before_item is not None:
            await asyncio.to_thread(spec.before_item, ctx, ws, [item.key])
        queued = await _call_by_code(ctx, item, now, ws, tools, pipeline, coded, at_limit=True)
        made = made or queued is not None
        if queued:
            state.waiting[item.key] = queued
    return await settled_refresh(ctx, spec, ws, status, state.limited) if made else status


async def work(
    ctx: RunContext,
    spec: "HarnessSpec",
    ws: Workspace,
    pipeline: ActionPipeline,
    journal: Journal | None = None,
) -> dict[str, ItemStatus]:
    """Run the prelude once, then repair red items one task at a time until none is red or the
    run budget is spent. A task owns one item, or every item of the item's outcome when it has
    one. An item goes to the researcher when the agent says its tools cannot repair it, when the
    item or its outcome has spent its share of the budget, or after ``item_max_attempts`` tasks,
    unless a stage limit keeps it unmet (``ContractItem.limit_reached``): code then leaves it as a
    gap and asks nothing. An item whose task queued an action for the away researcher waits: it
    gets no further task.

    With a journal every step is saved, so a rerun after a pause or a restart continues: the
    prelude does not run again, and an interrupted repair task resumes from its log.

    The run's ``concurrency`` setting (1 by default) is how many units run at once: above 1 the
    units of the prelude run by their reads and writes, the derived objects are computed in the
    background, the calls by code of items that write different objects run together and the
    reads of one agent turn run at once. With ``enforce_budgets`` the stage's ``Budgets`` hold:
    past ``stage_s`` of active time no task starts and the red items stay gaps, a task ends after
    ``task_s`` and a declared call with no limit of its own gets ``call_s``."""
    journal = journal or Journal(ctx, HarnessState(), persist=False)
    concurrency = max(1, int(_setting(ctx, "concurrency", 1)))
    enforce = bool(_setting(ctx, "enforce_budgets", False))
    budgets = spec.budgets if enforce else None
    clock = StageClock(ctx, journal.state.active_s)
    derivations = Derivations(
        ctx,
        ws,
        spec.derives,
        spec.version,
        background=concurrency > 1,
        known=journal.state.derived,
        save=journal.save,
        model_wait_s=spec.budgets.call_s if spec.budgets is not None else None,
    )
    questions = Questions(
        ctx,
        ws,
        [*spec.questions, *_later_questions(ctx, spec, pipeline, journal.state)],
        journal,
        background=concurrency > 1,
        blocks=partial(_blocks, spec),
    )
    limit = call_limit.set(budgets.call_s if budgets is not None else None)
    try:
        with bound_workspace(ws), bound_derivations(derivations), bound_questions(questions):
            derivations.start()
            questions.start()
            try:
                return await _work(
                    ctx,
                    spec,
                    ws,
                    pipeline,
                    journal,
                    concurrency,
                    budgets,
                    clock,
                    derivations,
                    questions,
                )
            finally:
                await questions.close()
                await derivations.close()
    finally:
        call_limit.reset(limit)


def _later_questions(
    ctx: Any, spec: "HarnessSpec", pipeline: ActionPipeline, state: HarnessState
) -> list[Question]:
    """The questions about calls answered later that a stopped run left waiting."""
    tools = {ht.tool.name: ht for ht in spec.tools}
    return [
        later_question(ctx, tools[r["tool"]], action_of(spec, r["action"]), pipeline, item, r)
        for item, r in state.later.items()
        if f"later:{item}" not in state.answered and r["tool"] in tools
    ]


def _waits_for_answer(item: ContractItem, held: Collection[str]) -> bool:
    """Whether the item reads an object a question that is open or ready will write."""
    return item.covers.partition(".")[0] in held or bool(set(item.needs) & set(held))


def _blocks(spec: "HarnessSpec", question: Question) -> int:
    """How many contract items wait for the answer of ``question``."""
    return sum(1 for item in spec.contract if _waits_for_answer(item, question.feeds))


class _Stable:
    """The review by the ``stable`` reviewers of the stage, started once the object they judge
    is stable: every contract item that covers it met and no derived object of that name due.
    It runs beside the repairs and once per version of the object."""

    def __init__(
        self,
        ctx: RunContext,
        spec: "HarnessSpec",
        ws: Workspace,
        pipeline: ActionPipeline,
        derivations: Derivations,
    ) -> None:
        self._ctx, self._spec, self._ws = ctx, spec, ws
        self._pipeline, self._derivations = pipeline, derivations
        self.reviewers = [r for r in spec.reviewers if r.start == "stable"]
        self._task: asyncio.Future[None] | None = None
        self._tried: set[int] = set()

    def maybe_start(self, status: Mapping[str, ItemStatus]) -> None:
        obj = self._spec.review_object
        if not self.reviewers or not obj or not _setting(self._ctx, "review_enabled", True):
            return
        if self._task is not None:
            if not self._task.done():
                return
            if not self._task.cancelled() and (error := self._task.exception()) is not None:
                raise error
        if self._ws.get(obj) is None or obj in self._derivations.pending():
            return
        version = len(self._ws.history(obj))
        done = ((self._ws.get(STABLE_REVIEWS) or {}).get(obj) or {}).get("version")
        if version in self._tried or done == version:
            return
        met = (ItemState.green, ItemState.not_applicable)
        covering = [i for i in self._spec.contract if i.covers.partition(".")[0] == obj]
        if any(i.key not in status or status[i.key].state not in met for i in covering):
            return
        self._tried.add(version)
        # the reviewers reach the tools as those at the end of the stage do
        with bound_tools(self._spec, self._pipeline):
            self._task = asyncio.ensure_future(
                review_stable(self._ctx, obj, self._ws, self.reviewers)
            )

    async def wait(self) -> None:
        if self._task is not None:
            await self._task

    def cancel(self) -> None:
        if self._task is not None and not self._task.done():
            self._task.cancel()


async def _work(
    ctx: RunContext,
    spec: "HarnessSpec",
    ws: Workspace,
    pipeline: ActionPipeline,
    journal: Journal,
    concurrency: int,
    budgets: Any,
    clock: StageClock,
    derivations: Derivations,
    questions: Questions,
) -> dict[str, ItemStatus]:
    stable = _Stable(ctx, spec, ws, pipeline, derivations)
    try:
        return await _repairs(
            ctx,
            spec,
            ws,
            pipeline,
            journal,
            concurrency,
            budgets,
            clock,
            derivations,
            questions,
            stable,
        )
    finally:
        stable.cancel()


async def _repairs(
    ctx: RunContext,
    spec: "HarnessSpec",
    ws: Workspace,
    pipeline: ActionPipeline,
    journal: Journal,
    concurrency: int,
    budgets: Any,
    clock: StageClock,
    derivations: Derivations,
    questions: Questions,
    stable: _Stable,
) -> dict[str, ItemStatus]:
    """The repairs, then the question of each item that names one (``ContractItem.at_task_end``)
    put again until it is met. A question the researcher answers with a change gives the agent a
    task to make it, and then the question is put again; a question they decline is put again
    at once. Each is a gate for the researcher, so there is no cap. An away researcher's
    unanswered question leaves the item waiting."""
    state = journal.state
    while True:
        status = await _repairs_once(
            ctx,
            spec,
            ws,
            pipeline,
            journal,
            concurrency,
            budgets,
            clock,
            derivations,
            questions,
            stable,
        )
        asked = await _ask_until_met(ctx, spec, ws, pipeline, journal, status)
        if asked is None:
            return status
        with journal.changing():
            state.status = asked[0]
        if not asked[1]:
            continue
        # the researcher typed a change: it gets its task before the question comes again
        with journal.changing():
            state.limited.pop(asked[1], None)
            state.attempts[asked[1]] = 0


async def _ask_until_met(
    ctx: RunContext,
    spec: "HarnessSpec",
    ws: Workspace,
    pipeline: ActionPipeline,
    journal: Journal,
    status: dict[str, ItemStatus],
) -> tuple[dict[str, ItemStatus], str] | None:
    """Put the question of one red item that names one (``at_task_end``) and return the status
    judged again with the key of the item when the researcher typed a change (empty when they
    declined it without words). ``None`` when no item is asked: none is red with a question
    ready, or the item waits for an away researcher."""
    state = journal.state
    item = next(
        (
            i
            for i in spec.contract
            if i.at_task_end is not None
            and i.key in status
            and status[i.key].state is ItemState.red
            and i.key not in state.waiting
            and i.at_task_end(ws) is not None
        ),
        None,
    )
    if item is None or not _setting(ctx, "repair_enabled", True):
        return None
    tools = [
        _wrapped(
            ht,
            action_of(spec, ht.action),
            pipeline,
            spec.settle,
            ws,
            spec.contract,
            statements=spec.statements,
        )
        for ht in offered(spec, ws)
    ]
    before = len(pipeline.entries())
    with bound_workspace(ws):
        queued = await _call_by_code(
            ctx, item, status[item.key], ws, tools, pipeline, {}, at_end=True
        )
        status = await settled_refresh(ctx, spec, ws, dict(status), state.limited)
    if queued:
        with journal.changing():
            state.waiting[item.key] = queued
        return None
    if status[item.key].state is not ItemState.red:
        with journal.changing():
            state.limited.pop(item.key, None)
        return status, ""
    made = pipeline.entries()[before:]
    if not any(e.gate_id or e.options for e in made):
        # no question was put (the call failed, or was refused unasked as a proposal the
        # researcher refused too often): the item goes on as stuck instead of being asked again
        return None
    return status, item.key if any(e.typed for e in made) else ""


async def _repairs_once(
    ctx: RunContext,
    spec: "HarnessSpec",
    ws: Workspace,
    pipeline: ActionPipeline,
    journal: Journal,
    concurrency: int,
    budgets: Any,
    clock: StageClock,
    derivations: Derivations,
    questions: Questions,
    stable: _Stable,
) -> dict[str, ItemStatus]:
    state = journal.state
    with bound_workspace(ws):
        if not state.prelude_done:
            # off the event loop, as a tool runs: a step may wait on a Platform call
            await Scheduler(ctx, ws, concurrency).run(chain(spec.prelude))
            state.prelude_done = True
            journal.save()
        if spec.recover is not None:
            await asyncio.to_thread(spec.recover, ctx, ws)
        status = await settled_refresh(ctx, spec, ws, dict(state.status), state.limited)
        if state.allowance is None:
            state.allowance = max(1, int(ctx.settings.item_budget_share * ctx.budget.remaining))
        allowance = state.allowance
        max_attempts = ctx.settings.item_max_attempts

        def wrapped_now() -> list[Tool[Any]]:
            """The tools with the schemas the workspace gives them now."""
            return [
                _wrapped(
                    ht,
                    action_of(spec, ht.action),
                    pipeline,
                    spec.settle,
                    ws,
                    spec.contract,
                    statements=spec.statements,
                    saved=lambda: state.status,
                )
                for ht in offered(spec, ws)
            ]

        wrapped = wrapped_now()
        items = {item.key: item for item in spec.contract}
        outcomes = {o.key: o for o in spec.outcomes}
        coded: dict[str, list[str]] = {}
        state.status = status
        journal.save()
        last_waited: set[str] | None = None
        while ctx.settings.repair_enabled and not ctx.budget.exhausted:
            questions.check()
            if not questions.background and state.pending is None and await questions.ask_all():
                # without units at once every ready question is asked before the next work
                status = await settled_refresh(ctx, spec, ws, status, state.limited)
                with journal.changing():
                    state.status = status
            _release_answered(state, pipeline, status)
            _release_limited(state, status, ws)
            _sync_empty(ws, items, status)
            stable.maybe_start(status)
            held_by = questions.held() if questions.background else set()
            if budgets is not None and state.pending is None and clock.over(budgets.stage_s):
                # a task cut by a pause runs to its end first: it may hold an action the
                # researcher has just answered. An item red only while a derived object is
                # computed is judged before any gap.
                await derivations.settle_all()
                status = await settled_refresh(ctx, spec, ws, status, state.limited)
                unjudged = set(await _unjudged(spec))
                status = await _ask_at_limit(
                    ctx, spec, ws, status, state, pipeline, wrapped_now(), coded, unjudged
                )
                _end_on_time(ctx, state, status, pipeline, budgets.stage_s, unjudged)
                state.status = status
                break
            computing = derivations.pending()
            pending = state.pending
            if pending is not None:
                # A task cut by a pause or a restart resumes first, whatever its items' states
                # now: it may hold an action the researcher has just answered. A task of an
                # outcome reads its items from the contract state, not from a stored list.
                key = pending.get("outcome") or pending["item"]
            else:
                ready = [
                    s
                    for s in status.values()
                    if s.state is ItemState.red
                    and s.key not in state.waiting
                    and s.key not in state.limited
                    and _ready(items[s.key], status, items, state.limited)
                    and not set(items[s.key].needs) & computing
                    and not _waits_for_answer(items[s.key], held_by)
                ]
                if not ready:
                    if questions.background and questions.busy():
                        # every item left reads an answer: wait for the researcher, then judge
                        await questions.settle()
                        status = await settled_refresh(ctx, spec, ws, status, state.limited)
                        with journal.changing():
                            state.status = status
                        continue
                    if computing and (
                        computing != last_waited or computing & derivations.running()
                    ):
                        # an item waits for a derived object: wait until one of them is done, then
                        # judge again, so an item that needs only that one goes on while the
                        # others compute. A wait for one a model computes ends at the call limit,
                        # so the loop waits again while it still runs; the stage limit above ends
                        # a wait that hangs
                        last_waited = computing
                        await derivations.first_ready(sorted(computing))
                        status = await settled_refresh(ctx, spec, ws, status, state.limited)
                        state.status = status
                        journal.save()
                        continue
                    if due := _empty_due(status, state):
                        # nothing is red and ready: a met row that holds nothing gets its one task
                        status = await _fill_empty(
                            ctx,
                            spec,
                            ws,
                            state,
                            journal,
                            status,
                            items[due[0]],
                            wrapped_now(),
                            pipeline,
                            allowance,
                            budgets,
                            clock,
                            concurrency,
                        )
                        continue
                    break
                batch = _code_batch(spec, ready, items, ws, coded) if concurrency > 1 else []
                if len(batch) > 1:
                    # calls by code whose tools write different objects run together
                    if spec.before_item is not None:
                        keys = [item.key for item, _ in batch]
                        await asyncio.to_thread(spec.before_item, ctx, ws, keys)
                    queued_by = await _by_code_together(
                        ctx, spec, batch, status, ws, wrapped, pipeline, coded, concurrency
                    )
                    status = await settled_refresh(ctx, spec, ws, status, state.limited)
                    with journal.changing():
                        for done_key, queued_actions in queued_by.items():
                            if queued_actions and status[done_key].state is ItemState.red:
                                state.waiting[done_key] = queued_actions
                        state.status = status
                        state.active_s = clock.active_s()
                    continue
                # an item whose call code can make now goes first: it costs no agent turn, and a
                # question that call puts to the researcher comes before the agent's long work
                red = ready[0]
                if len(ready) > 1:
                    red = next(
                        (s for s in ready if _code_ready(items[s.key], ws, s.reason, coded)), red
                    )
                key = items[red.key].outcome or red.key
            outcome = outcomes.get(key)
            # a task that states no text for this run (its setting is off) is no goal task
            goal = (
                outcome is not None and outcome.task is not None and bool(outcome.task(ws).strip())
            )
            members = _members(spec, key)
            held = (
                state.waiting.keys()
                | state.limited.keys()
                | {m.key for m in members if set(m.needs) & computing}
                | {m.key for m in members if _waits_for_answer(m, held_by)}
            )
            scope = _scope(members, status, held, items, state.limited) if outcome else members
            if pending is None:
                if spec.before_item is not None:
                    # off the event loop, as a tool runs: it may call a model
                    await asyncio.to_thread(
                        spec.before_item, ctx, ws, [m.key for m in scope if m.key in status]
                    )
                queued_by_code = await _by_code_first(
                    ctx, scope, status, ws, wrapped, pipeline, coded, items, state.limited
                )
                if queued_by_code is not None:
                    done_key, queued_actions = queued_by_code
                    status = await settled_refresh(ctx, spec, ws, status, state.limited)
                    with journal.changing():
                        if queued_actions and status[done_key].state is ItemState.red:
                            state.waiting[done_key] = queued_actions
                        state.status = status
                    continue
                pending = _start(ctx, spec, state, key, outcome, scope, status, ws, allowance)
                pending["entries_before"] = len(pipeline.entries())
                state.pending = pending
                journal.save()
            gave_up: list[tuple[str, str]] = []
            entries_before = pending.get("entries_before", len(pipeline.entries()))
            builtins = (
                _builtins(spec, ws, gave_up, group=members)
                if outcome
                else _builtins(spec, ws, gave_up, members[0])
            )
            # the task's puts, and those of the work its tools deferred, carry its own unit: its
            # continuation names only what it wrote, not an object derived or an answer beside it
            unit = f"repair-{key}-{pending['attempt']}"
            unit_token = current_unit.set(unit)
            keeps = _reserve_of(outcome, members[0])
            reserve = keeps(ctx) if keeps is not None else None
            deadline = _task_deadline(budgets, outcome, reserve)
            time_limit = _task_time(budgets, clock, deadline)
            token_end = pending["used_before"] + pending["max_tokens"]
            reserve_end = ctx.budget.limit - reserve[1] if outcome and reserve else None
            if reserve_end is not None:
                token_end = min(token_end, reserve_end)
            limit_token = repair_limit.set(
                _batch_limit(ctx, clock, time_limit, token_end, reserve_end)
            )
            try:
                result = await run_agent(
                    ctx,
                    f"repair-{key}",
                    key=unit,
                    role="stage",
                    system=(
                        spec.system_prompt_for(ws)
                        if spec.system_prompt_for is not None
                        else spec.system_prompt
                    ),
                    task=pending["task"],
                    frame_results=True,
                    tools=[
                        *(
                            t
                            for t in wrapped_now()
                            if outcome is None or t.name not in outcome.withheld
                        ),
                        *builtins,
                        request_tool(pipeline.entries),
                    ],
                    finish=Finish(
                        Repaired,
                        _accepted(
                            spec,
                            scope,
                            ws,
                            gave_up,
                            pipeline,
                            entries_before,
                            coded,
                            items,
                            state.limited,
                            goal=goal,
                        ),
                    ),
                    limits=AgentLimits(
                        max_turns=pending.get("max_turns", spec.repair_turns),
                        max_tokens=pending["max_tokens"],
                    ),
                    time_limit_s=time_limit,
                    stage_token_end=token_end if reserve is not None else None,
                    clock=clock.active_s,
                    parallel_reads=concurrency > 1,
                    compaction=(
                        Compaction(
                            ctx.settings.context_window_tokens,
                            ctx.settings.compact_at,
                            ctx.settings.compact_keep_turns,
                        )
                        if ctx.settings.context_window_tokens is not None
                        else None
                    ),
                )
                if spec.background is not None:
                    # work left running beside the agent ends before the contract is checked
                    await spec.background(ctx, ws, False)
                spent = max(0, ctx.budget.used - pending["used_before"])
                called = {c.tool for c in result.trace.calls} - {*BUILTIN_TOOLS, "finish"}
                # the state takes the end of the task as one change, after the contract is checked
                status = dict(status)
                if outcome is None:
                    before = status[key]
                    status[key] = before.model_copy(
                        update={"spent_tokens": before.spent_tokens + spent}
                    )
                    spent_so_far = status[key].spent_tokens
                    limit = _item_allowance(ctx, allowance, items[key])
                else:
                    spent_so_far = state.spent.get(key, 0) + spent
                    limit = _outcome_allowance(ctx, allowance, len(members), outcome)
                status = await settled_refresh(ctx, spec, ws, status, state.limited)
            except BaseException:
                if spec.background is not None:
                    await spec.background(ctx, ws, True)
                raise
            finally:
                repair_limit.reset(limit_token)
                current_unit.reset(unit_token)
            red_after = [m for m in scope if status[m.key].state is ItemState.red]
            note = _note(
                pending["attempt"],
                called,
                outcome,
                key,
                red_after,
                status,
                gave_up,
                result,
                ws,
                pending.get("versions"),
                unit,
            )
            queued = sorted(
                {
                    e.action
                    for e in pipeline.entries()[entries_before:]
                    if e.outcome is Outcome.queued
                }
            )
            with journal.changing():
                state.tried[key] = sorted(set(state.tried.get(key, [])) | called)
                state.attempts[key] = pending["attempt"]
                state.pending = None
                if outcome is not None:
                    state.spent[key] = spent_so_far
                state.cannot_repair = gave_up[-1][1] if gave_up else ""
                state.notes.setdefault(key, []).append(note)
                if queued and red_after:
                    for m in red_after:
                        state.waiting[m.key] = queued
                state.status = status
            if queued and red_after:
                red_after = []
            # a red item that code repairs next keeps its outcome from the researcher
            handover = outcome is not None and any(
                _ready(m, status, items, state.limited)
                and _code_ready(m, ws, status[m.key].reason, coded)
                for m in red_after
            )
            for m in red_after:
                now = status[m.key]
                reasons = [why for k, why in gave_up if k == m.key]
                cause = _stuck_cause(
                    bool(reasons), now, spent_so_far, limit, pending["attempt"], max_attempts
                )
                if not cause and reserve is not None and ctx.budget.used >= token_end:
                    cause = "It spent its share of the run budget."
                if not cause and clock.over(deadline):
                    cause = "The time this task may use is over."
                if (
                    not cause
                    and m.boundary
                    and result.output is not None
                    and m.at_task_end is not None
                    and m.at_task_end(ws) is not None
                ):
                    # the agent finished and what is left is the researcher's: code puts the
                    # question below, the task does not start again to be refused
                    cause = "The agent ended its task; what is left is the researcher's decision."
                if not cause and goal and not m.boundary and result.output is not None:
                    # the agent finished the goal task with this row open: its stated limit
                    cause = "The agent finished its task with it still open."
                if not cause or (handover and not reasons):
                    continue
                if m.last_resort is not None and m.last_resort(ws):
                    status = await settled_refresh(ctx, spec, ws, status, state.limited)
                    continue
                if ended := _limit(m, ws):
                    # no answer of the researcher lifts a limit: code leaves the gap, unasked
                    state.limited[m.key] = ended
                    left = now.model_copy(update={"reason": _at_limit(now.reason, ended)})
                    _emit_change(ctx, now, left)
                    status[m.key] = left
                    pipeline.leave_gap(m.key, ended)
                    _record_limit(ws, m, ended)
                    continue
                if m.at_task_end is not None and m.at_task_end(ws) is not None:
                    # the question only the researcher can answer is put by code, again until it
                    # is met, once the repair has ended (``_ask_until_met``): no agent task
                    # starts for this item meanwhile, and the stage is not left as stuck
                    state.limited[m.key] = reasons[-1] if reasons else now.reason
                    continue
                why = reasons[-1] if reasons else ""
                if not m.boundary:
                    # evidence only: no boundary rests on it, so it is a stated limit and the
                    # research goes on; the researcher is not asked
                    ended = (
                        (m.plain_gap(ws) if m.plain_gap is not None else "")
                        or why
                        or now.reason
                        or cause
                    )
                    state.limited[m.key] = ended
                    pipeline.leave_gap(m.key, ended)
                    _record_limit(ws, m, ended)
                    continue
                stuck = now.model_copy(
                    update={"state": ItemState.needs_you, "reason": why or now.reason}
                )
                _emit_change(ctx, now, stuck)
                status[m.key] = stuck
                gap = m.plain_gap(ws) if m.plain_gap is not None else ""
                pipeline.add_needs_you(
                    m.key, m.plain_label, why, now.reason, cause, m.if_stuck, gap
                )
            state.status = status
            state.active_s = clock.active_s()
            journal.save()
        if await questions.settle():
            # a question ready when the repairs end is asked before the hand-off reads its answer
            status = await settled_refresh(ctx, spec, ws, status, state.limited)
            state.status = status
        await stable.wait()
        if derivations.names:
            # the hand-off reads every derived object: none stays due
            await derivations.settle_all()
            status = await settled_refresh(ctx, spec, ws, status, state.limited)
            state.status = status
        _sync_empty(ws, items, status)
        state.active_s = clock.active_s()
        journal.save()
    return status


def _code_batch(
    spec: "HarnessSpec",
    ready: Sequence[ItemStatus],
    items: Mapping[str, ContractItem],
    ws: Workspace,
    coded: dict[str, list[str]],
) -> list[tuple[ContractItem, frozenset[str]]]:
    """The ready red items whose call by code can be made now, with the objects the tool of
    each call writes (``HarnessTool.writes``), in the order of ``ready``; no two calls of the
    batch write one object. The call of a tool that declares no writes runs alone, later."""
    writes_of = {ht.tool.name: frozenset(ht.writes) for ht in spec.tools}
    batch: list[tuple[ContractItem, frozenset[str]]] = []
    objects: set[str] = set()
    for row in ready:
        item = items[row.key]
        if not _code_ready(item, ws, row.reason, coded):
            continue
        made = item.by_code(ws) if item.by_code is not None else None
        writes = writes_of.get(made[0], frozenset()) if made is not None else frozenset()
        if not writes or writes & objects:
            continue
        objects |= writes
        batch.append((item, writes))
    return batch


async def _by_code_together(
    ctx: RunContext,
    spec: "HarnessSpec",
    batch: Sequence[tuple[ContractItem, frozenset[str]]],
    status: dict[str, ItemStatus],
    ws: Workspace,
    tools: Sequence[Tool[Any]],
    pipeline: ActionPipeline,
    coded: dict[str, list[str]],
    concurrency: int,
) -> dict[str, list[str]]:
    """Make the calls by code of ``batch`` as units that run at once (each writes the objects its
    tool declares, so no two write one object); return the actions each queued, by item key."""
    queued: dict[str, list[str]] = {}

    async def make(item: ContractItem, _ctx: Any, _ws: Any) -> None:
        found = await _call_by_code(ctx, item, status[item.key], ws, tools, pipeline, coded)
        queued[item.key] = found or []

    units = [
        Unit(
            "by_code",
            f"by_code:{item.key}",
            partial(make, item),
            writes=writes,
            item=item.key,
        )
        for item, writes in batch
    ]
    # each call emits its own span (``_call_by_code``)
    await Scheduler(ctx, ws, concurrency, spans=False).run(units)
    return queued


async def _by_code_first(
    ctx: RunContext,
    scope: Sequence[ContractItem],
    status: dict[str, ItemStatus],
    ws: Workspace,
    tools: Sequence[Tool[Any]],
    pipeline: ActionPipeline,
    coded: dict[str, list[str]],
    items: Mapping[str, ContractItem],
    limited: Collection[str],
) -> tuple[str, list[str]] | None:
    """The call by code of the first red ready item of the task that makes one, before the agent
    task starts: that item's key and the actions the call queued. ``None`` when no item made one."""
    for item in scope:
        red = status[item.key]
        if red.state is not ItemState.red or not _ready(item, status, items, limited):
            continue
        queued = await _call_by_code(ctx, item, red, ws, tools, pipeline, coded)
        if queued is not None:
            return item.key, queued
    return None


def _start(
    ctx: RunContext,
    spec: "HarnessSpec",
    state: HarnessState,
    key: str,
    outcome: ContractOutcome | None,
    scope: Sequence[ContractItem],
    status: dict[str, ItemStatus],
    ws: Workspace,
    allowance: int,
) -> dict[str, Any]:
    """The saved start of a repair task: its text, its limits and where the run stood."""
    notes = state.notes.get(key, [])
    nonce = nonce_for(ctx, f"repair-{key}.value")
    words = ws.researcher_words()
    if outcome is None:
        task = _task(spec, scope[0], status[key], ws, notes, _guidance(ctx), words, nonce)
        budget = _item_allowance(ctx, allowance, scope[0]) - status[key].spent_tokens
        turns = scope[0].turns or spec.repair_turns
    else:
        task = _outcome_task(
            spec, outcome, scope, status, ws, notes, _guidance(ctx), words, nonce, state.limited
        )
        members = len(_members(spec, key))
        budget = _outcome_allowance(ctx, allowance, members, outcome) - state.spent.get(key, 0)
        red = sum(1 for m in scope if status[m.key].state is ItemState.red)
        turns = outcome.turns or _outcome_turns(spec, ctx, red)
    if (keeps := _reserve_of(outcome, scope[0])) is not None:
        _, reserve = keeps(ctx)
        remaining = ctx.budget.remaining
        left = remaining - reserve
        # an item that finds less than its reserve left still works, with the half of it
        if outcome is None and left <= 0:
            left = remaining // 2
        budget = min(budget, left)
    if _setting(ctx, "continue_tasks", False):
        task += _continuation(
            spec,
            ws,
            notes,
            nonce,
            "item" if outcome is None else "outcome",
            _setting(ctx, "continue_on_no_progress", True),
        )
    task += _sent_back(ctx)
    task += _handover(spec, ws, state.notes, key)
    task += _budget_note(ctx, spec, scope, status)
    return {
        ("outcome" if outcome else "item"): key,
        "attempt": state.attempts.get(key, 0) + 1,
        "task": task,
        # the version of each object when the task starts, so its end knows what it wrote
        "versions": {name: len(ws.history(name)) for name in ws.names()},
        "max_tokens": max(1, budget),
        "max_turns": turns,
        "used_before": ctx.budget.used,
    }


def _budget_note(
    ctx: RunContext,
    spec: "HarnessSpec",
    scope: Sequence[ContractItem],
    status: Mapping[str, ItemStatus],
) -> str:
    """What the agent sees of the shared budget when a task starts: the room the run has left
    and the work of the stage that is still open beyond this task. No share is set for the task:
    the agent decides how much work it needs, and what is still owed is its to protect."""
    here = {m.key for m in scope}
    owed = [
        m.plain_label
        for m in spec.contract
        if m.key not in here and (st := status.get(m.key)) is not None and st.state is ItemState.red
    ]
    note = (
        f"\n\nThe run's token budget has {ctx.budget.remaining} of {ctx.budget.limit} tokens "
        "left. No share of it is set aside for this task: you decide how much work it needs and "
        "when it is enough."
    )
    if owed:
        note += " The stage still owes, after this task: " + "; ".join(owed) + "."
    return note


def _handover(
    spec: "HarnessSpec", ws: Workspace, notes: Mapping[str, Sequence[AttemptNote]], key: str
) -> str:
    """What a task of ``key`` is told of the work before it: the count of the stage by code and
    the last note of each earlier task of another item or outcome (the tools it called, and the
    words it finished with). Only a stage that counts itself (``stage_digest``) hands over; nothing
    while no other task has ended and the count is empty."""
    if spec.stage_digest is None:
        return ""
    try:
        digest = spec.stage_digest(ws).strip()
    except Exception:  # noqa: BLE001 - a count that cannot be built leaves the notes alone
        digest = ""
    earlier = [
        f"- task {name} (attempt {last.attempt}): called {', '.join(last.tools) or 'no tool'}; "
        f"it ended with {last.state_after}"
        + (f"; its note: {last.note[:_HANDED]}" if last.note else "")
        for name, listed in notes.items()
        if name != key and listed and (last := listed[-1])
    ]
    if not earlier and not digest:
        return ""
    return (
        "\n\n"
        + _HANDOVER
        + ("\n".join(earlier) + "\n" if earlier else "")
        + (f"Where the stage stands (counted by code now):\n{digest}\n" if digest else "")
    )


def _outcome_turns(spec: "HarnessSpec", ctx: RunContext, red: int) -> int | None:
    """The turn cap of an outcome's task: the spec's turns for each red item, at most
    ``outcome_max_turns``; ``None`` when the stage sets no turn cap."""
    if spec.repair_turns is None:
        return ctx.settings.outcome_max_turns
    each = spec.repair_turns * max(1, red)
    cap = ctx.settings.outcome_max_turns
    return each if cap is None else min(each, cap)


def _reserve_of(
    outcome: ContractOutcome | None, item: ContractItem
) -> Callable[[Any], tuple[float, int]] | None:
    """What a task leaves for the work that follows: its outcome's reserve, or the item's own."""
    return outcome.reserve if outcome is not None else item.reserve


def _task_time(
    budgets: Any,
    clock: StageClock,
    deadline: float | None,
) -> float | None:
    """The task time, cut at its deadline when one is configured."""
    if budgets is None:
        return None
    limit = budgets.task_s
    if deadline is not None:
        left = max(0.0, deadline - clock.active_s())
        limit = left if limit is None else min(limit, left)
    return limit


def _task_deadline(
    budgets: Any, outcome: ContractOutcome | None, reserve: tuple[float, int] | None
) -> float | None:
    if budgets is None or budgets.stage_s is None:
        return None
    if reserve is not None:
        return max(0.0, budgets.stage_s - reserve[0])
    return None if outcome is None or outcome.ends_at is None else outcome.ends_at * budgets.stage_s


def _batch_limit(
    ctx: RunContext,
    clock: StageClock,
    time_limit: float | None,
    token_end: int,
    reserve_end: int | None,
) -> Callable[[bool], str]:
    started = clock.active_s()

    def reason(within_share: bool) -> str:
        if time_limit is not None and clock.active_s() - started >= time_limit:
            return "this task has used its active time"
        if reserve_end is not None and ctx.budget.used >= reserve_end:
            return "the stage keeps its remaining tokens for the next outcome"
        if (within_share or reserve_end is None) and ctx.budget.used >= token_end:
            return "this task has used its token allowance"
        return ""

    return reason


def _item_allowance(ctx: RunContext, allowance: int, item: ContractItem) -> int:
    """The tokens one item may spend: ``allowance``, or the item's own share of the same stage
    budget."""
    if item.budget_share is None:
        return allowance
    return max(1, int(allowance * item.budget_share / ctx.settings.item_budget_share))


def _outcome_allowance(
    ctx: RunContext, allowance: int, items: int, outcome: ContractOutcome | None = None
) -> int:
    """The tokens one outcome may spend: an item's allowance for each of its items, at most
    ``outcome_budget_share`` (or the outcome's own ``budget_share``) of the stage budget the step
    started with."""
    share = ctx.settings.item_budget_share
    cap = ctx.settings.outcome_budget_share
    if outcome is not None and outcome.budget_share is not None:
        cap = outcome.budget_share
    return max(1, int(allowance * min(items, cap / share)))


def _note(
    attempt: int,
    called: set[str],
    outcome: ContractOutcome | None,
    key: str,
    red_after: Sequence[ContractItem],
    status: dict[str, ItemStatus],
    gave_up: Sequence[tuple[str, str]],
    result: Any,
    ws: Workspace | None = None,
    versions: Mapping[str, int] | None = None,
    unit: str | None = None,
) -> AttemptNote:
    """What one finished repair task did, for the next task of its item or outcome. A task that
    ended on its turns, its time or for want of progress also leaves its continuation: what it
    wrote (``versions`` holds the version of each object when it started; only the versions put
    under ``unit``, its own, count), the calls refused, its last words and the items still red."""
    finish = result.output.note if result.output is not None else ""
    if outcome is None:
        state_after, reason_after = status[key].state.value, status[key].reason
        given = [f"cannot repair: {gave_up[-1][1]}"] if gave_up else []
    else:
        state_after = "red" if red_after else "met"
        reason_after = "; ".join(f"{m.key}: {status[m.key].reason}" for m in red_after)
        given = [f"cannot repair {k}: {why}" for k, why in dict(gave_up).items()]
    note = AttemptNote(
        attempt=attempt,
        tools=sorted(called),
        state_after=state_after,
        reason_after=reason_after,
        note="; ".join(n for n in (*given, finish) if n),
    )
    if result.stopped not in CONTINUE_ON or ws is None:
        return note
    written: dict[str, int] = {}
    for name in ws.names():
        start = versions.get(name, 0) if versions is not None else len(ws.history(name))
        mine = [v for v in ws.history(name)[start:] if ws.unit_of(name, v) == unit]
        if mine:
            written[name] = mine[-1]
    refused = [c for c in result.trace.calls if not c.ok and c.tool != "finish"]
    return note.model_copy(
        update={
            "stopped": result.stopped,
            "written": written,
            "refusals": [f"{c.tool}: {c.result_summary}"[:_REFUSAL] for c in refused][-_REFUSALS:],
            "last_words": result.trace.last_words[:CONTINUATION_WORDS],
            "red": [f"{m.key}: {status[m.key].reason or 'red'}" for m in red_after],
        }
    )


#: How a task ended that leaves a continuation to the next task of its item or outcome, in words.
CONTINUE_ON = {
    "turns": "it used its turns",
    "time": "it ran out of time",
    "no_progress": "it made no progress",
}
_REFUSAL = 300  # characters of one refused call in a continuation
_REFUSALS = 5  # the latest refused calls a continuation keeps
_CONTINUE = (
    "The last task of this {noun} ended before it finished ({why}): go on from where it "
    "stopped. What it left is below and current, so start with a change, not with a read.\n"
)


def _continuation(
    spec: "HarnessSpec",
    ws: Workspace,
    notes: Sequence[AttemptNote],
    nonce: str,
    noun: str,
    after_no_progress: bool = True,
) -> str:
    """The section of a task that goes on from the last task of its item or outcome, when that
    task ended before it finished (a task that made no progress only when ``after_no_progress``);
    nothing otherwise."""
    if not notes or not notes[-1].stopped:
        return ""
    last = notes[-1]
    if last.stopped == "no_progress" and not after_no_progress:
        return ""
    lines = [
        f"- it wrote {name} (version {version}); its value now: {_shown(spec, ws, name, nonce)}"
        for name, version in last.written.items()
        if _may_read(spec, name)
    ]
    lines += [f"- refused: {refusal}" for refusal in last.refusals]
    if last.last_words:
        lines.append(f'- its last words: "{last.last_words}"')
    lines += [f"- still red: {red}" for red in last.red]
    why = CONTINUE_ON.get(last.stopped, last.stopped)
    return _CONTINUE.format(noun=noun, why=why) + "".join(f"{line}\n" for line in lines)


async def _call_by_code(
    ctx: RunContext,
    item: ContractItem,
    red: ItemStatus,
    ws: Workspace,
    tools: Sequence[Tool[Any]],
    pipeline: ActionPipeline,
    coded: dict[str, list[str]],
    at_limit: bool = False,
    at_end: bool = False,
) -> list[str] | None:
    """Make the call the item names for itself (``ContractItem.by_code``, or with ``at_limit`` its
    ``at_time_limit``) instead of starting an agent task. ``None`` when no call was made; else the
    actions this call queued for the away researcher: only those of entries this call made, so a
    call that runs beside another of the same action never takes that one's question for its own.
    A call that fails leaves the item red, and the item gets its agent task."""
    build = item.at_task_end if at_end else item.at_time_limit if at_limit else item.by_code
    if build is None:
        return None
    # the call at the limit keeps its own count: a refused call by code earlier never stops it
    tag = "@end" if at_end else "@limit" if at_limit else ""
    earlier = coded.setdefault(f"{item.key}{tag}", [])
    # a call at the end of a task is made for each ending, so the reason does not stop it
    if len(earlier) >= _CODE_CALLS or (red.reason in earlier and not at_end):
        return None
    call = build(ws)
    if call is None:
        return None
    name, args = call
    tool = next((t for t in tools if t.name == name), None)
    if tool is None:
        raise SpecError(f"item {item.key!r} makes its call with {name!r}, which is not a tool")
    earlier.append(red.reason)
    before = len(pipeline.entries())
    owner = object()
    owning = entry_owner.set(owner)
    caller = _caller.set(Actor.code)  # the entry names code as the one who made the call
    try:
        with span(ctx, "by_code", name, item=item.key) as timer:
            try:
                await tool.run(ctx, args)
            except RunInterrupted:
                raise
            except Exception as exc:  # noqa: BLE001 - the item stays red; its agent task reads why
                logger.warning("%s: the call %s failed: %s", item.key, name, scrub(f"{exc!r}"))
                timer.result = "rejected"
                return []
    finally:
        entry_owner.reset(owning)
        _caller.reset(caller)
    return sorted(
        {e.action for e in pipeline.entries_of(owner, before) if e.outcome is Outcome.queued}
    )


def _release_answered(
    state: HarnessState, pipeline: ActionPipeline, status: dict[str, ItemStatus]
) -> None:
    """Drop the wait of an item that is no longer red, or whose queued actions have no open
    question left in the inbox (the researcher answered them): it gets a task again."""
    asked = {i.action for i in pipeline.inbox() if i.kind is InboxKind.question}
    for key in list(state.waiting):
        if status[key].state is not ItemState.red or not asked.intersection(state.waiting[key]):
            del state.waiting[key]


def _release_limited(
    state: HarnessState, status: dict[str, ItemStatus], ws: Workspace | None = None
) -> None:
    """Forget the limit of an item that is no longer red: should it turn red again, it gets a
    task again. An item that is met again leaves the ledger of limits too."""
    for key in list(state.limited):
        if key not in status or status[key].state is not ItemState.red:
            del state.limited[key]
    if ws is not None and ws.get(LIMITS) is not None:
        met = (ItemState.green, ItemState.not_applicable)
        empty = {k for k, s in status.items() if s.state in met and s.empty}
        back = {k for k, s in status.items() if s.state in met} - empty

        def gone(row: Mapping[str, Any]) -> bool:
            # a row of an empty item stays while the item is empty; a row marked empty goes
            # as soon as the item holds something
            item = row.get("item")
            return item in back or (bool(row.get("empty")) and item not in empty)

        if any(gone(row) for row in ws.get(LIMITS)):
            ws.update(
                LIMITS,
                lambda rows: [r for r in rows or [] if not gone(r)],
                Actor.code,
            )


#: The workspace object that lists the items left as stated limits, one row per item.
LIMITS = "stated_limits"


def _record_limit(ws: Workspace, item: ContractItem, reason: str) -> None:
    """Write the one row of ``item`` in the ledger of limits, in place of an older row."""
    row = {"item": item.key, "label": item.plain_label, "reason": reason, "boundary": ""}
    ws.update(
        LIMITS,
        lambda rows: [*(r for r in rows or [] if r.get("item") != item.key), row],
        Actor.code,
    )


def _sync_empty(
    ws: Workspace, items: Mapping[str, ContractItem], status: Mapping[str, ItemStatus]
) -> None:
    """Give each met item that holds nothing its row in the ledger of limits, written by code with
    the count first. The row is the stage's honest state: the item stays met. A reason the agent
    gave earlier for the same fact stays on the row, as the agent's."""
    met = (ItemState.green, ItemState.not_applicable)
    empty = {k: s.empty for k, s in status.items() if s.state in met and s.empty and k in items}
    held = {r.get("item"): r for r in ws.get(LIMITS) or [] if r.get("empty")}
    if not empty or all(held.get(k, {}).get("empty") == fact for k, fact in empty.items()):
        return

    def rows(current: Any) -> list[dict[str, Any]]:
        kept = [r for r in current or [] if r.get("item") not in empty]
        for key, fact in empty.items():
            earlier = held.get(key, {})
            agent = earlier.get("agent_reason", "") if earlier.get("empty") == fact else ""
            row: dict[str, Any] = {
                "item": key,
                "label": items[key].plain_label,
                "reason": _empty_reason(fact, agent),
                "boundary": "",
                "empty": fact,
            }
            if agent:
                row["agent_reason"] = agent
            kept.append(row)
        return kept

    ws.update(LIMITS, rows, Actor.code)


def _empty_reason(fact: str, agent: str) -> str:
    return f"{fact}; the agent's reason: {agent}" if agent else fact


def _empty_due(status: Mapping[str, ItemStatus], state: HarnessState) -> list[str]:
    """The met items that hold nothing and have not had their one task yet."""
    met = (ItemState.green, ItemState.not_applicable)
    return [k for k, s in status.items() if s.state in met and s.empty and k not in state.emptied]


def _empty_task(
    spec: "HarnessSpec",
    item: ContractItem,
    status: ItemStatus,
    ws: Workspace,
    guidance: Sequence[str],
    standing: Sequence[str],
    nonce: str,
) -> str:
    obj = item.covers.partition(".")[0]
    return (
        f"Task of contract item {item.key}: the row is {status.state.value} but empty.\n"
        f"Code counted what it holds: {status.empty}\n"
        f"The row stays {status.state.value} whatever you do, and the stage can finish as it "
        f"stands. Fill it with work the data supports, or say in your finish note why it stays "
        f"empty. Either is a good end; one task is all this row gets, and what stays empty is "
        f"stated as a limit of the study.\n"
        f"{_shared(spec, ws, guidance, standing)}"
        f"Field it covers: {item.covers}\n"
        f"Current value of {obj}: {_shown(spec, ws, obj, nonce)}\n"
        f"Contract status:\n{_rows(spec, ws)}\n"
    )


async def _fill_empty(
    ctx: RunContext,
    spec: "HarnessSpec",
    ws: Workspace,
    state: HarnessState,
    journal: Journal,
    status: dict[str, ItemStatus],
    item: ContractItem,
    tools: Sequence[Tool[Any]],
    pipeline: ActionPipeline,
    allowance: int,
    budgets: Any,
    clock: StageClock,
    concurrency: int,
) -> dict[str, ItemStatus]:
    """The one task of a met item that holds nothing. It never turns the item red and never
    refuses ``finish``. What the agent says in its note is kept on the limit row as its own
    reason when the item is still empty; code does not grade it."""
    key = item.key
    with journal.changing():
        state.emptied.append(key)
    unit = f"empty-{key}"
    task = _empty_task(
        spec,
        item,
        status[key],
        ws,
        _guidance(ctx),
        ws.researcher_words(),
        nonce_for(ctx, f"{unit}.value"),
    )
    builtins = [t for t in _builtins(spec, ws, [], item) if t.name != "cannot_repair"]
    unit_token = current_unit.set(unit)
    try:
        result = await run_agent(
            ctx,
            unit,
            key=unit,
            role="stage",
            system=(
                spec.system_prompt_for(ws)
                if spec.system_prompt_for is not None
                else spec.system_prompt
            ),
            task=task,
            frame_results=True,
            tools=[*tools, *builtins, request_tool(pipeline.entries)],
            finish=Finish(Repaired, lambda _, __: []),
            limits=AgentLimits(
                max_turns=item.turns or spec.repair_turns,
                max_tokens=max(1, _item_allowance(ctx, allowance, item)),
            ),
            time_limit_s=budgets.task_s if budgets is not None else None,
            clock=clock.active_s,
            parallel_reads=concurrency > 1,
        )
        status = await settled_refresh(ctx, spec, ws, dict(status), state.limited)
    finally:
        current_unit.reset(unit_token)
    why = result.output.note.strip() if result.output is not None else ""
    if why and status[key].empty:
        fact = status[key].empty

        def keep(rows: Any) -> list[dict[str, Any]]:
            return [
                r | {"agent_reason": why, "reason": _empty_reason(fact, why)}
                if r.get("item") == key and r.get("empty") == fact
                else r
                for r in rows or []
            ]

        _sync_empty(ws, {key: item}, status)
        ws.update(LIMITS, keep, Actor.code)
    with journal.changing():
        state.status = status
    return status


#: The end of the reason of a red item a stage limit ended.
LIMIT_GAP = "a stage limit ended its repair, so it stays a gap"


def _at_limit(reason: str, limit: str) -> str:
    """The reason of a red item a stage limit ended: the check's reason, the limit when that
    reason does not name it, and that the item stays a gap."""
    named = reason if limit in reason else "; ".join(part for part in (reason, limit) if part)
    return f"{named}; {LIMIT_GAP}"


def _limit(item: ContractItem, ws: Workspace) -> str:
    """The stage limit the item names for itself (``ContractItem.limit_reached``); empty when it
    names none or its hook fails, so the item goes to the researcher."""
    if item.limit_reached is None:
        return ""
    try:
        return item.limit_reached(ws)
    except Exception as exc:  # noqa: BLE001 - a failed hook leaves the item to the researcher
        logger.warning("%s: the limit hook failed: %s", item.key, scrub(f"{exc!r}"))
        return ""


def _settled(
    key: str,
    states: Mapping[str, ItemState],
    items: Mapping[str, ContractItem],
    limited: Collection[str],
) -> bool:
    """Whether the item ``key`` is done for the items that need it: met, or left as a stated limit
    (a gap, or with the researcher) when it protects no boundary. An item with a boundary must be
    met."""
    state = states.get(key)
    if state is None or state in (ItemState.green, ItemState.not_applicable):
        return True
    item = items.get(key)
    if item is None or item.boundary:
        return False
    return key in limited or state is ItemState.needs_you


def _ready(
    item: ContractItem,
    status: dict[str, ItemStatus],
    items: Mapping[str, ContractItem],
    limited: Collection[str],
) -> bool:
    """Every item ``item`` requires is done (``_settled``); a red item that waits for another
    gets no task."""
    states = {k: s.state for k, s in status.items()}
    return all(_settled(key, states, items, limited) for key in item.requires)


def _stuck_cause(
    gave_up: bool, now: ItemStatus, spent: int, allowance: int, attempt: int, max_attempts: int
) -> str:
    """Why a red item goes to the researcher now, in plain words; empty while it gets another
    task. ``spent`` and ``allowance`` are those of the item, or of its outcome."""
    if now.state is not ItemState.red:
        return ""
    if gave_up:
        return "The agent said its tools cannot repair it."
    if spent >= allowance:
        return "It spent its share of the run budget."
    if attempt >= max_attempts:
        return f"It stayed unmet after {attempt} repair tasks."
    return ""


def _accepted(
    spec: "HarnessSpec",
    scope: Sequence[ContractItem],
    ws: Workspace,
    gave_up: list[tuple[str, str]],
    pipeline: ActionPipeline,
    entries_before: int,
    coded: dict[str, list[str]],
    items: Mapping[str, ContractItem],
    limited: Collection[str],
    goal: bool = False,
):
    """The finish check: accepted when this task queued an action for the away researcher (its
    items wait for the answer), or when every item of the task is met or given up with
    ``cannot_repair``. An item of an outcome that still waits for an unmet item is not asked.
    A task of an outcome is also accepted when a red item of it has a call by code ready: the
    loop makes that call next, so the agent does not do code's work. In a task with a goal
    (``goal``) an item without a boundary may stay red: it becomes a stated limit."""

    def check(_: Repaired, __: Any) -> list[str]:
        if spec.unfinished is not None and (running := spec.unfinished(ws)):
            return [running]
        if any(e.outcome is Outcome.queued for e in pipeline.entries()[entries_before:]):
            return []
        given = {k for k, _ in gave_up}
        if len(scope) == 1 and not scope[0].outcome:  # an item alone
            (item,) = scope
            if given or _researcher_next(item, ws):
                return []
            (row,) = peek([item], ws)
            return [] if row["state"] != "red" else [row["reason"] or f"{item.key} is red"]
        rows = {row["key"]: row for row in peek(spec.contract, ws)}
        states = {k: ItemState(row["state"]) for k, row in rows.items()}
        left = [
            item
            for item in scope
            if rows[item.key]["state"] == "red"
            and item.key not in given
            and not (goal and not item.boundary)
            and all(_settled(r, states, items, limited) for r in item.requires)
            and not _researcher_next(item, ws)
        ]
        if any(_code_ready(item, ws, rows[item.key]["reason"], coded) for item in left):
            return []
        return [f"{item.key}: {rows[item.key]['reason'] or 'red'}" for item in left]

    return check


def _researcher_next(item: ContractItem, ws: Workspace) -> bool:
    """Whether all that is left of a red item with a boundary is the researcher's decision, which
    code puts to them when the task ends (``at_task_end``). The agent has nothing more to do, so
    its finish is accepted: the stage waits for the researcher, it is not refused to a loop."""
    if not item.boundary or item.at_task_end is None:
        return False
    try:
        return item.at_task_end(ws) is not None
    except Exception:  # noqa: BLE001 - a question that cannot be built is not ready
        return False


def _code_ready(
    item: ContractItem, ws: Workspace, reason: str, coded: dict[str, list[str]]
) -> bool:
    """Whether the loop would make the item's call by code now (``_call_by_code``): the item has
    one, the workspace holds what it needs, and it was not made too often or for this reason."""
    if item.by_code is None:
        return False
    earlier = coded.get(item.key, [])
    if len(earlier) >= _CODE_CALLS or reason in earlier:
        return False
    try:
        return item.by_code(ws) is not None
    except Exception:  # noqa: BLE001 - a call that cannot be built is not ready
        return False
