"""The agent loop over red contract items: code first (the prelude), then one bounded agent task
per red item, every tool call going through the action pipeline."""

import asyncio
import inspect
import json
import logging
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from logos_contract.actions import CATALOGUE, ActionType, Level
from pydantic import BaseModel, Field

from ..agent import AgentLimits, Finish, Tool, run_agent
from ..context import RunContext, RunInterrupted
from ..framing import frame, nonce_for
from ..redact import scrub
from ..spec import SpecError
from .actions import ActionPipeline, InboxKind, Outcome
from .contract import Actor, ContractItem, ItemState, ItemStatus, Workspace, evaluate
from .journal import AttemptNote, HarnessState, Journal
from .project import PROJECT_TOOL_NAMES, project_tools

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


class Repaired(BaseModel):
    note: str


#: Tools every repair task has, besides the engine's own. Engine tools may not use these names.
BUILTIN_TOOLS = ("read_object", "contract_status", "cannot_repair", *PROJECT_TOOL_NAMES)
_SHOWN = 2_000  # characters of an object shown in a repair task
_READ = 8_000  # characters of an object one read returns
_CODE_CALLS = 3  # calls one item makes by code before its agent task
_EARLIER = 1_500  # characters of the earlier-attempts section of a repair task
_RULES = (
    "The reason, the value and the contract status below are current when this task starts: do "
    "not read them again. Read an object only when its value is cut or the repair needs another "
    "one, and call contract_status after a change to see what is still red. The answer is "
    "accepted only when the item's check passes. If your tools cannot repair it, call "
    "cannot_repair with the reason, then finish.\n"
)
_STANDING = (
    "The researcher wrote these words when they refused an action of this stage. They stand "
    "for the whole stage: follow them. When you cannot, say why through cannot_repair.\n"
)
_EARLIER_HEADER = "Earlier attempts at this item:"
_EARLIER_RULE = (
    "Do not repeat an approach that already failed; if no other approach is left, call "
    "cannot_repair."
)

_workspace: ContextVar[Workspace | None] = ContextVar("harness_workspace", default=None)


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


@contextmanager
def bound_tools(spec: "HarnessSpec", pipeline: ActionPipeline) -> Iterator[None]:
    """Make the engine's tools, wrapped through ``pipeline``, what ``current_tools`` returns."""
    token = _tools.set(
        [
            *(_wrapped(ht, action_of(spec, ht.action), pipeline) for ht in spec.tools),
            *project_tools(),
        ]
    )
    try:
        yield
    finally:
        _tools.reset(token)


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


def _wrapped(ht: HarnessTool, action: ActionType, pipeline: ActionPipeline) -> Tool[Any]:
    """The tool with its call routed through ``pipeline.submit``: a queued or refused call
    returns the outcome to the agent instead of the tool's result."""

    async def run(ctx: Any, args: Any) -> Any:
        box: list[Any] = []

        async def do() -> None:
            box.append(await _call(ht.tool, ctx, args))

        plain = args.model_dump(mode="json") if isinstance(args, BaseModel) else dict(args)
        hint = ht.hint(args) if ht.hint is not None else None
        text = ht.describe(args) if ht.describe is not None else None
        outcome = await pipeline.submit(action, plain, Actor.agent, do, hint, text=text)
        if outcome is Outcome.done:
            return box[0]
        reason = pipeline.entries()[-1].reason
        if outcome is Outcome.queued:
            # a second call would put a second question to the researcher for the same action
            return {
                "outcome": outcome.value,
                "reason": reason or "waiting for the researcher",
                "next": "the researcher answers this question later; do not call it again; "
                "call finish",
            }
        return {"outcome": outcome.value, "reason": reason or "waiting for the researcher"}

    return replace(ht.tool, run=run)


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
        rows.append({"key": item.key, "state": state, "reason": checked.reason})
    return rows


class _ReadArgs(BaseModel):
    name: str
    offset: int = Field(
        default=0, ge=0, description="Where to start, for the next part of a long object."
    )


class _NoArgs(BaseModel):
    pass


class _GiveUpArgs(BaseModel):
    reason: str


def _readable(spec: "HarnessSpec", ws: Workspace) -> list[str]:
    """The names of the workspace objects an agent may read: all but the spec's hidden ones."""
    return [name for name in ws.names() if name not in spec.hidden]


def _builtins(
    spec: "HarnessSpec",
    ws: Workspace,
    gave_up: list[str],
    item: ContractItem | None = None,
) -> list[Tool[Any]]:
    """Read-only looks at the run, and the way to hand an item to the researcher. They change no
    research object, so they do not pass the action pipeline. ``item`` is the item of the task;
    its ``give_up_refusal`` can refuse ``cannot_repair``."""

    contract_objects = {item.covers.partition(".")[0] for item in spec.contract}

    def read_object(ctx: Any, args: _ReadArgs) -> dict[str, Any]:
        value = None if args.name in spec.hidden else ws.get(args.name)
        if value is None and args.name in contract_objects:
            return {"name": args.name, "version": 0, "value": None, "note": "not written yet"}
        if value is None:
            return {"error": f"no object named {args.name!r}", "objects": _readable(spec, ws)}
        text = json.dumps(value, ensure_ascii=False, default=str)
        end = args.offset + _READ
        return {
            "name": args.name,
            "version": ws.history(args.name)[-1],
            "value": text[args.offset : end],
            **(
                {"truncated": True, "next_offset": end, "total": len(text)}
                if end < len(text)
                else {}
            ),
        }

    def contract_status(ctx: Any, args: _NoArgs) -> list[dict[str, str]]:
        return peek(spec.contract, ws)

    def cannot_repair(ctx: Any, args: _GiveUpArgs) -> dict[str, str]:
        refusal = item.give_up_refusal(ws) if item and item.give_up_refusal else ""
        if refusal:
            return {"error": refusal}
        gave_up.append(args.reason)
        return {"recorded": "the researcher will be asked", "next": "call finish"}

    return [
        Tool(
            "read_object",
            "Read the latest version of a workspace object by name. A long object comes in parts: "
            "when the answer says truncated, read again with next_offset as the offset.",
            _ReadArgs,
            read_object,
            memo=False,
        ),
        Tool(
            "contract_status",
            "Every contract item with its state (green, red, not_applicable) and reason.",
            _NoArgs,
            contract_status,
            memo=False,
        ),
        Tool(
            "cannot_repair",
            "Say that your tools cannot repair this item, and why. The researcher is asked "
            "instead; call finish after it.",
            _GiveUpArgs,
            cannot_repair,
            mutates=True,
        ),
        *project_tools(),
    ]


def _earlier_attempts(notes: Sequence[AttemptNote]) -> str:
    """The section that tells a repair task what the item's earlier tasks tried, at most
    ``_EARLIER`` characters: the most recent attempts stay when it must cut."""
    if not notes:
        return ""
    fixed = f"{_EARLIER_HEADER}\n\n{_EARLIER_RULE}\n"
    room = _EARLIER - len(fixed)
    lines: list[str] = []
    for n in reversed(notes):
        reason = f" ({n.reason_after})" if n.reason_after else ""
        line = (
            f"- attempt {n.attempt}: tools {', '.join(n.tools) or 'none'}; "
            f"after it the item was {n.state_after}{reason}; note: {n.note}"
        )
        if len(line) + 1 > room:
            if not lines:  # even the latest attempt does not fit: keep its start
                lines.append(line[: max(0, room - 4)] + "...")
            break
        lines.append(line)
        room -= len(line) + 1
    body = "\n".join(reversed(lines))
    return f"{_EARLIER_HEADER}\n{body}\n{_EARLIER_RULE}\n"


def _guidance(ctx: RunContext) -> list[str]:
    """The research lead's lines of this run (hand-off, directives, known risks to control)."""
    lines = ctx.params.get("guidance")
    if not isinstance(lines, list):
        return []
    return [line.strip() for line in lines if isinstance(line, str) and line.strip()]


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
    value = ws.get(obj)
    if value is None:
        shown = "(not written yet)"
    else:
        shown = _json(value, _SHOWN)
        total = len(json.dumps(value, ensure_ascii=False, default=str))
        if total > _SHOWN:
            shown += f" [cut: {total} characters in all; read_object gives the rest]"
        if nonce:  # an object holds text from the data: it reads as data, not as an instruction
            shown = frame(shown, nonce)
    rows = "\n".join(
        f"- {row['key']}: {row['state']}" + (f" ({row['reason']})" if row["reason"] else "")
        for row in peek(spec.contract, ws)
    )
    brief = "".join(f"- {line}\n" for line in guidance)
    words = "".join(f'- "{line}"\n' for line in standing)
    # The text that is the same in every task comes first, so a provider that caches the start of
    # a prompt serves it from the cache; what differs per item follows.
    return (
        f"Repair contract item {item.key}.\n"
        f"{_RULES}"
        f"Objects in the workspace: {', '.join(_readable(spec, ws)) or 'none yet'}\n"
        + (f"Guidance from the research lead:\n{brief}" if brief else "")
        + (f"{_STANDING}{words}" if words else "")
        + f"Reason it is not met: {status.reason or 'no reason given'}\n"
        f"Field it covers: {item.covers}\n"
        f"Current value of {obj}: {shown}\n"
        f"Contract status:\n{rows}\n"
        f"{_earlier_attempts(notes)}"
    )


def _emit_change(ctx: RunContext, before: ItemStatus | None, after: ItemStatus) -> None:
    if before is not None and (before.state, before.reason) == (after.state, after.reason):
        return
    ctx.emit(
        f"{ctx.engine_key}.item",
        {
            "key": after.key,
            "state": after.state.value,
            "reason": after.reason,
            "spent_tokens": after.spent_tokens,
        },
        summary=f"{after.key}: {after.state.value}",
    )


def refresh(
    ctx: RunContext,
    spec: "HarnessSpec",
    ws: Workspace,
    status: dict[str, ItemStatus],
) -> dict[str, ItemStatus]:
    """Run every check; emit ``<engine_key>.item`` for each item whose state or reason changed."""
    fresh = evaluate(spec.contract, ws, status)
    for key, after in fresh.items():
        _emit_change(ctx, status.get(key), after)
    return fresh


async def work(
    ctx: RunContext,
    spec: "HarnessSpec",
    ws: Workspace,
    pipeline: ActionPipeline,
    journal: Journal | None = None,
) -> dict[str, ItemStatus]:
    """Run the prelude once, then repair red items one at a time until none is red or the run
    budget is spent. An item goes to the researcher when the agent says its tools cannot repair
    it, when it has spent its share of the budget, or after ``item_max_attempts`` tasks. An item
    whose task queued an action for the away researcher waits: it gets no further task.

    With a journal every step is saved, so a rerun after a pause or a restart continues: the
    prelude does not run again, and an interrupted repair task resumes from its log."""
    journal = journal or Journal(ctx, HarnessState(), persist=False)
    state = journal.state
    with bound_workspace(ws):
        if not state.prelude_done:
            for prelude in spec.prelude:
                # off the event loop, as a tool runs: a step may wait on a Platform call
                await asyncio.to_thread(prelude, ctx, ws)
            state.prelude_done = True
            journal.save()
        if spec.recover is not None:
            await asyncio.to_thread(spec.recover, ctx, ws)
        status = refresh(ctx, spec, ws, dict(state.status))
        if state.allowance is None:
            state.allowance = max(1, int(ctx.settings.item_budget_share * ctx.budget.remaining))
        allowance = state.allowance
        max_attempts = ctx.settings.item_max_attempts
        wrapped = [_wrapped(ht, action_of(spec, ht.action), pipeline) for ht in spec.tools]
        items = {item.key: item for item in spec.contract}
        coded: dict[str, list[str]] = {}
        state.status = status
        journal.save()
        while ctx.settings.repair_enabled and not ctx.budget.exhausted:
            _release_answered(state, pipeline, status)
            pending = state.pending
            if pending is not None:
                # A task cut by a pause or a restart resumes first, whatever its item's state now:
                # it may hold an action the researcher has just answered.
                red = status[pending["item"]]
            else:
                red = next(
                    (
                        s
                        for s in status.values()
                        if s.state is ItemState.red
                        and s.key not in state.waiting
                        and _ready(items[s.key], status)
                    ),
                    None,
                )
                if red is None:
                    break
            item = items[red.key]
            queued_by_code = (
                await _call_by_code(ctx, item, red, ws, wrapped, pipeline, coded)
                if pending is None
                else None
            )
            if queued_by_code is not None:
                status = refresh(ctx, spec, ws, status)
                if queued_by_code and status[item.key].state is ItemState.red:
                    state.waiting[item.key] = queued_by_code
                state.status = status
                journal.save()
                continue
            if pending is None:
                pending = {
                    "item": item.key,
                    "attempt": state.attempts.get(item.key, 0) + 1,
                    "task": _task(
                        spec,
                        item,
                        red,
                        ws,
                        state.notes.get(item.key, []),
                        _guidance(ctx),
                        ws.researcher_words(),
                        nonce_for(ctx, f"repair-{item.key}.value"),
                    ),
                    "max_tokens": max(1, allowance - red.spent_tokens),
                    "used_before": ctx.budget.used,
                    "entries_before": len(pipeline.entries()),
                }
                state.pending = pending
                journal.save()
            gave_up: list[str] = []
            result = await run_agent(
                ctx,
                f"repair-{item.key}",
                key=f"repair-{item.key}-{pending['attempt']}",
                role="stage",
                system=spec.system_prompt,
                task=pending["task"],
                frame_results=True,
                tools=[*wrapped, *_builtins(spec, ws, gave_up, item)],
                finish=Finish(
                    Repaired,
                    _accepted(
                        item,
                        ws,
                        gave_up,
                        pipeline,
                        pending.get("entries_before", len(pipeline.entries())),
                    ),
                ),
                limits=AgentLimits(max_turns=spec.repair_turns, max_tokens=pending["max_tokens"]),
            )
            spent = max(0, ctx.budget.used - pending["used_before"])
            called = {c.tool for c in result.trace.calls} - {*BUILTIN_TOOLS, "finish"}
            state.tried[item.key] = sorted(set(state.tried.get(item.key, [])) | called)
            state.attempts[item.key] = pending["attempt"]
            state.pending = None
            status[item.key] = red.model_copy(update={"spent_tokens": red.spent_tokens + spent})
            status = refresh(ctx, spec, ws, status)
            now = status[item.key]
            state.cannot_repair = gave_up[-1] if gave_up else ""
            state.notes.setdefault(item.key, []).append(
                AttemptNote(
                    attempt=pending["attempt"],
                    tools=sorted(called),
                    state_after=now.state.value,
                    reason_after=now.reason,
                    note="; ".join(
                        n
                        for n in (
                            f"cannot repair: {gave_up[-1]}" if gave_up else "",
                            result.output.note if result.output is not None else "",
                        )
                        if n
                    ),
                )
            )
            queued = sorted(
                {
                    e.action
                    for e in pipeline.entries()[
                        pending.get("entries_before", len(pipeline.entries())) :
                    ]
                    if e.outcome is Outcome.queued
                }
            )
            cause = _stuck_cause(gave_up, now, allowance, pending["attempt"], max_attempts)
            if queued and now.state is ItemState.red:
                state.waiting[item.key] = queued
            elif cause and item.last_resort is not None and item.last_resort(ws):
                status = refresh(ctx, spec, ws, status)
            elif cause:
                reason = gave_up[-1] if gave_up else now.reason
                stuck = now.model_copy(update={"state": ItemState.needs_you, "reason": reason})
                _emit_change(ctx, now, stuck)
                status[item.key] = stuck
                pipeline.add_needs_you(
                    item.key,
                    item.plain_label,
                    gave_up[-1] if gave_up else "",
                    now.reason,
                    cause,
                    item.if_stuck,
                )
            state.status = status
            journal.save()
    return status


async def _call_by_code(
    ctx: RunContext,
    item: ContractItem,
    red: ItemStatus,
    ws: Workspace,
    tools: Sequence[Tool[Any]],
    pipeline: ActionPipeline,
    coded: dict[str, list[str]],
) -> list[str] | None:
    """Make the call the item names for itself (``ContractItem.by_code``) instead of starting an
    agent task. ``None`` when no call was made; else the actions this call queued for the away
    researcher. A call that fails leaves the item red, and the item gets its agent task."""
    if item.by_code is None:
        return None
    earlier = coded.setdefault(item.key, [])
    if len(earlier) >= _CODE_CALLS or red.reason in earlier:
        return None
    call = item.by_code(ws)
    if call is None:
        return None
    name, args = call
    tool = next((t for t in tools if t.name == name), None)
    if tool is None:
        raise SpecError(f"item {item.key!r} makes its call with {name!r}, which is not a tool")
    earlier.append(red.reason)
    before = len(pipeline.entries())
    try:
        await tool.run(ctx, args)
    except RunInterrupted:
        raise
    except Exception as exc:  # noqa: BLE001 - the item stays red and its agent task reads why
        logger.warning("%s: the call %s failed: %s", item.key, name, scrub(f"{exc!r}"))
        return []
    return sorted({e.action for e in pipeline.entries()[before:] if e.outcome is Outcome.queued})


def _release_answered(
    state: HarnessState, pipeline: ActionPipeline, status: dict[str, ItemStatus]
) -> None:
    """Drop the wait of an item that is no longer red, or whose queued actions have no open
    question left in the inbox (the researcher answered them): it gets a task again."""
    asked = {i.action for i in pipeline.inbox() if i.kind is InboxKind.question}
    for key in list(state.waiting):
        if status[key].state is not ItemState.red or not asked.intersection(state.waiting[key]):
            del state.waiting[key]


def _ready(item: ContractItem, status: dict[str, ItemStatus]) -> bool:
    """Every item ``item`` requires is met; a red item that waits for another gets no task."""
    met = (ItemState.green, ItemState.not_applicable)
    return all(status[key].state in met for key in item.requires if key in status)


def _stuck_cause(
    gave_up: list[str], now: ItemStatus, allowance: int, attempt: int, max_attempts: int
) -> str:
    """Why a red item goes to the researcher now, in plain words; empty while it gets another
    task."""
    if now.state is not ItemState.red:
        return ""
    if gave_up:
        return "The agent said its tools cannot repair it."
    if now.spent_tokens >= allowance:
        return "It spent its share of the run budget."
    if attempt >= max_attempts:
        return f"It stayed unmet after {attempt} repair tasks."
    return ""


def _accepted(
    item: ContractItem,
    ws: Workspace,
    gave_up: list[str],
    pipeline: ActionPipeline,
    entries_before: int,
):
    """The finish check: accepted when the item's own check passes, after ``cannot_repair``, or
    when this task queued an action for the away researcher (the item waits for the answer)."""

    def check(_: Repaired, __: Any) -> list[str]:
        if gave_up or any(e.outcome is Outcome.queued for e in pipeline.entries()[entries_before:]):
            return []
        (row,) = peek([item], ws)
        return [] if row["state"] != "red" else [row["reason"] or f"{item.key} is red"]

    return check
