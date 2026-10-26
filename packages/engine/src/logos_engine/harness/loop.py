"""The agent loop over red contract items: code first (the prelude), then one bounded agent task
per red item, every tool call going through the action pipeline."""

import asyncio
import inspect
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from logos_contract.actions import CATALOGUE, ActionType
from pydantic import BaseModel

from ..agent import AgentLimits, Finish, Tool, run_agent
from ..context import RunContext
from ..spec import SpecError
from .actions import ActionPipeline, Outcome
from .contract import Actor, ContractItem, ItemState, ItemStatus, Workspace, evaluate

if TYPE_CHECKING:
    from .spec import HarnessSpec


@dataclass(frozen=True)
class HarnessTool:
    tool: Tool[Any]
    action: str  # a catalogue action name, or one of the engine's own actions


class Repaired(BaseModel):
    note: str


_workspace: ContextVar[Workspace | None] = ContextVar("harness_workspace", default=None)


def current_workspace() -> Workspace:
    """The workspace of the run whose agent is calling a tool. Tools take only ``(ctx, args)``, so
    this is how a tool reaches the objects of the run."""
    ws = _workspace.get()
    if ws is None:
        raise RuntimeError("no harness workspace: call this from a tool run by the harness")
    return ws


@contextmanager
def _bound(ws: Workspace) -> Iterator[None]:
    token = _workspace.set(ws)
    try:
        yield
    finally:
        _workspace.reset(token)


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
        outcome = await pipeline.submit(action, plain, Actor.agent, do)
        if outcome is Outcome.done:
            return box[0]
        reason = pipeline.entries()[-1].reason
        return {"outcome": outcome.value, "reason": reason or "waiting for the researcher"}

    return replace(ht.tool, run=run)


def _task(item: ContractItem, status: ItemStatus) -> str:
    return (
        f"Repair contract item {item.key}.\n"
        f"Reason it is not met: {status.reason or 'no reason given'}\n"
        f"Field it covers: {item.covers}"
    )


def _emit_change(ctx: RunContext, before: ItemStatus | None, after: ItemStatus) -> None:
    if before is not None and (before.state, before.reason) == (after.state, after.reason):
        return
    ctx.emit(
        f"{ctx.engine_key}.item",
        {"key": after.key, "state": after.state.value, "reason": after.reason},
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
    ctx: RunContext, spec: "HarnessSpec", ws: Workspace, pipeline: ActionPipeline
) -> dict[str, ItemStatus]:
    """Run the prelude, then repair red items one at a time until none is red, the run budget is
    spent, or an item has used its share of the budget and goes to the researcher."""
    with _bound(ws):
        for prelude in spec.prelude:
            prelude(ctx, ws)
        status = refresh(ctx, spec, ws, {})
        allowance = int(ctx.settings.item_budget_share * ctx.budget.remaining)
        wrapped = [_wrapped(ht, action_of(spec, ht.action), pipeline) for ht in spec.tools]
        tried: dict[str, set[str]] = {}
        items = {item.key: item for item in spec.contract}
        while not ctx.budget.exhausted:
            red = next((s for s in status.values() if s.state is ItemState.red), None)
            if red is None:
                break
            item = items[red.key]
            used_before = ctx.budget.used
            result = await run_agent(
                ctx,
                f"repair-{item.key}",
                role="stage",
                system=spec.system_prompt,
                task=_task(item, red),
                tools=wrapped,
                finish=Finish(Repaired, _still_red(item, ws)),
                limits=AgentLimits(max_tokens=max(1, allowance - red.spent_tokens)),
            )
            spent = ctx.budget.used - used_before
            tried.setdefault(item.key, set()).update(c.tool for c in result.trace.calls)
            status[item.key] = red.model_copy(update={"spent_tokens": red.spent_tokens + spent})
            status = refresh(ctx, spec, ws, status)
            now = status[item.key]
            if now.state is ItemState.red and (spent == 0 or now.spent_tokens >= allowance):
                stuck = now.model_copy(update={"state": ItemState.needs_you})
                _emit_change(ctx, now, stuck)
                status[item.key] = stuck
                pipeline.add_needs_you(item.key, stuck.reason, sorted(tried[item.key]))
    return status


def _still_red(item: ContractItem, ws: Workspace):
    """The finish check: the answer is accepted only when the item's own check passes."""

    def check(_: Repaired, __: Any) -> list[str]:
        (after,) = evaluate([item], ws, {}).values()
        return [] if after.state is not ItemState.red else [after.reason or f"{item.key} is red"]

    return check
