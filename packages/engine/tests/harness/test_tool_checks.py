"""A tool call is checked before it runs, tells the agent what it changed, and the reads of one
turn run at once; calls by code of items on different objects run together."""

import asyncio
import threading
import time
from dataclasses import replace
from typing import Any

from logos_contract.actions import Level, PermissionPolicy, Presence, Preset
from pydantic import BaseModel

from logos_engine import AgentLimits, Finish, MemoryLogStore, Tool
from logos_engine.agent import run_agent
from logos_engine.harness import (
    ActionPipeline,
    Actor,
    CheckResult,
    ContractItem,
    HarnessSettings,
    HarnessTool,
    ItemState,
    Workspace,
    bound_workspace,
    current_workspace,
    work,
)
from logos_engine.harness.arguments import NORMALIZED, check_arguments
from logos_engine.harness.journal import HarnessState, Journal
from logos_engine.harness.loop import _wrapped

from .toy_engine import (
    GOOD_REPLIES,
    SET_GREETING,
    STUBBORN_REPLIES,
    TOY,
    ToyCtx,
    set_greeting_tool,
)

COLUMNS = {
    "type": "object",
    "properties": {
        "column": {"type": "string", "enum": ["salary", "hours", "country"]},
        "others": {"type": "array", "items": {"type": "string", "enum": ["salary", "hours"]}},
    },
}


def test_a_value_outside_its_enum_is_refused_with_the_closest_values_and_the_rule():
    checked = check_arguments(COLUMNS, {"column": "salry"})
    assert checked.refusal.startswith("column 'salry' is not one of the values that exist now")
    assert "Closest: salary" in checked.refusal and "Rule:" in checked.refusal
    assert check_arguments(COLUMNS, {"column": "hours", "others": ["salary"]}).refusal == ""
    assert "others 'country'" in check_arguments(COLUMNS, {"others": ["hours", "country"]}).refusal


def test_a_value_that_differs_only_in_case_or_spaces_is_put_right_only_when_allowed():
    assert check_arguments(COLUMNS, {"column": " Salary"}).refusal
    fixed = check_arguments(COLUMNS, {"column": " Salary", "others": ["HOURS"]}, normalize=True)
    assert fixed.refusal == "" and fixed.args == {"column": "salary", "others": ["hours"]}
    assert ("column", " Salary", "salary") in fixed.fixed


class ColumnArgs(BaseModel):
    column: str


def _pipeline(ctx, ws):
    policy = PermissionPolicy(presets={"toy": Preset.co_work}, presence=Presence.present)
    return ActionPipeline(ctx, ws, policy, "toy", [], lambda: None)


async def test_a_refused_argument_never_runs_the_tool_nor_reaches_the_pipeline():
    ctx = ToyCtx(GOOD_REPLIES)
    ws = Workspace(ctx)
    pipeline = _pipeline(ctx, ws)
    ran: list[str] = []
    tool = Tool("pick", "Pick a column.", ColumnArgs, lambda c, a: ran.append(a["column"]) or {})
    wrapped = _wrapped(
        HarnessTool(tool, SET_GREETING.name, schema=lambda w: COLUMNS), SET_GREETING, pipeline
    )
    with bound_workspace(ws):
        answer = await wrapped.run(ctx, {"column": "salry"})
    assert "Closest: salary" in answer["error"]
    assert ran == [] and pipeline.entries() == []


async def test_a_normalized_call_runs_with_the_allowed_value_and_says_so():
    ctx = ToyCtx(GOOD_REPLIES)
    ctx.settings = HarnessSettings(normalize_arguments=True)
    ws = Workspace(ctx)
    ran: list[str] = []
    tool = Tool("pick", "Pick.", ColumnArgs, lambda c, a: ran.append(a["column"]) or {"ok": True})
    wrapped = _wrapped(
        HarnessTool(tool, SET_GREETING.name, schema=lambda w: COLUMNS),
        SET_GREETING,
        _pipeline(ctx, ws),
    )
    with bound_workspace(ws):
        answer = await wrapped.run(ctx, {"column": "SALARY"})
    assert ran == ["salary"] and answer["check"] == NORMALIZED
    assert answer["normalized"] == [{"argument": "column", "given": "SALARY", "used": "salary"}]


async def test_the_answer_of_a_call_carries_the_items_it_changed_when_progress_is_pushed():
    for push in (True, False):
        ctx = ToyCtx(GOOD_REPLIES)
        ctx.settings = HarnessSettings(push_progress=push)
        ws = Workspace(ctx)
        wrapped = _wrapped(
            HarnessTool(set_greeting_tool, SET_GREETING.name),
            SET_GREETING,
            _pipeline(ctx, ws),
            contract=TOY.contract,
        )
        with bound_workspace(ws):
            answer = await wrapped.run(ctx, set_greeting_tool.args(text="Hello there"))
        if push:
            assert answer["contract"] == [{"key": "greeting", "state": "green", "reason": ""}]
        else:
            assert "contract" not in answer


# -- the reads of one turn -------------------------------------------------------------------------


class Q(BaseModel):
    q: str


class Out(BaseModel):
    answer: str


class _Script:
    max_tokens = 1

    def __init__(self, replies):
        self.replies, self.calls = replies, 0

    def complete(self, messages, tools, **kwargs):
        reply = self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        return reply


async def _two_reads(parallel: bool) -> tuple[list[bool], Any]:
    """An agent that reads twice in one turn; each read waits up to half a second for the other
    to start. Returns whether each read saw the other start, and the result."""
    from agent_support import Host, step

    met = threading.Event()
    started: list[str] = []
    seen: list[bool] = []

    def look(ctx: Any, args: Q) -> dict[str, Any]:
        started.append(args.q)
        if len(started) == 2:
            met.set()
        seen.append(met.wait(timeout=0.5 if len(started) == 1 else 0.0) or met.is_set())
        return {"read": args.q}

    tool = Tool("look", "Look.", Q, look, read_only=True)
    reads = step(("look", {"q": "a"}), ("look", {"q": "b"}))
    llm = _Script([reads, step(("finish", {"answer": "x"}))])
    result = await run_agent(
        Host(llm, MemoryLogStore()),
        "reader",
        role="stage",
        system="s",
        task="t",
        tools=[tool],
        finish=Finish(Out, lambda o, t: []),
        limits=AgentLimits(),
        parallel_reads=parallel,
    )
    return seen, result


async def test_the_reads_of_one_turn_run_at_once_only_when_allowed_and_keep_their_order():
    for parallel in (True, False):
        seen, result = await _two_reads(parallel)
        assert result.output is not None
        assert seen[0] is parallel  # at once, the first read sees the second one start
        assert [c.args["q"] for c in result.trace.calls if c.tool == "look"] == ["a", "b"]


# -- calls by code on different objects ------------------------------------------------------------


def _by_code_spec(gate: threading.Event, starts: list[str]):
    class Text(BaseModel):
        text: str

    def writer(obj: str):
        def run(ctx: Any, args: Text) -> dict[str, Any]:
            starts.append(obj)
            if len(starts) == 2:
                gate.set()
            gate.wait(timeout=0.5)
            current_workspace().put(obj, {"text": args.text}, Actor.code)
            return {"ok": True}

        return Tool(f"write_{obj}", f"Write {obj}.", Text, run)

    def check(obj: str):
        return lambda ws: CheckResult(ws.get(obj) is not None, f"{obj} is missing")

    def by_code(obj: str):
        return lambda ws: (f"write_{obj}", writer(obj).args(text="Hello"))

    return replace(
        TOY,
        contract=[
            ContractItem("left", "left", check("left"), by_code=by_code("left")),
            ContractItem("right", "right", check("right"), by_code=by_code("right")),
        ],
        tools=[
            HarnessTool(writer("left"), SET_GREETING.name, writes=("left",)),
            HarnessTool(writer("right"), SET_GREETING.name, writes=("right",)),
        ],
    )


async def test_calls_by_code_of_items_on_different_objects_run_together_only_at_once():
    for concurrency, together in ((2, True), (1, False)):
        gate, starts = threading.Event(), []
        spec = _by_code_spec(gate, starts)
        ctx = ToyCtx(GOOD_REPLIES, budget=2_000)
        ctx.settings = HarnessSettings(concurrency=concurrency)
        ws = Workspace(ctx)
        began = asyncio.get_running_loop().time()
        status = await work(ctx, spec, ws, _pipeline(ctx, ws))
        took = asyncio.get_running_loop().time() - began
        assert all(s.state is ItemState.green for s in status.values())
        assert ctx.llm_calls == 0
        # together, neither call waits out the other's half second
        assert (took < 0.45) is together


def _shared_action_spec():
    """Two items on two objects whose calls by code share one action: the call of ``b`` runs and
    leaves ``b`` red, the call of ``a`` must be approved, so it is queued for the away researcher
    while the call of ``b`` is still running."""

    class Text(BaseModel):
        text: str

    def writer(obj: str, pause: float):
        def run(ctx: Any, args: Text) -> dict[str, Any]:
            time.sleep(pause)
            current_workspace().put(obj, {"text": args.text}, Actor.code)
            return {"ok": True}

        return Tool(f"write_{obj}", f"Write {obj}.", Text, run)

    def check(obj: str):
        def judged(ws: Workspace) -> CheckResult:
            value = ws.get(obj)
            return CheckResult(value is not None and value["text"] == "good", f"{obj} is not good")

        return judged

    def by_code(obj: str):
        return lambda ws: (f"write_{obj}", writer(obj, 0).args(text="first try"))

    return replace(
        TOY,
        contract=[
            ContractItem("b", "b", check("b"), by_code=by_code("b")),
            ContractItem("a", "a", check("a"), by_code=by_code("a")),
        ],
        tools=[
            HarnessTool(writer("b", 0.3), SET_GREETING.name),
            HarnessTool(writer("a", 0), SET_GREETING.name, hint=lambda args: Level.must_ask),
        ],
    )


async def test_an_item_whose_call_by_code_queued_nothing_does_not_wait_for_a_question_of_another():
    ctx = ToyCtx(STUBBORN_REPLIES, budget=100_000)
    ctx.settings = HarnessSettings(concurrency=2, item_max_attempts=1)
    state = HarnessState()
    journal = Journal(ctx, state, persist=False)
    ws = Workspace(ctx, journal)
    policy = PermissionPolicy(presets={"toy": Preset.co_work}, presence=Presence.away)
    pipeline = ActionPipeline(ctx, ws, policy, "toy", [], lambda: None)
    await work(ctx, _shared_action_spec(), ws, pipeline, journal)
    assert state.waiting.get("a") == [SET_GREETING.name]  # the question is the call of a's
    assert "b" not in state.waiting
    assert "repair-b" in {e["agent"] for e in ctx.events if e["type"] == "toy.agent.done"}


def _one_object_spec(writes: tuple[str, ...]):
    """Two items on two objects whose calls by code both write ``recipe`` (each puts its own
    step into it): the objects the items cover are not the object the calls write."""

    class Step(BaseModel):
        step: str

    flying: list[int] = [0, 0]  # in flight now, most at once
    lock = threading.Lock()

    def add_step(ctx: Any, args: Step) -> dict[str, Any]:
        with lock:
            flying[0] += 1
            flying[1] = max(flying)
        time.sleep(0.1)
        ws = current_workspace()
        recipe = ws.get("recipe") or {"steps": []}
        ws.put("recipe", {"steps": [*recipe["steps"], args.step]}, Actor.code)
        ws.put(args.step, {"done": True}, Actor.code)
        with lock:
            flying[0] -= 1
        return {"ok": True}

    tool = Tool("add_step", "Add a step to the recipe.", Step, add_step)

    def check(obj: str):
        return lambda ws: CheckResult(ws.get(obj) is not None, f"{obj} is missing")

    def by_code(obj: str):
        return lambda ws: ("add_step", tool.args(step=obj))

    spec = replace(
        TOY,
        contract=[
            ContractItem("left", "left", check("left"), by_code=by_code("left")),
            ContractItem("right", "right", check("right"), by_code=by_code("right")),
        ],
        tools=[HarnessTool(tool, SET_GREETING.name, writes=writes)],
    )
    return spec, flying


async def test_calls_by_code_that_write_one_object_never_run_together():
    for writes in (("recipe", "left", "right"), ()):  # declared, and a tool that declares nothing
        spec, flying = _one_object_spec(writes)
        ctx = ToyCtx(GOOD_REPLIES, budget=2_000)
        ctx.settings = HarnessSettings(concurrency=2)
        ws = Workspace(ctx)
        status = await work(ctx, spec, ws, _pipeline(ctx, ws))
        assert all(s.state is ItemState.green for s in status.values())
        assert flying[1] == 1
        assert sorted(ws.get("recipe")["steps"]) == ["left", "right"]  # no step was lost
