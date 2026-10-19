"""A bounded tool-calling agent for steps whose next action depends on what they observe.

Use an agent only when the next action depends on observations from a real environment (search
results, files, a tool's output). Otherwise a plain call or a pipeline is simpler and cheaper.

The loop is bounded by turns and tokens. The model ends it with the terminal ``finish`` tool; code
checks that output and sends the problems back as the tool result so the model may retry. Limits
and errors never raise out of ``run_agent`` (R1): the result says why it stopped and the step
decides (fallback or gap). Only ``RunInterrupted`` (pause, cancel) propagates.
"""

from __future__ import annotations

import asyncio
import contextvars
import inspect
import json
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol

from pydantic import BaseModel, ValidationError

from .context import RunInterrupted
from .redact import scrub
from .spec import SpecError

if TYPE_CHECKING:
    from .context import RunContext

FINISH_TOOL = "finish"
DEFAULT_MAX_TOKENS = 8192  # charged for a call whose provider reports no usage and sets no cap
_SUMMARY_CHARS = 200

Stopped = Literal["finished", "turns", "tokens", "error"]


# -- the LLM protocol -------------------------------------------------------------------------


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str | dict[str, Any]  # a JSON object, as text or already parsed


@dataclass(frozen=True)
class Usage:
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class Reply:
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    usage: Usage | None = None  # None: the provider reported nothing


class ToolCallingLLM(Protocol):
    """What ``ctx.llm_tools(role)`` needs from the engine's client. ``messages`` and ``tools``
    use the OpenAI chat shape. The client must NOT add to ``ctx.usage`` for these calls: the
    agent loop does it from ``Reply.usage``. An optional ``max_tokens`` attribute (or
    ``cfg.max_tokens``) is what a call is charged when the reply has no usage."""

    def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> Reply | Awaitable[Reply]: ...


# -- tools, trace, limits ---------------------------------------------------------------------


@dataclass(frozen=True)
class Tool[A: BaseModel]:
    """``run(ctx, args)`` returns a JSON-able value; sync functions run in a worker thread. To
    record what the agent observed, call ``observe(key, ids)`` inside ``run``."""

    name: str
    description: str
    args: type[A]
    run: Callable[[RunContext, A], Awaitable[Any] | Any]


@dataclass(frozen=True)
class AgentLimits:
    max_turns: int = 12
    max_tokens: int = 150_000
    max_calls_per_turn: int = 8


#: The name in the spec; ``logos_engine.Limits`` is the run's limits, so the root exports
#: ``AgentLimits``.
Limits = AgentLimits


@dataclass(frozen=True)
class Call:
    turn: int
    tool: str
    args: dict[str, Any]
    result_summary: str
    ok: bool


@dataclass
class Trace:
    calls: list[Call] = field(default_factory=list)
    _seen: dict[str, set[str]] = field(default_factory=dict)

    def seen(self, key: str) -> set[str]:
        """Values that tools recorded under ``key`` with ``observe``."""
        return set(self._seen.get(key, ()))

    def _observe(self, key: str, values: Iterable[str]) -> None:
        self._seen.setdefault(key, set()).update(str(v) for v in values)


_current: contextvars.ContextVar[Trace | None] = contextvars.ContextVar("agent_trace", default=None)


def observe(key: str, values: Iterable[str]) -> None:
    """Record, from inside ``Tool.run``, values the agent has now seen (e.g. paper ids). The
    running agent's trace is found through a context variable, so sync tools in worker threads
    and async tools both work. Outside a running agent it does nothing."""
    trace = _current.get()
    if trace is not None:
        trace._observe(key, values)


@dataclass(frozen=True)
class Finish[T: BaseModel]:
    schema: type[T]
    check: Callable[[T, Trace], list[str]]  # problems; empty means accepted


@dataclass
class AgentResult[T: BaseModel]:
    output: T | None
    stopped: Stopped
    trace: Trace
    problems: list[str] = field(default_factory=list)  # why it did not finish, or last rejection


# -- the loop ---------------------------------------------------------------------------------


def _schema(name: str, description: str, model: type[BaseModel]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": model.model_json_schema(),
        },
    }


def _short(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str, ensure_ascii=False)
    text = scrub(text)
    return text if len(text) <= _SUMMARY_CHARS else text[:_SUMMARY_CHARS] + "..."


def _errors(exc: ValidationError) -> list[str]:
    return [
        f"{'.'.join(map(str, e['loc'])) or 'arguments'}: {e['msg']}"
        for e in exc.errors(include_url=False, include_context=False, include_input=False)
    ]


def _parse(arguments: str | dict[str, Any]) -> dict[str, Any]:
    args = json.loads(arguments) if isinstance(arguments, str) else arguments
    if not isinstance(args, dict):
        raise ValueError("tool arguments must be a JSON object")
    return args


async def _complete(llm: Any, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Reply:
    if inspect.iscoroutinefunction(llm.complete):
        return await llm.complete(messages, tools)
    reply = await asyncio.to_thread(llm.complete, messages, tools)
    return await reply if inspect.isawaitable(reply) else reply


async def _run_tool(ctx: RunContext, tool: Tool[Any], args: dict[str, Any]) -> Any:
    parsed = tool.args.model_validate(args)
    if inspect.iscoroutinefunction(tool.run):
        return await tool.run(ctx, parsed)
    result = await asyncio.to_thread(tool.run, ctx, parsed)
    return await result if inspect.isawaitable(result) else result


def _finish[T: BaseModel](
    finish: Finish[T], args: dict[str, Any], trace: Trace
) -> tuple[T | None, Any]:
    try:
        output = finish.schema.model_validate(args)
    except ValidationError as exc:
        return None, {"accepted": False, "problems": _errors(exc)}
    found = finish.check(output, trace)
    if found:
        return None, {"accepted": False, "problems": list(found)}
    return output, {"accepted": True}


def _charge(ctx: RunContext, key: str, name: str, role: str, llm: Any, reply: Reply) -> int:
    """Add the call's tokens to ``ctx.usage``; return them. Unknown usage is charged at the
    call's ``max_tokens`` (over rather than under) and an activity says so."""
    if reply.usage is not None:
        ctx.usage.add(role, reply.usage.input_tokens, reply.usage.output_tokens)
        return reply.usage.input_tokens + reply.usage.output_tokens
    cap = getattr(getattr(llm, "cfg", None), "max_tokens", None)
    if not isinstance(cap, int) or isinstance(cap, bool) or cap < 0:
        cap = getattr(llm, "max_tokens", None)
    if not isinstance(cap, int) or isinstance(cap, bool) or cap < 0:
        cap = DEFAULT_MAX_TOKENS
    ctx.usage.add(role, 0, cap)
    ctx.emit(
        f"{key}.agent.usage_assumed",
        {"agent": name, "tokens": cap},
        summary=f"The provider reported no usage; {cap} tokens were charged.",
    )
    return cap


async def run_agent[T: BaseModel](
    ctx: RunContext,
    name: str,
    *,
    role: Literal["stage", "review"],
    system: str,
    task: str | dict[str, Any],
    tools: list[Tool[Any]],
    finish: Finish[T],
    limits: AgentLimits = AgentLimits(),  # noqa: B008 - frozen
) -> AgentResult[T]:
    """Run the loop. Never raises for limits or errors; see ``AgentResult.stopped``."""
    by_name = {t.name: t for t in tools}
    if FINISH_TOOL in by_name or len(by_name) != len(tools):
        raise SpecError(f"agent {name}: tool names must be unique and not {FINISH_TOOL!r}")
    llm = ctx.llm_tools(role)  # SpecError when the engine's client cannot call tools
    key = ctx.engine_key
    provider_tools = [_schema(t.name, t.description, t.args) for t in tools]
    provider_tools.append(
        _schema(
            FINISH_TOOL,
            "End the task with your final answer. Problems with it are returned; fix and call "
            "finish again.",
            finish.schema,
        )
    )
    trace = Trace()
    context_token = _current.set(trace)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system},
        {
            "role": "user",
            "content": task if isinstance(task, str) else json.dumps(task, ensure_ascii=False),
        },
    ]
    tokens = 0
    turns = 0
    problems: list[str] = []
    stopped: Stopped = "turns"

    try:
        while True:
            ctx.checkpoint()
            if turns >= limits.max_turns:
                stopped = "turns"
                problems = problems or [f"no accepted answer within {limits.max_turns} turns"]
                break
            turns += 1
            try:
                reply = await _complete(llm, messages, provider_tools)
            except Exception as exc:  # noqa: BLE001 - a provider failure ends the agent, not the run
                stopped, problems = "error", [scrub(f"model call failed: {exc}")]
                break
            tokens += _charge(ctx, key, name, role, llm, reply)
            if tokens > limits.max_tokens:
                stopped = "tokens"
                problems = [f"token limit {limits.max_tokens} reached"]
                break

            assistant: dict[str, Any] = {"role": "assistant", "content": reply.content}
            if reply.tool_calls:
                assistant["tool_calls"] = [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {
                            "name": c.name,
                            "arguments": c.arguments
                            if isinstance(c.arguments, str)
                            else json.dumps(c.arguments),
                        },
                    }
                    for c in reply.tool_calls
                ]
            messages.append(assistant)
            if not reply.tool_calls:
                messages.append(
                    {
                        "role": "user",
                        "content": "Plain-text replies are discarded. Use the tools, or call "
                        f"{FINISH_TOOL} with your final answer.",
                    }
                )
                continue

            for index, call in enumerate(reply.tool_calls):
                ok = True
                accepted: T | None = None
                args: dict[str, Any] = {}
                result: Any
                if index >= limits.max_calls_per_turn:
                    result, ok = (
                        {"error": f"at most {limits.max_calls_per_turn} calls per turn"},
                        False,
                    )
                else:
                    try:
                        args = _parse(call.arguments)
                        if call.name == FINISH_TOOL:
                            accepted, result = _finish(finish, args, trace)
                            if accepted is None:
                                ok, problems = False, result["problems"]
                        elif call.name in by_name:
                            result = await _run_tool(ctx, by_name[call.name], args)
                        else:
                            result, ok = {"error": f"unknown tool {call.name!r}"}, False
                    except RunInterrupted:
                        raise
                    except ValidationError as exc:
                        result, ok = {"error": "; ".join(_errors(exc))}, False
                    except Exception as exc:  # noqa: BLE001 - a tool failure goes to the model
                        result, ok = {"error": scrub(f"{type(exc).__name__}: {exc}")}, False
                    if isinstance(result, dict) and "error" in result:
                        ok = False
                trace.calls.append(Call(turns, call.name, args, _short(result), ok))
                ctx.emit(
                    f"{key}.agent.tool",
                    {
                        "agent": name,
                        "turn": turns,
                        "tool": call.name,
                        "args": _short(args),
                        "ok": ok,
                    },
                    summary=f"{name}: {call.name}" + ("" if ok else " (failed)"),
                )
                if accepted is not None:
                    stopped = "finished"
                    return AgentResult(accepted, stopped, trace, [])
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps(result, default=str, ensure_ascii=False),
                    }
                )
        return AgentResult(None, stopped, trace, problems)
    finally:
        _current.reset(context_token)
        ctx.emit(
            f"{key}.agent.done",
            {"agent": name, "stopped": stopped, "turns": turns, "tokens": tokens},
            summary=f"{name}: {stopped} after {turns} turns",
        )


def run_agent_blocking(ctx: RunContext, *args: Any, **kwargs: Any) -> AgentResult[Any]:
    """``run_agent`` for sync steps (run in a worker thread); never call it from async code."""
    return ctx._blocking(run_agent(ctx, *args, **kwargs))
