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
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol

from pydantic import BaseModel, ValidationError

from . import loop_rules as rules
from .budget import BudgetExhausted, StageCapReached, TokenBudget
from .context import AskLimitReached, AskOption, RunInterrupted
from .provider import ProviderUnavailable
from .redact import scrub
from .spec import SpecError

if TYPE_CHECKING:
    from .context import RunContext

FINISH_TOOL = "finish"
ASK_USER_TOOL = "ask_user"
ASK_USER_PROMPT = (
    "Ask only when you cannot settle it from your inputs, or when you are not sure your choice "
    "is right. Never ask what the inputs already answer."
)
DEFAULT_MAX_TOKENS = 8192  # charged for a call whose provider reports no usage and sets no cap
_SUMMARY_CHARS = 200
Stopped = Literal["finished", "turns", "tokens", "error", "rejected"]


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
    cached_tokens: int | None = None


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
    args: type[A] | type[dict]
    run: Callable[[RunContext, Any], Awaitable[Any] | Any]
    #: A raw JSON schema sent instead of ``args``' own; ``run`` then gets the parsed ``dict``.
    parameters: dict[str, Any] | None = None
    #: False: an identical repeat runs again (its result depends on what was read since).
    memo: bool = True
    #: True: the tool changes what other tools return, so earlier calls may run again.
    mutates: bool = False


@dataclass(frozen=True)
class AgentLimits:
    max_turns: int = 12
    max_tokens: int = 150_000
    max_calls_per_turn: int = 8
    max_result_chars: int = 12_000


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

    def dump(self) -> dict[str, Any]:
        """The trace as JSON-able data (saved with an agent's state)."""
        return {
            "calls": [asdict(c) for c in self.calls],
            "seen": {k: sorted(v) for k, v in self._seen.items()},
        }

    def restore(self, data: dict[str, Any]) -> None:
        self.calls = [Call(**c) for c in data["calls"]]
        self._seen = {k: set(v) for k, v in data["seen"].items()}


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
    #: Replaces schema validation and ``check``: returns the output and its problems; an output
    #: with problems is rejected.
    #: It may be async (a guard that downloads artifacts).
    validate: (
        Callable[
            [dict[str, Any], Trace],
            tuple[T | None, list[str]] | Awaitable[tuple[T | None, list[str]]],
        ]
        | None
    ) = None
    #: A raw JSON schema sent instead of ``schema``'s own.
    parameters: dict[str, Any] | None = None


@dataclass
class AgentResult[T: BaseModel]:
    output: T | None
    stopped: Stopped
    trace: Trace
    problems: list[str] = field(default_factory=list)  # why it did not finish, or last rejection


class AgentObserver:
    """Hooks for a caller that keeps its own journal. Override what you need; all are no-ops."""

    def before_call(self, turn: int, messages: list[dict[str, Any]]) -> None:
        pass

    def after_reply(self, turn: int, reply: Reply, llm: Any) -> None:
        pass

    def after_tool(
        self, turn: int, call: ToolCall, args: dict[str, Any], result: Any, ok: bool
    ) -> None:
        pass

    def tool_result_text(self, call: ToolCall, result: Any) -> str | None:
        """The text sent back for this result; None keeps the default (JSON)."""
        return None


# -- the ask_user tool ------------------------------------------------------------------------


class _AskArgs(BaseModel):
    question: str
    options: list[AskOption]
    recommended: str
    why: str


_ASK_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "question": {"type": "string", "description": "One clear question for the researcher."},
        "options": {
            "type": "array",
            "minItems": 2,
            "maxItems": 3,
            "description": "2 or 3 answers. The engine adds 'None of these: type the answer'.",
            "items": {
                "type": "object",
                "properties": {"id": {"type": "string"}, "label": {"type": "string"}},
                "required": ["id", "label"],
            },
        },
        "recommended": {"type": "string", "description": "The id of the option you would pick."},
        "why": {"type": "string", "description": "Why you are unsure; the researcher sees it."},
    },
    "required": ["question", "options", "recommended", "why"],
}


async def _ask_user(ctx: RunContext, args: dict[str, Any]) -> Any:
    parsed = _AskArgs.model_validate(args)  # a ValidationError goes back to the agent
    try:
        answer = await ctx.ask_async(
            parsed.question, parsed.options, parsed.recommended, parsed.why
        )
    except (ValueError, AskLimitReached) as exc:
        return {"error": str(exc)}
    return answer.model_dump()


def _ask_tool() -> Tool[Any]:
    return Tool(
        ASK_USER_TOOL,
        "Ask the researcher a question when you are unsure. Give 2 or 3 options and the id of "
        "the one you recommend. The result holds option_id, label, text (what the researcher "
        "typed when none of the options fit) and by.",
        dict,
        _ask_user,
        parameters=_ASK_PARAMETERS,
        memo=False,
    )


def _replay(messages: list[dict[str, Any]]) -> Reply:
    """The tool calls of the last assistant message, as the reply that made them."""
    last = next(m for m in reversed(messages) if m["role"] == "assistant")
    return Reply(
        content=last.get("content") or "",
        tool_calls=tuple(
            ToolCall(c["id"], c["function"]["name"], c["function"]["arguments"])
            for c in last["tool_calls"]
        ),
    )


# -- the loop ---------------------------------------------------------------------------------


def _schema(
    name: str, description: str, model: type[BaseModel] | type[dict], raw: dict[str, Any] | None
) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": raw if raw is not None else model.model_json_schema(),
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


def _accepts(llm: Any, keyword: str) -> bool:
    try:
        params = inspect.signature(llm.complete).parameters
    except (TypeError, ValueError):
        return False
    return keyword in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


async def _complete(
    llm: Any, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **kwargs: Any
) -> Reply:
    if inspect.iscoroutinefunction(llm.complete):
        return await llm.complete(messages, tools, **kwargs)
    reply = await asyncio.to_thread(llm.complete, messages, tools, **kwargs)
    return await reply if inspect.isawaitable(reply) else reply


async def _run_tool(ctx: RunContext, tool: Tool[Any], args: dict[str, Any]) -> Any:
    if tool.parameters is not None:
        parsed: Any = args
    else:
        parsed = tool.args.model_validate(args)
    if inspect.iscoroutinefunction(tool.run):
        return await tool.run(ctx, parsed)
    result = await asyncio.to_thread(tool.run, ctx, parsed)
    return await result if inspect.isawaitable(result) else result


async def _finish[T: BaseModel](
    finish: Finish[T], args: dict[str, Any], trace: Trace
) -> tuple[T | None, Any]:
    if finish.validate is not None:
        checked = finish.validate(args, trace)
        found_output, problems = await checked if inspect.isawaitable(checked) else checked
        if problems or found_output is None:
            return None, {"accepted": False, "problems": list(problems) or ["no answer"]}
        return found_output, {"accepted": True}
    try:
        output = finish.schema.model_validate(args)
    except ValidationError as exc:
        return None, {"accepted": False, "problems": _errors(exc)}
    found = finish.check(output, trace)
    if found:
        return None, {"accepted": False, "problems": list(found)}
    return output, {"accepted": True}


def _cap(llm: Any) -> int:
    """The reply limit a call sends: what the client says it sends (``reply_cap``), else its
    configured ``max_tokens``."""
    cap = getattr(llm, "reply_cap", None)
    if not isinstance(cap, int) or isinstance(cap, bool) or cap < 0:
        cap = getattr(getattr(llm, "cfg", None), "max_tokens", None)
    if not isinstance(cap, int) or isinstance(cap, bool) or cap < 0:
        cap = getattr(llm, "max_tokens", None)
    if not isinstance(cap, int) or isinstance(cap, bool) or cap < 0:
        cap = DEFAULT_MAX_TOKENS
    return cap


def _charge(
    ctx: RunContext, key: str, name: str, role: str, llm: Any, reply: Reply, budget: TokenBudget
) -> int:
    """Add the call's tokens to ``ctx.usage`` and ``budget`` (and its ancestors); return them.
    Unknown usage is charged at the call's ``max_tokens`` (over rather than under) and an
    activity says so."""
    if reply.usage is not None:
        ctx.usage.add(
            role,
            reply.usage.input_tokens,
            reply.usage.output_tokens,
            reply.usage.cached_tokens or 0,
            to=budget,
        )
        return reply.usage.input_tokens + reply.usage.output_tokens
    cap = _cap(llm)
    ctx.usage.add(role, 0, cap, to=budget)
    ctx.emit(
        f"{key}.agent.usage_assumed",
        {"agent": name, "tokens": cap},
        summary=f"The provider reported no usage; {cap} tokens were charged.",
    )
    return cap


def _emit_turn(
    ctx: RunContext, key: str, name: str, turn: int, reply: Reply, result_chars: int
) -> None:
    usage = reply.usage
    ctx.emit(
        f"{key}.agent.turn",
        {
            "agent": name,
            "turn": turn,
            "prompt_tokens": usage.input_tokens if usage else 0,
            "completion_tokens": usage.output_tokens if usage else 0,
            "tools": [c.name for c in reply.tool_calls],
            "result_chars": result_chars,
        },
        summary=f"{name}: turn {turn}",
    )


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
    finish_name: str = FINISH_TOOL,
    budget: TokenBudget | None = None,
    max_rejections: int | None = None,
    observer: AgentObserver | None = None,
    ask_user: bool = False,
) -> AgentResult[T]:
    """Run the loop. Never raises for limits or errors; see ``AgentResult.stopped``.

    ``finish_name`` names the terminal tool. ``budget`` is the agent's token budget: the final-turn
    projection and the stop use its ``remaining``, and every call charges it and its ancestors.
    A caller that resumes a task creates it with the tokens the task spent before
    (``parent.child(name, cap, used=...)``). Without one the agent gets a child of ``ctx.budget``
    capped at ``limits.max_tokens``; a resumed agent gets that child with the tokens it spent
    before the pause. ``limits.max_turns`` counts the turns of this call: a caller that resumes
    a task lowers it by the turns the task used (the saved turn count only numbers the turns).
    After ``max_rejections`` rejected finish calls the loop
    stops with ``stopped="rejected"``.

    ``ask_user`` adds the tool that asks the researcher (``ctx.ask``). Just before each ask the
    message list is saved in the step directory; a rerun of the step continues from it, without a
    model call, until that ask is answered. The file goes when the agent ends."""
    watch = observer or AgentObserver()
    if ask_user:
        tools = [*tools, _ask_tool()]
        system = system + "\n\n" + ASK_USER_PROMPT
    by_name = {t.name: t for t in tools}
    if finish_name in by_name or len(by_name) != len(tools):
        raise SpecError(f"agent {name}: tool names must be unique and not {finish_name!r}")
    llm = ctx.llm_tools(role)  # SpecError when the engine's client cannot call tools
    key = ctx.engine_key
    provider_tools = [_schema(t.name, t.description, t.args, t.parameters) for t in tools]
    provider_tools.append(
        _schema(
            finish_name,
            "End the task with your final answer. Problems with it are returned; fix and call "
            f"{finish_name} again.",
            finish.schema,
            finish.parameters,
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
    tokens = 0  # charged by this call
    rejections = 0
    turns = 0
    problems: list[str] = []
    stopped: Stopped = "turns"
    cap = _cap(llm)
    metered = {"metered": False} if _accepts(llm, "metered") else {}
    can_choose = _accepts(llm, "tool_choice")
    finish_tool = [provider_tools[-1]]
    memo = rules.CallMemo()
    resume: tuple[Reply, int] | None = None
    saved = ctx.load_agent_state(name) if ask_user else None
    spent = 0  # tokens a resumed agent spent before the pause
    if saved is not None:
        messages, turns, tokens = saved["messages"], saved["turns"], saved["tokens"]
        resume = (_replay(messages), saved["pending"])
        spent = saved.get("budget_used", 0)
        rejections = saved.get("rejections", 0)
        ctx.asks_used = saved.get("asked", 0)
        trace.restore(saved.get("trace") or {"calls": [], "seen": {}})
        memo.restore(saved.get("memo") or {})
    # a caller that passes a budget owns what a resumed task spent (see above)
    if budget is None:
        budget = ctx.budget.child(name, limits.max_tokens, used=spent)
    # the caller owns the turns a task used before a pause: ``max_turns`` counts from here
    last_turn = turns + limits.max_turns
    keep_state = False

    try:
        while True:
            ctx.checkpoint()
            if resume is None:
                if turns >= last_turn:
                    stopped = "turns"
                    problems = problems or [f"no accepted answer within {limits.max_turns} turns"]
                    break
                turns += 1
                send, kwargs = provider_tools, dict(metered)
                if rules.needs_final_turn(
                    used=0,
                    messages=messages,
                    reply_cap=cap,
                    budget=budget.remaining,
                    turn=turns,
                    max_turns=last_turn,
                ):
                    messages.append(rules.final_notice(finish_name))
                    send = finish_tool
                    if can_choose:
                        kwargs["tool_choice"] = rules.forced_choice(finish_name)
                watch.before_call(turns, messages)
                try:
                    reply = await _complete(llm, messages, send, **kwargs)
                except (ProviderUnavailable, BudgetExhausted, StageCapReached, SpecError):
                    raise  # the runner pauses or ends the stage; a SpecError is a developer error
                except Exception as exc:  # noqa: BLE001 - a provider failure ends the agent, not the run
                    stopped, problems = "error", [scrub(f"model call failed: {exc}")]
                    break
                tokens += _charge(ctx, key, name, role, llm, reply, budget)
                watch.after_reply(turns, reply, llm)
                over = budget.over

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
                # past the budget only a finish call is still looked at
                calls = [c for c in reply.tool_calls if not over or c.name == finish_name]
                start = 0
            else:
                reply, start = resume
                resume = None
                over, calls = False, list(reply.tool_calls)
            result_chars = 0
            accepted: T | None = None

            if not calls:
                if not over:
                    messages.append(
                        {
                            "role": "user",
                            "content": "Plain-text replies are discarded. Use the tools, or call "
                            f"{finish_name} with your final answer.",
                        }
                    )
                    _emit_turn(ctx, key, name, turns, reply, 0)
                    continue
            for index, call in enumerate(calls):
                if index < start:
                    continue
                ok = True
                args: dict[str, Any] = {}
                result: Any
                if index >= limits.max_calls_per_turn:
                    result, ok = (
                        {"error": f"at most {limits.max_calls_per_turn} calls per turn"},
                        False,
                    )
                else:
                    if ask_user and call.name == ASK_USER_TOOL:
                        ctx.save_agent_state(
                            name,
                            {
                                "messages": messages,
                                "turns": turns,
                                "tokens": tokens,
                                "pending": index,
                                "asked": ctx.asks_used,
                                "budget_used": budget.used,
                                "rejections": rejections,
                                "trace": trace.dump(),
                                "memo": memo.dump(),
                            },
                        )
                    try:
                        args = _parse(call.arguments)
                        if call.name == finish_name:
                            accepted, result = await _finish(finish, args, trace)
                            if accepted is None:
                                ok, problems = False, result["problems"]
                                rejections += 1
                        elif call.name in by_name:
                            tool = by_name[call.name]
                            earlier = memo.seen(call.name, args) if tool.memo else None
                            if earlier is not None:
                                result = memo.pointer(earlier)
                            else:
                                result = await _run_tool(ctx, tool, args)
                                failed = isinstance(result, dict) and "error" in result
                                if tool.mutates:
                                    memo = rules.CallMemo()
                                elif tool.memo and not failed:  # a retry of a failure runs again
                                    memo.add(call.name, args, turns)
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
                watch.after_tool(turns, call, args, result, ok)
                text = watch.tool_result_text(call, result)
                if text is None:
                    text = json.dumps(result, default=str, ensure_ascii=False)
                result_chars += len(text)
                if accepted is not None:
                    break
                text = rules.cap_result(text, limits.max_result_chars)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": text})
            _emit_turn(ctx, key, name, turns, reply, result_chars)
            if accepted is not None:
                stopped = "finished"
                return AgentResult(accepted, stopped, trace, [])
            if max_rejections is not None and rejections >= max_rejections:
                stopped = "rejected"
                break
            if over:
                stopped = "tokens"
                problems = problems or [f"token limit {budget.limit} reached"]
                break
        return AgentResult(None, stopped, trace, problems)
    except BaseException:
        keep_state = True  # a pause or an outage: the rerun continues from the saved messages
        raise
    finally:
        _current.reset(context_token)
        ctx.emit(
            f"{key}.agent.done",
            {"agent": name, "stopped": stopped, "turns": turns, "tokens": tokens},
            summary=f"{name}: {stopped} after {turns} turns",
        )
        # after the emit: a pause raised there must not lose an accepted finish (the rerun
        # continues from the saved state instead of starting over)
        if ask_user and not keep_state:
            ctx.clear_agent_state(name)


def run_agent_blocking(ctx: RunContext, *args: Any, **kwargs: Any) -> AgentResult[Any]:
    """``run_agent`` for sync steps (run in a worker thread); never call it from async code."""
    return ctx._blocking(run_agent(ctx, *args, **kwargs))
