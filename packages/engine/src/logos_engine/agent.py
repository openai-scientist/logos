"""A bounded tool-calling agent for steps whose next action depends on what they observe.

Use an agent only when the next action depends on observations from a real environment (search
results, files, a tool's output). Otherwise a plain call or a pipeline is simpler and cheaper.

The loop is bounded by turns and tokens. The model ends it with the terminal ``finish`` tool; code
checks that output and sends the problems back as the tool result so the model may retry. Limits
and errors never raise out of ``run_agent`` (R1): the result says why it stopped and the step
decides (fallback or gap). Only ``RunInterrupted`` (pause, cancel), a provider outage and a spent
stage budget propagate, so the runner can pause the run or end the stage.

The loop is a reducer over an append-only log (``host.agent_logs()``): every model call, tool
call and context decision is a record, and the state (messages, trace, counters) changes only by
applying records. A rerun folds the log and goes on where the last run stopped: no finished model
call or tool call runs twice, and an accepted answer is returned without a model call. The same
log is the agent's transcript and the input of trajectory evals (``logos_eval.trajectory``).

``run_call`` is the same loop with no tools: one structured answer, checked by code and repaired
at most ``repairs`` times. A step makes every model call through one of the two, so plain calls
get the same log, budget, replay after a pause and metrics as agents.
"""

from __future__ import annotations

import asyncio
import contextvars
import hashlib
import inspect
import json
import threading
import time
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal, Protocol

from pydantic import BaseModel, TypeAdapter, ValidationError

from . import loop_rules as rules
from .budget import BudgetExhausted, StageCapReached, TokenBudget
from .context import AskLimitReached, AskOption, RunInterrupted
from .host import AgentLogStore, MemoryLogStore
from .provider import ProviderUnavailable
from .redact import scrub
from .spec import SpecError

if TYPE_CHECKING:
    from .context import RunContext

FINISH_TOOL = "finish"
ASK_USER_TOOL = "ask_user"
RECALL_TOOL = "recall"
ASK_USER_PROMPT = (
    "Ask only when you cannot settle it from your inputs, or when you are not sure your choice "
    "is right. Never ask what the inputs already answer."
)
DEFAULT_MAX_TOKENS = 8192  # charged for a call whose provider reports no usage and sets no cap
LOG_VERSION = 2
NO_PROGRESS_STREAK = 3  # identical rejections, or turns of only repeated calls, before stopping
_SUMMARY_CHARS = 200
_PLAIN_TEXT = (
    "Plain-text replies are discarded. Use the tools, or call {tool} with your final answer."
)
_CUT = (
    "your reply was cut at the output limit (max_tokens), so the arguments are incomplete; "
    "send a shorter call"
)
_UNKNOWN_OUTCOME = (
    "outcome unknown: the run stopped during this call; check the state before you call it again"
)
Stopped = Literal["finished", "turns", "tokens", "error", "rejected", "no_progress"]
Resume = Literal["auto", "finished", "never"]
_SUSPENDING = (RunInterrupted, ProviderUnavailable, BudgetExhausted, StageCapReached)
_REQUEST_OPTIONS = ("response_format", "temperature", "max_tokens")  # they change the request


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
    #: The provider's ``finish_reason`` (``"length"``: the reply was cut at ``max_tokens``).
    finish_reason: str | None = None
    #: Every try of the call, settled (``llm.settle_attempts``). A client called with
    #: ``metered=False`` charges none of them: the caller does (``charge``).
    attempts: tuple[dict[str, Any], ...] = ()


class ToolCallingLLM(Protocol):
    """What ``ctx.llm_tools(role)`` needs from the engine's client. ``messages`` and ``tools``
    use the OpenAI chat shape. A client that takes ``metered`` must not charge a call made with
    ``metered=False``: the loop charges ``Reply.attempts`` (or ``Reply.usage``). An optional
    ``reply_cap``, ``cfg.max_tokens`` or ``max_tokens`` is what a call is charged when the reply
    reports nothing."""

    def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> Reply | Awaitable[Reply]: ...


# -- tools, trace, limits ---------------------------------------------------------------------


@dataclass(frozen=True)
class Tool[A: BaseModel]:
    """``run(ctx, args)`` returns a JSON-able value; sync functions run in a worker thread. To
    record what the agent observed, call ``observe(key, ids)`` inside ``run``: the trace is
    restored from the log on resume, other tool state is not."""

    name: str
    description: str
    args: type[A] | type[dict]
    run: Callable[[RunContext, Any], Awaitable[Any] | Any]
    #: A raw JSON schema sent instead of ``args``' own; ``run`` then gets the parsed ``dict``.
    parameters: dict[str, Any] | None = None
    #: False: an identical repeat runs again (its result depends on what was read since).
    memo: bool = True
    #: True: the tool changes what other tools return, so earlier calls may run again; a call
    #: cut by a crash is not run again on resume (its outcome is unknown).
    mutates: bool = False
    #: True: context clearing never removes this tool's results.
    keep: bool = False


@dataclass(frozen=True)
class AgentLimits:
    max_turns: int = 12
    max_tokens: int = 150_000
    max_calls_per_turn: int = 8
    max_result_chars: int = 12_000
    #: Provider attempts of the whole task, retries included (None: only each call's own retry
    #: limit). A call is sent with no more attempts than are left.
    max_attempts: int | None = None


#: The name in the spec; ``logos_engine.Limits`` is the run's limits, so the root exports
#: ``AgentLimits``.
Limits = AgentLimits


@dataclass(frozen=True)
class ContextPolicy:
    """When the projected prompt passes ``clear_over`` tokens, results of tool calls older than
    the last ``keep_turns`` turns are replaced by a stored id, and the agent gets a ``recall``
    tool that returns a stored result from the log (no tool runs again). None: never clear."""

    clear_over: int | None = None
    keep_turns: int = 2


@dataclass(frozen=True)
class Call:
    turn: int
    tool: str
    args: dict[str, Any]
    result_summary: str
    ok: bool
    #: What the call recorded with ``observe``, in order: a ``restore`` hook rebuilds tool state
    #: from it.
    observed: dict[str, list[str]] = field(default_factory=dict)


@dataclass
class Trace:
    calls: list[Call] = field(default_factory=list)
    _seen: dict[str, set[str]] = field(default_factory=dict)
    #: The problems of each rejected answer, in order.
    rejections: list[list[str]] = field(default_factory=list)
    #: Set by the harness while a check runs: no turn or rejection is left after this answer.
    #: A check that is more lenient on the last try reads it, so it keeps no state of its own.
    final: bool = False

    def seen(self, key: str) -> set[str]:
        """Values that tools recorded under ``key`` with ``observe``."""
        return set(self._seen.get(key, ()))

    def _observe(self, key: str, values: Iterable[str]) -> None:
        self._seen.setdefault(key, set()).update(str(v) for v in values)

    def dump(self) -> dict[str, Any]:
        """The trace as JSON-able data."""
        return {
            "calls": [asdict(c) for c in self.calls],
            "seen": {k: sorted(v) for k, v in self._seen.items()},
            "rejections": [list(p) for p in self.rejections],
        }

    def restore(self, data: dict[str, Any]) -> None:
        self.calls = [Call(**c) for c in data["calls"]]
        self._seen = {k: set(v) for k, v in data["seen"].items()}
        self.rejections = [list(p) for p in data.get("rejections", [])]


class _Observed:
    """What one tool call records with ``observe``; it goes into the call's log record."""

    def __init__(self) -> None:
        self.values: dict[str, list[str]] = {}

    def _observe(self, key: str, values: Iterable[str]) -> None:
        seen = self.values.setdefault(key, [])
        seen.extend(str(v) for v in values if str(v) not in seen)


_current: contextvars.ContextVar[Trace | _Observed | None] = contextvars.ContextVar(
    "agent_trace", default=None
)


def observe(key: str, values: Iterable[str]) -> None:
    """Record, from inside ``Tool.run``, values the agent has now seen (e.g. paper ids). The
    running agent is found through a context variable, so sync tools in worker threads and async
    tools both work. Outside a running agent it does nothing."""
    target = _current.get()
    if target is not None:
        target._observe(key, values)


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
    #: The answer is the reply's text, read by this parser (e.g. ``json_object``), and no finish
    #: tool is sent: for a model asked to reply with JSON. Only for an agent with no tools.
    from_text: Callable[[str], dict[str, Any]] | None = None


@dataclass
class AgentResult[T: BaseModel]:
    output: T | None
    stopped: Stopped
    trace: Trace
    problems: list[str] = field(default_factory=list)  # why it did not finish, or last rejection
    reason: str = ""  # one readable line: why it stopped
    metrics: dict[str, Any] = field(default_factory=dict)
    #: The provider error of ``stopped="error"`` (live runs only): a caller re-raises it to keep
    #: its type, e.g. for its failure codes.
    error: BaseException | None = field(default=None, repr=False)


class AgentObserver:
    """Hooks for a caller that keeps its own journal. Override what you need; all are no-ops.
    They run for live work only: a resume does not call them again for logged work."""

    def before_call(self, turn: int, messages: list[dict[str, Any]]) -> None:
        pass

    def after_reply(self, turn: int, reply: Reply, llm: Any) -> None:
        pass

    def after_call_error(self, turn: int, exc: BaseException) -> None:
        """The model call of ``turn`` raised; ``exc.attempts`` holds its tries when known."""

    def after_tool(
        self, turn: int, call: ToolCall, args: dict[str, Any], result: Any, ok: bool
    ) -> None:
        pass

    def tool_result_text(self, call: ToolCall, result: Any) -> str | None:
        """The text sent back for this result; None keeps the default (JSON)."""
        return None


# -- the ask_user and recall tools ------------------------------------------------------------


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

_RECALL_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "id": {"type": "string", "description": "The stored id, for example r3.0."},
    },
    "required": ["id"],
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
        keep=True,
    )


def _recall_tool() -> Tool[Any]:
    # ``run`` is never called: the loop answers recall from its state.
    return Tool(
        RECALL_TOOL,
        "Read again a tool result that was removed from the context to save space; pass its "
        "stored id. Nothing runs again.",
        dict,
        lambda ctx, args: None,
        parameters=_RECALL_PARAMETERS,
        memo=False,
    )


# -- helpers ----------------------------------------------------------------------------------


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


def _dumps(value: Any) -> str:
    return json.dumps(value, default=str, ensure_ascii=False)


def _short(value: Any) -> str:
    text = value if isinstance(value, str) else _dumps(value)
    text = scrub(text)
    return text if len(text) <= _SUMMARY_CHARS else text[:_SUMMARY_CHARS] + "..."


def _errors(exc: ValidationError) -> list[str]:
    return [
        f"{'.'.join(map(str, e['loc'])) or 'arguments'}: {e['msg']}"
        for e in exc.errors(include_url=False, include_context=False, include_input=False)
    ]


def _no_constant(name: str) -> Any:
    raise ValueError(f"{name} is not valid JSON")


def _parse(arguments: str | dict[str, Any]) -> dict[str, Any]:
    args = (
        json.loads(arguments, parse_constant=_no_constant)
        if isinstance(arguments, str)
        else arguments
    )
    if not isinstance(args, dict):
        raise ValueError("tool arguments must be a JSON object")
    return args


def json_object(text: str) -> dict[str, Any]:
    """The JSON object a reply holds (a ``Finish.from_text`` parser): the whole text, else the
    text in a code fence, else the first object in it. Raises ``ValueError``."""
    body = text.strip()
    if body.startswith("```"):
        body = body.split("\n", 1)[1] if "\n" in body else ""
        body = body.rsplit("```", 1)[0].strip()
    decoder = json.JSONDecoder(parse_constant=_no_constant)
    try:
        found = decoder.decode(body)
    except ValueError:
        start = body.find("{")
        if start < 0:
            raise ValueError("the reply holds no JSON object") from None
        found, _ = decoder.raw_decode(body, start)
    if not isinstance(found, dict):
        raise ValueError("the reply is not a JSON object")
    return found


def _rejected_text(problems: list[str]) -> str:
    """What a model that answers in text is told when its answer is rejected."""
    return (
        "Your previous reply was rejected for these reasons:\n- "
        + "\n- ".join(problems[:12])
        + "\nReply again with the corrected JSON object only."
    )


def _accepts(fn: Any, keyword: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return keyword in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


async def _complete(
    llm: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    *,
    on_abandoned: Callable[[Reply | BaseException], Any] | None = None,
    **kwargs: Any,
) -> Reply:
    """One model call. A sync client runs in a worker thread, which a cancelled caller cannot
    stop: the provider still bills it, so ``on_abandoned`` gets its outcome (reply or error)
    when the caller is gone, whichever side finishes last."""
    if inspect.iscoroutinefunction(llm.complete):
        return await llm.complete(messages, tools, **kwargs)
    lock = threading.Lock()
    state: dict[str, Any] = {}

    def run() -> Any:
        try:
            outcome: Any = llm.complete(messages, tools, **kwargs)
        except BaseException as exc:
            outcome = exc
        with lock:
            state["outcome"] = outcome
            abandoned = state.get("abandoned", False)
        if abandoned and on_abandoned is not None:
            on_abandoned(outcome)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    try:
        reply = await asyncio.to_thread(run)
    except asyncio.CancelledError:
        with lock:
            state["abandoned"] = True
            outcome = state.get("outcome")
        if outcome is not None and on_abandoned is not None:  # it ended as the caller left
            on_abandoned(outcome)
        raise
    return await reply if inspect.isawaitable(reply) else reply


async def _run_tool(ctx: Any, tool: Tool[Any], args: dict[str, Any]) -> Any:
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


def _dump_output(output: Any) -> Any:
    """An accepted output as JSON; a replay validates it again with the finish schema."""
    return TypeAdapter(type(output)).dump_python(output, mode="json")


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


def _emit_quietly(
    host: Any, activity_type: str, payload: dict[str, Any], summary: str
) -> RunInterrupted | None:
    """An activity that never raises. A host that can, records it without its checkpoint
    (``emit(check=False)``); an interrupt another host raises is returned, not lost: the
    caller raises it at its next safe point (the run's control still holds it anyway)."""
    try:
        if _accepts(host.emit, "check"):
            host.emit(activity_type, payload, summary, check=False)
        else:
            host.emit(activity_type, payload, summary)
    except RunInterrupted as exc:
        return exc
    return None


def charge(
    host: Any,
    role: str,
    outcome: Reply | BaseException,
    budget: TokenBudget,
    *,
    agent: str,
    llm: Any,
) -> int:
    """Charge one model call to ``host.usage`` and ``budget`` (and its ancestors); return the
    tokens. ``outcome`` is the reply, or the error the call raised.

    The call's attempts (``Reply.attempts``/``exc.attempts``) are charged one by one: reported
    usage as reported, an unreported attempt at its bound (``usage.assume``). A reply without
    attempts (a scripted client) is charged from ``Reply.usage``, or at the call's reply cap when
    it reports nothing, with an ``agent.usage_assumed`` activity."""
    attempts = getattr(outcome, "attempts", None) or ()
    usage = host.usage
    total = 0
    if attempts:
        for attempt in attempts:
            tokens = int(attempt.get("tokens") or 0)
            bound = attempt.get("usage_bound")
            if bound is None:
                usage.add(
                    role,
                    attempt.get("tokens_in") or 0,
                    attempt.get("tokens_out") or 0,
                    attempt.get("tokens_cached") or 0,
                    to=budget,
                )
            elif _accepts(getattr(usage, "assume", None), "to"):
                usage.assume(role, tokens, bound, to=budget)
            else:
                usage.add(role, tokens, 0, to=budget)
            total += tokens
        return total
    if not isinstance(outcome, Reply):
        return 0
    if outcome.usage is not None:
        usage.add(
            role,
            outcome.usage.input_tokens,
            outcome.usage.output_tokens,
            outcome.usage.cached_tokens or 0,
            to=budget,
        )
        return outcome.usage.input_tokens + outcome.usage.output_tokens
    cap = _cap(llm)
    usage.add(role, 0, cap, to=budget)
    _emit_quietly(
        host,
        f"{host.engine_key}.agent.usage_assumed",
        {"agent": agent, "tokens": cap},
        f"The provider reported no usage; {cap} tokens were charged.",
    )
    return cap


def request_digest(
    messages: list[dict[str, Any]], tools: list[dict[str, Any]], tool_choice: Any = None
) -> str:
    """The identity of one request: what the model was sent. A replay compares it turn by turn."""
    body = {"messages": messages, "tools": tools, "tool_choice": tool_choice}
    text = json.dumps(body, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def inputs_digest(
    *,
    system: str,
    task: str,
    role: str,
    tools: list[dict[str, Any]],
    finish_name: str,
    limits: AgentLimits,
    context: ContextPolicy,
    request: dict[str, Any] | None = None,
    text_answer: bool = False,
) -> str:
    """What makes two runs the same task: a log is resumed only for the same digest.
    ``request`` holds the call options that change what the model is sent."""
    body: dict[str, Any] = {
        "system": system,
        "task": task,
        "role": role,
        "tools": tools,
        "finish": finish_name,
        "max_calls_per_turn": limits.max_calls_per_turn,
        "max_result_chars": limits.max_result_chars,
        "context": asdict(context),
    }
    if request:
        body["request"] = request
    if text_answer:
        body["answer"] = "text"
    text = json.dumps(body, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def _call_record(call: ToolCall) -> dict[str, str]:
    arguments = call.arguments if isinstance(call.arguments, str) else _dumps(call.arguments)
    return {"id": call.id, "name": call.name, "arguments": arguments}


def _reply_of(record: dict[str, Any]) -> Reply:
    """The reply a ``chat`` record holds (tool arguments as text)."""
    reply = record["reply"]
    usage = record.get("usage") or {}
    return Reply(
        content=reply.get("content") or "",
        tool_calls=tuple(ToolCall(c["id"], c["name"], c["arguments"]) for c in reply["tool_calls"]),
        usage=Usage(usage["prompt"], usage["completion"], usage.get("cached"))
        if usage.get("prompt") is not None and usage.get("completion") is not None
        else None,
        finish_reason=reply.get("finish_reason"),
    )


def _assistant(reply: Reply) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": reply.content}
    if reply.tool_calls:
        message["tool_calls"] = [
            {
                "id": c.id,
                "type": "function",
                "function": {"name": c.name, "arguments": c.arguments},
            }
            for c in reply.tool_calls
        ]
    return message


def _ref(turn: int, index: int) -> str:
    return f"r{turn}.{index}"


def _turn_of(ref: str) -> int:
    return int(ref[1:].split(".")[0])


def _stored(ref: str, tool: str, chars: int) -> str:
    return _dumps(
        {
            "stored": ref,
            "tool": tool,
            "chars": chars,
            "note": f"removed from context to save space; call {RECALL_TOOL} with this id to "
            "read it again",
        }
    )


def _now() -> str:
    return datetime.now(UTC).isoformat()


# -- the state the log folds into -------------------------------------------------------------


@dataclass
class _Turn:
    """The open turn: the calls the loop runs and how far it got."""

    number: int
    reply: Reply
    calls: list[ToolCall]
    over: bool
    projected: int | None = None  # the prompt size the loop projected for this call
    done: int = 0  # calls with a record
    ran: int = 0  # tool calls other than the terminal one
    repeats: int = 0  # of those, answered by the memo
    result_chars: int = 0


@dataclass
class _State:
    messages: list[dict[str, Any]]
    trace: Trace = field(default_factory=Trace)
    turn: int = 0
    tokens: int = 0  # charged to the agent, failed calls too
    attempts: int = 0  # provider attempts, failed calls too
    rejections: int = 0
    same_rejections: int = 0
    last_problems: list[str] = field(default_factory=list)
    repeat_streak: int = 0
    asks: int | None = None  # the host's ask count after the last logged ask
    accepted: Any = None  # the accepted output as logged (JSON); None until one is accepted
    open: _Turn | None = None
    memo: dict[str, str] = field(default_factory=dict)  # call key -> result ref
    results: dict[str, tuple[str, str, int]] = field(
        default_factory=dict
    )  # ref -> tool, text, chars
    at: dict[str, int] = field(default_factory=dict)  # ref -> message index
    cleared: list[str] = field(default_factory=list)
    begun: set[tuple[int, int]] = field(default_factory=set)  # mutating calls started
    last_prompt: tuple[int, int] | None = None  # (prompt tokens, prompt chars) of the last call
    metrics: dict[str, int] = field(
        default_factory=lambda: {
            "tool_calls": 0,
            "tool_errors": 0,
            "memo_hits": 0,
            "recalls": 0,
            "cleared": 0,
            "truncated_replies": 0,
            "cached_tokens": 0,
            "failed_calls": 0,
        }
    )


class _Fold:
    """Applies records to a ``_State``: the only way the state changes, live or on resume."""

    def __init__(self, state: _State, finish_name: str, text_answer: bool = False):
        self.s = state
        self.finish_name = finish_name
        self.text_answer = text_answer  # the reply's text is the answer (``Finish.from_text``)

    def apply(self, record: dict[str, Any]) -> None:
        handler = getattr(self, "_" + record["op"], None)
        if handler is not None:
            handler(record)

    def close_turn(self) -> None:
        turn = self.s.open
        if turn is None:
            return
        only_repeats = turn.ran > 0 and turn.repeats == turn.ran
        self.s.repeat_streak = self.s.repeat_streak + 1 if only_repeats else 0
        self.s.open = None

    def _chat(self, record: dict[str, Any]) -> None:
        self.close_turn()
        s = self.s
        reply = _reply_of(record)
        if record.get("final_turn"):
            s.messages.append(rules.final_notice(self.finish_name))
        s.messages.append(_assistant(reply))
        s.turn = record["turn"]
        s.attempts += record.get("attempts", 1)
        s.tokens += record.get("charged", 0)
        usage = record.get("usage") or {}
        if usage.get("prompt") is not None:
            s.last_prompt = (usage["prompt"], record["prompt_chars"])
        s.metrics["cached_tokens"] += usage.get("cached") or 0
        if reply.finish_reason == "length":
            s.metrics["truncated_replies"] += 1
        over = bool(record.get("over"))
        calls = [c for c in reply.tool_calls if not over or c.name == self.finish_name]
        if self.text_answer:
            calls = [ToolCall(f"answer-{record['turn']}", self.finish_name, reply.content)]
        s.open = _Turn(record["turn"], reply, calls, over, record.get("projected_prompt"))
        if not calls and not over:
            s.messages.append(
                {"role": "user", "content": _PLAIN_TEXT.format(tool=self.finish_name)}
            )

    def _call_failed(self, record: dict[str, Any]) -> None:
        self.s.tokens += record.get("charged", 0)
        self.s.attempts += record.get("attempts", 0)
        self.s.metrics["failed_calls"] += 1

    def _tool_begin(self, record: dict[str, Any]) -> None:
        self.s.begun.add((record["turn"], record["index"]))

    def _tool(self, record: dict[str, Any]) -> None:
        s = self.s
        turn = s.open
        assert turn is not None and turn.number == record["turn"], "a tool record needs its turn"
        name, ok, ref = record["tool"], record["ok"], _ref(record["turn"], record["index"])
        args = record.get("args") or {}
        observed = dict(record.get("observed") or {})
        s.trace.calls.append(
            Call(record["turn"], name, args, record.get("summary", ""), ok, observed)
        )
        for key, values in observed.items():
            s.trace._observe(key, values)
        turn.done = record["index"] + 1
        turn.result_chars += record.get("chars", 0)
        if name == self.finish_name:
            if record.get("accepted"):
                s.accepted = record.get("output")
                return  # an accepted answer ends the agent: no tool message
            problems = list(record.get("problems") or [])
            s.rejections += 1
            s.same_rejections = s.same_rejections + 1 if problems == s.last_problems else 1
            s.last_problems = problems
            s.trace.rejections.append(problems)
            if self.text_answer:  # no tool call to answer: the problems go back as a user turn
                s.messages.append({"role": "user", "content": record["content"]})
                return
        else:
            turn.ran += 1
            s.metrics["tool_calls"] += 1
            if not ok:
                s.metrics["tool_errors"] += 1
            if record.get("memo_of"):
                turn.repeats += 1
                s.metrics["memo_hits"] += 1
            if name == RECALL_TOOL:
                s.metrics["recalls"] += 1
            if "asks_used" in record:
                s.asks = record["asks_used"]
            if record.get("memo_reset"):
                s.memo.clear()
            if record.get("memo_key"):
                s.memo.setdefault(record["memo_key"], ref)
        content = record["content"]
        s.messages.append({"role": "tool", "tool_call_id": record["call_id"], "content": content})
        s.at[ref] = len(s.messages) - 1
        s.results[ref] = (name, content, len(content))

    def _clear(self, record: dict[str, Any]) -> None:
        s = self.s
        for ref in record["ids"]:
            tool, _, chars = s.results[ref]
            s.messages[s.at[ref]] = {**s.messages[s.at[ref]], "content": _stored(ref, tool, chars)}
            s.cleared.append(ref)
            s.metrics["cleared"] += 1


# -- the loop ---------------------------------------------------------------------------------


class _Agent[T: BaseModel]:
    """One ``run_agent`` call: the state, the log and the live steps."""

    def __init__(
        self,
        host: Any,
        name: str,
        *,
        role: str,
        system: str,
        task: str,
        tools: list[Tool[Any]],
        finish: Finish[T],
        limits: AgentLimits,
        finish_name: str,
        max_rejections: int | None,
        observer: AgentObserver,
        ask_user: bool,
        context: ContextPolicy,
        resume: Resume,
        key: str | None,
        llm: Any,
        call_options: dict[str, Any] | None,
        restore: Callable[[Trace], None] | None,
        kind: Literal["agent", "call"] = "agent",
    ):
        self.host, self.name, self.role, self.kind = host, name, role, kind
        self.finish, self.limits, self.finish_name = finish, limits, finish_name
        self.max_rejections, self.watch, self.ask_user = max_rejections, observer, ask_user
        self.context, self.resume_mode = context, resume
        self.text_answer = finish.from_text is not None
        if self.text_answer and (tools or ask_user or context.clear_over is not None):
            raise SpecError(f"agent {name}: an answer read from the reply's text takes no tools")
        if ask_user:
            tools = [*tools, _ask_tool()]
            system = system + "\n\n" + ASK_USER_PROMPT
        if context.clear_over is not None:
            tools = [*tools, _recall_tool()]
        self.by_name = {t.name: t for t in tools}
        if finish_name in self.by_name or len(self.by_name) != len(tools):
            raise SpecError(f"agent {name}: tool names must be unique and not {finish_name!r}")
        self.llm = llm if llm is not None else host.llm_tools(role)  # SpecError: no tool calls
        self.tools = [_schema(t.name, t.description, t.args, t.parameters) for t in tools]
        if not self.text_answer:
            answer = finish.parameters or finish.schema.model_json_schema()
            if not answer.get("properties"):  # a provider may then send {} for the answer
                raise SpecError(f"agent {name}: the {finish_name} schema needs 'properties'")
            self.tools.append(
                _schema(
                    finish_name,
                    "End the task with your final answer. Problems with it are returned; fix and "
                    f"call {finish_name} again.",
                    finish.schema,
                    finish.parameters,
                )
            )
        self.system, self.task = system, task
        options = dict(call_options or {})
        if _accepts(self.llm.complete, "metered"):
            options["metered"] = False
        self.options = {k: v for k, v in options.items() if _accepts(self.llm.complete, k)}
        self.digest = inputs_digest(
            system=system,
            task=task,
            role=role,
            tools=self.tools,
            finish_name=finish_name,
            limits=limits,
            context=context,
            request={k: self.options[k] for k in _REQUEST_OPTIONS if k in self.options},
            text_answer=self.text_answer,
        )
        # A second call with the same key in one step run gets its own log: a rerun of the step
        # makes its calls in the same order, so each finds its own log again.
        claim = getattr(host, "claim_key", None)
        base = key or f"{name}-{self.digest[:12]}"
        self.key = claim(base) if callable(claim) else base
        logs = host.agent_logs() if callable(getattr(host, "agent_logs", None)) else None
        self.logs: AgentLogStore = logs if logs is not None else MemoryLogStore()
        sent_cap = self.options.get("max_tokens")
        self.reply_cap = sent_cap if isinstance(sent_cap, int) else _cap(self.llm)
        self.can_choose = _accepts(self.llm.complete, "tool_choice")
        self.restore = restore
        self.state = _State(messages=self._opening())
        self.fold = _Fold(self.state, finish_name, self.text_answer)
        self.error: BaseException | None = None  # the provider error that ended the run
        self.deferred: RunInterrupted | None = None
        self.output: T | None = None  # the answer accepted live
        self.resumed = self.replayed = False
        self.started = time.monotonic()
        self.stopped: Stopped = "turns"
        self.reason = ""

    # -- the log ------------------------------------------------------------------------------

    def _opening(self) -> list[dict[str, Any]]:
        user = {"role": "user", "content": self.task}
        return [{"role": "system", "content": self.system}, user] if self.system else [user]

    def _write(self, record: dict[str, Any], *, apply: bool = True) -> None:
        self.logs.append(self.key, record)
        if apply:
            self.fold.apply(record)

    def _segment(self) -> list[dict[str, Any]] | None:
        """The records of the last run of this key with the same inputs, else None."""
        records = self.logs.read(self.key)
        starts = [i for i, r in enumerate(records) if r.get("op") == "invoke_agent"]
        if not starts:
            return None
        first = records[starts[-1]]
        if first.get("v") != LOG_VERSION or first.get("inputs_sha") != self.digest:
            return None  # other inputs, or a log this code cannot read: start over
        return records[starts[-1] :]

    def _restore(self) -> str:
        """Fold the last run into the state. Returns how to go on: ``fresh``, ``replay`` (an
        accepted answer is logged), ``stopped`` (the run ended at a limit that is still the same:
        the same inputs end the same way, with no new spending) or ``continue``."""
        segment = None if self.resume_mode == "never" else self._segment()
        if segment is None:
            return "fresh"
        end = segment[-1]
        if end["op"] == "abort" or (end["op"] == "done" and end.get("stopped") == "error"):
            return "fresh"  # a bug or a failed model call: try again
        if self.resume_mode == "finished" and end["op"] != "done":
            return "fresh"
        for record in segment[1:]:
            self.fold.apply(record)
        if self.ask_user:
            asked = self.state.asks
            self.host.asks_used = segment[0].get("asks_used", 0) if asked is None else asked
        if self.state.accepted is not None:
            return "replay"
        limits = [r["limits"] for r in segment if r["op"] in ("invoke_agent", "resume")]
        if end["op"] == "done" and limits[-1] == asdict(self.limits):
            self.stopped, self.reason = end["stopped"], end.get("reason", "")
            return "stopped"
        return "continue"  # a suspended run, or a stopped one given new limits

    def _invoke_record(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "op": "invoke_agent",
            "v": LOG_VERSION,
            "agent": self.name,
            "kind": self.kind,
            "key": self.key,
            "role": self.role,
            "inputs_sha": self.digest,
            "system": self.system,
            "task": self.task,
            "tools": [t["function"]["name"] for t in self.tools],
            "finish_name": self.finish_name,
            "limits": asdict(self.limits),
            "context": asdict(self.context),
            "at": _now(),
        }
        if self.ask_user:
            record["asks_used"] = getattr(self.host, "asks_used", 0)
        return record

    # -- safe points --------------------------------------------------------------------------

    def _note(self, kind: str, payload: dict[str, Any], summary: str) -> None:
        """An activity of this agent; a pause raised by it waits for the next safe point. A plain
        call emits none: its log holds the same."""
        if self.kind == "call":
            return
        found = _emit_quietly(self.host, f"{self.host.engine_key}.{kind}", payload, summary)
        self.deferred = self.deferred or found

    def _safe_point(self) -> None:
        if self.deferred is not None:
            raise self.deferred
        self.host.checkpoint()

    # -- one model call -----------------------------------------------------------------------

    def _projected(self, messages: list[dict[str, Any]]) -> int:
        chars = len(_dumps(messages))
        if self.state.last_prompt is None:
            return chars // 4
        tokens, at_chars = self.state.last_prompt
        return max(0, tokens + (chars - at_chars) // 4)

    def _clear_context(self, turn: int) -> None:
        policy = self.context
        if policy.clear_over is None or self._projected(self.state.messages) <= policy.clear_over:
            return
        s = self.state
        keep_from = turn - policy.keep_turns
        ids = [
            ref
            for ref, (tool, _, _) in s.results.items()
            if ref not in s.cleared and _turn_of(ref) < keep_from and not self._keeps(tool)
        ]
        if ids:
            self._write({"op": "clear", "turn": turn, "ids": ids})

    def _keeps(self, tool: str) -> bool:
        """Results that context clearing never removes: the terminal tool's and ``keep`` tools'."""
        found = self.by_name.get(tool)
        return tool == self.finish_name or (found is not None and found.keep)

    async def _call_model(self, budget: TokenBudget) -> None:
        s = self.state
        turn = s.turn + 1
        self._clear_context(turn)
        send_tools = self.tools
        messages = s.messages
        choice: Any = None
        # With no tool but the answer there is nothing to stop using on a last turn.
        final = bool(self.by_name) and rules.needs_final_turn(
            used=0,
            messages=messages,
            reply_cap=self.reply_cap,
            budget=budget.remaining,
            turn=turn,
            max_turns=self.limits.max_turns,
            prompt=self._projected(messages),
        )
        if final:
            messages = [*messages, rules.final_notice(self.finish_name)]
            send_tools = [self.tools[-1]]
            if self.can_choose:
                choice = rules.forced_choice(self.finish_name)
        kwargs = dict(self.options)
        allowed = self.limits.max_attempts
        if allowed is not None and _accepts(self.llm.complete, "max_attempts"):
            own = kwargs.get("max_attempts", getattr(self.llm, "max_attempts", None))
            left = allowed - s.attempts
            kwargs["max_attempts"] = min(own, left) if isinstance(own, int) else left
        if choice is not None:
            kwargs["tool_choice"] = choice
        projected = self._projected(messages)
        self.watch.before_call(turn, messages)
        started = time.monotonic()
        try:
            reply = await _complete(
                self.llm,
                messages,
                send_tools,
                on_abandoned=lambda outcome: charge(
                    self.host, self.role, outcome, budget, agent=self.name, llm=self.llm
                ),
                **kwargs,
            )
        except (*_SUSPENDING, SpecError) as exc:
            self._charge_failure(turn, exc, budget)
            raise
        except Exception as exc:  # noqa: BLE001 - a provider failure ends the agent, not the run
            self._charge_failure(turn, exc, budget)
            self.stopped, self.reason = "error", scrub(f"model call failed: {exc}")
            self.error = exc
            raise _Stop from exc
        charged = charge(self.host, self.role, reply, budget, agent=self.name, llm=self.llm)
        usage = reply.usage
        self._write(
            {
                "op": "chat",
                "turn": turn,
                "final_turn": final,
                "request_sha": request_digest(messages, send_tools, choice),
                "prompt_chars": len(_dumps(messages)),
                "projected_prompt": projected,
                "reply": {
                    "content": reply.content,
                    "tool_calls": [_call_record(c) for c in reply.tool_calls],
                    "finish_reason": reply.finish_reason,
                },
                "usage": {
                    "prompt": usage.input_tokens if usage else None,
                    "completion": usage.output_tokens if usage else None,
                    "cached": usage.cached_tokens if usage else None,
                },
                "charged": charged,
                "over": budget.over,
                "attempts": len(reply.attempts) or 1,
                "latency_ms": round((time.monotonic() - started) * 1000),
            }
        )
        self.watch.after_reply(turn, reply, self.llm)  # after the record: a raise loses nothing

    def _charge_failure(self, turn: int, exc: BaseException, budget: TokenBudget) -> None:
        charged = charge(self.host, self.role, exc, budget, agent=self.name, llm=self.llm)
        self.watch.after_call_error(turn, exc)
        self._write(
            {
                "op": "call_failed",
                "turn": turn,
                "error": scrub(f"{type(exc).__name__}: {exc}"),
                "charged": charged,
                "attempts": len(getattr(exc, "attempts", None) or ()),
            }
        )

    # -- one tool call ------------------------------------------------------------------------

    async def _run_call(self, turn: _Turn, index: int, call: ToolCall) -> None:
        s = self.state
        ok = True
        args: dict[str, Any] = {}
        result: Any
        record: dict[str, Any] = {
            "op": "tool",
            "turn": turn.number,
            "index": index,
            "call_id": call.id,
            "tool": call.name,
        }
        observed = _Observed()
        started = time.monotonic()
        tool = self.by_name.get(call.name)
        if index >= self.limits.max_calls_per_turn:
            result, ok = (
                {"error": f"at most {self.limits.max_calls_per_turn} calls per turn"},
                False,
            )
        elif tool is not None and tool.mutates and (turn.number, index) in s.begun:
            result, ok = {"error": _UNKNOWN_OUTCOME}, False  # a crash cut it: never run it twice
        else:
            try:
                try:
                    if self.text_answer:
                        assert self.finish.from_text is not None
                        args = self.finish.from_text(str(call.arguments))
                    else:
                        args = _parse(call.arguments)
                except ValueError as exc:
                    if turn.reply.finish_reason == "length":
                        raise _CutReply(_CUT) from exc
                    raise
                if call.name == self.finish_name:
                    token = _current.set(observed)  # a check's observe goes into this record
                    s.trace.final = turn.number >= self.limits.max_turns or (
                        self.max_rejections is not None and s.rejections + 1 >= self.max_rejections
                    )
                    try:
                        output, result = await _finish(self.finish, args, s.trace)
                    finally:
                        _current.reset(token)
                        s.trace.final = False
                    self.output = output
                    record["accepted"] = output is not None
                    if output is not None:
                        record["output"] = _dump_output(output)
                    if output is None:
                        ok = False
                        record["problems"] = result["problems"]
                elif call.name == RECALL_TOOL and tool is not None:
                    stored = s.results.get(str(args.get("id", "")))
                    result = (
                        stored[1] if stored else {"error": f"no stored result {args.get('id')!r}"}
                    )
                elif tool is not None:
                    memo_key = rules.CallMemo._key(call.name, args) if tool.memo else None
                    earlier = s.memo.get(memo_key) if memo_key else None
                    if earlier is not None:
                        record["memo_of"] = earlier
                        result = (
                            _stored(earlier, call.name, s.results[earlier][2])
                            if earlier in s.cleared
                            else rules.CallMemo.pointer(_turn_of(earlier))
                        )
                    else:
                        if tool.mutates:
                            self._write({"op": "tool_begin", "turn": turn.number, "index": index})
                        token = _current.set(observed)
                        try:
                            result = await _run_tool(self.host, tool, args)
                        finally:
                            _current.reset(token)
                            if call.name == ASK_USER_TOOL:  # what a resume restores
                                record["asks_used"] = getattr(self.host, "asks_used", 0)
                        failed = isinstance(result, dict) and "error" in result
                        if tool.mutates:
                            record["memo_reset"] = True
                        elif memo_key and not failed:  # a retry of a failure runs again
                            record["memo_key"] = memo_key
                else:
                    result, ok = {"error": f"unknown tool {call.name!r}"}, False
            except RunInterrupted:
                raise
            except ValidationError as exc:
                result, ok = {"error": "; ".join(_errors(exc))}, False
            except _CutReply as exc:
                result, ok = {"error": str(exc)}, False
            except Exception as exc:  # noqa: BLE001 - a tool failure goes to the model
                result, ok = {"error": scrub(f"{type(exc).__name__}: {exc}")}, False
            if isinstance(result, dict) and "error" in result:
                ok = False
        if call.name == self.finish_name and not record.get("accepted"):
            # An answer that does not parse is a rejection with that problem.
            record["accepted"] = False
            record.setdefault("problems", [str(result.get("error", "no answer"))])
        if self.text_answer and call.name == self.finish_name and not record.get("accepted"):
            text = _rejected_text(record["problems"])
        else:
            text = self.watch.tool_result_text(call, result)
        if text is None:
            text = result if isinstance(result, str) else _dumps(result)
        record.update(
            args=args,
            ok=ok,
            summary=_short(result),
            observed=observed.values,
            chars=len(text),
            content=rules.cap_result(text, self.limits.max_result_chars),
            latency_ms=round((time.monotonic() - started) * 1000),
        )
        self._write(record)
        self._note(
            "agent.tool",
            {
                "agent": self.name,
                "turn": turn.number,
                "tool": call.name,
                "args": _short(args),
                "ok": ok,
            },
            f"{self.name}: {call.name}" + ("" if ok else " (failed)"),
        )
        self.watch.after_tool(turn.number, call, args, result, ok)

    async def _finish_turn(self) -> bool:
        """Run the open turn's calls that have no record yet; True when an answer was accepted."""
        turn = self.state.open
        assert turn is not None
        for index in range(turn.done, len(turn.calls)):
            if self.state.accepted is not None:
                break
            self._safe_point()
            await self._run_call(turn, index, turn.calls[index])
        usage = turn.reply.usage
        self._note(
            "agent.turn",
            {
                "agent": self.name,
                "turn": turn.number,
                "prompt_tokens": usage.input_tokens if usage else 0,
                "completion_tokens": usage.output_tokens if usage else 0,
                "cached_tokens": (usage.cached_tokens or 0) if usage else 0,
                "projected_prompt": turn.projected,
                "finish_reason": turn.reply.finish_reason,
                "tools": [c.name for c in turn.reply.tool_calls],
                "result_chars": turn.result_chars,
            },
            f"{self.name}: turn {turn.number}",
        )
        return self.state.accepted is not None

    def _stop_after_turn(self, budget: TokenBudget) -> bool:
        s = self.state
        over = s.open is not None and s.open.over
        self.fold.close_turn()
        if self.max_rejections is not None and s.rejections >= self.max_rejections:
            self.stopped = "rejected"
            self.reason = f"rejected {s.rejections} times: " + "; ".join(s.last_problems[:3])
            return True
        if s.same_rejections >= NO_PROGRESS_STREAK and self.kind != "call":
            # A call is bounded by its repairs; its last, lenient try must still come.
            self.stopped = "no_progress"
            self.reason = (
                f"rejected {s.same_rejections} times with the same problems: "
                + "; ".join(s.last_problems[:3])
            )
            return True
        if s.repeat_streak >= NO_PROGRESS_STREAK:
            self.stopped = "no_progress"
            self.reason = f"{s.repeat_streak} turns in a row only repeated earlier calls"
            return True
        if over:
            self.stopped = "tokens"
            self.reason = f"token limit {budget.limit} reached"
            return True
        return False

    def _logged_output(self) -> T:
        """The logged accepted answer. Its check is not run again: a check may keep state or
        write events, and it accepted this answer when the answer was given."""
        return TypeAdapter(self.finish.schema).validate_python(self.state.accepted)

    # -- the run ------------------------------------------------------------------------------

    async def run(self) -> AgentResult[T]:
        how = self._restore()
        if how != "fresh" and self.restore is not None:
            self.restore(self.state.trace)
        if how == "replay":
            self.replayed = True
            self.stopped, self.reason = "finished", "accepted (replayed from the log)"
            return self._result(self._logged_output())
        if how == "stopped":
            self.replayed = True
            return self._result(None)
        if how == "fresh":
            self.state = _State(messages=self._opening())
            self.fold = _Fold(self.state, self.finish_name, self.text_answer)
            self._write(self._invoke_record(), apply=False)
        else:
            self.resumed = True
            pending = self.state.open
            self._write(
                {
                    "op": "resume",
                    "limits": asdict(self.limits),
                    "from_turn": self.state.turn,
                    "pending": None if pending is None else len(pending.calls) - pending.done,
                },
                apply=False,
            )
        budget = self.host.budget.child(self.name, self.limits.max_tokens, used=self.state.tokens)
        token = _current.set(self.state.trace)
        try:
            output = await self._loop(budget)
        except _Stop:
            output = None
        except _SUSPENDING as exc:
            self._write({"op": "suspend", "reason": type(exc).__name__}, apply=False)
            raise
        except BaseException as exc:
            if not isinstance(exc, Exception):  # cancelled or shut down: the work is resumable
                self._write({"op": "suspend", "reason": type(exc).__name__}, apply=False)
                raise
            self._write(
                {"op": "abort", "error": scrub(f"{type(exc).__name__}: {exc}")}, apply=False
            )
            self.stopped, self.reason = "error", scrub(f"{type(exc).__name__}: {exc}")
            self._done(None, log=False)  # the abort record ends the segment
            raise
        finally:
            _current.reset(token)
        return self._result(output)

    async def _loop(self, budget: TokenBudget) -> T | None:
        s = self.state
        if s.open is not None:  # a resumed turn: run its calls that have no record
            if await self._finish_turn():
                return await self._accepted_or_none()
            if self._stop_after_turn(budget):
                return None
        while True:
            self._safe_point()
            if s.turn >= self.limits.max_turns:
                self.stopped = "turns"
                self.reason = f"no accepted answer within {self.limits.max_turns} turns"
                return None
            allowed = self.limits.max_attempts
            if allowed is not None and s.attempts >= allowed:
                self.stopped = "turns"
                self.reason = f"{s.attempts} provider attempts used; the task allows {allowed}"
                return None
            if budget.exhausted:  # a resumed task that spent its cap makes no new call
                if budget.parent is not None:
                    budget.parent.ensure_open()  # the stage or run budget: pause or end the stage
                self.stopped = "tokens"
                self.reason = f"token limit {budget.limit} reached"
                return None
            await self._call_model(budget)
            if await self._finish_turn():
                return await self._accepted_or_none()
            if self._stop_after_turn(budget):
                return None

    async def _accepted_or_none(self) -> T | None:
        self.stopped, self.reason = "finished", "accepted"
        return self.output if self.output is not None else self._logged_output()

    def _metrics(self) -> dict[str, Any]:
        s = self.state
        return {
            **s.metrics,
            "rejections": s.rejections,
            "resumed": self.resumed,
            "replayed": self.replayed,
            "wall_ms": round((time.monotonic() - self.started) * 1000),
        }

    def _done(self, output: T | None, *, log: bool = True) -> None:
        s = self.state
        metrics = self._metrics()
        if log and not self.replayed:
            self._write(
                {
                    "op": "done",
                    "stopped": self.stopped,
                    "reason": self.reason,
                    "turns": s.turn,
                    "tokens": s.tokens,
                    "metrics": metrics,
                    "at": _now(),
                },
                apply=False,
            )
        self._note(
            "agent.done",
            {
                "agent": self.name,
                "stopped": self.stopped,
                "turns": s.turn,
                "tokens": s.tokens,
                "reason": self.reason,
                **metrics,
            },
            f"{self.name}: {self.stopped} after {s.turn} turns",
        )

    def _result(self, output: T | None) -> AgentResult[T]:
        if output is None and self.stopped == "finished":
            self.stopped = "error"
        self._done(output)
        if output is not None:
            problems: list[str] = []
        elif self.stopped == "error":
            problems = [self.reason]
        else:  # the last rejection says most; without one, the reason
            problems = list(self.state.last_problems) or [self.reason]
        return AgentResult(
            output,
            self.stopped,
            self.state.trace,
            problems,
            self.reason,
            self._metrics(),
            self.error,
        )


class _CutReply(ValueError):
    """Tool arguments that do not parse because the reply hit its output limit."""


class _Stop(Exception):
    """The agent ends without an answer; ``stopped`` and ``reason`` are set."""


async def run_agent[T: BaseModel](
    ctx: Any,
    name: str,
    *,
    role: Literal["stage", "review"] | str,
    system: str,
    task: str | dict[str, Any],
    tools: list[Tool[Any]],
    finish: Finish[T],
    limits: AgentLimits = AgentLimits(),  # noqa: B008 - frozen
    finish_name: str = FINISH_TOOL,
    max_rejections: int | None = None,
    observer: AgentObserver | None = None,
    ask_user: bool = False,
    context: ContextPolicy = ContextPolicy(),  # noqa: B008 - frozen
    resume: Resume = "auto",
    key: str | None = None,
    llm: Any = None,
    call_options: dict[str, Any] | None = None,
    restore: Callable[[Trace], None] | None = None,
) -> AgentResult[T]:
    """Run the loop. Never raises for limits or errors; see ``AgentResult.stopped`` and
    ``reason``. A pause, a provider outage and a spent stage budget propagate; the log keeps the
    work, so a rerun of the step continues it.

    ``ctx`` is the host (``RunContext``, or ``host.StandaloneHost``). ``finish_name`` names the
    terminal tool. The agent's token budget is a child of ``ctx.budget`` capped at
    ``limits.max_tokens`` that counts what the logged run already spent.
    ``limits.max_turns`` counts every turn of the task, resumed turns included. After
    ``max_rejections`` rejected finish calls the loop stops with ``stopped="rejected"``; three
    identical rejections in a row, or three turns of only repeated calls, stop it with
    ``"no_progress"``.

    ``resume``: ``"auto"`` continues a logged run of the same inputs, and returns a logged
    accepted answer, or the stop of a run that ended at a limit, without a model call;
    ``"finished"`` only returns logged ends; ``"never"`` always starts over. A run that failed
    (a model call error or a bug) starts over. ``restore(trace)`` runs before anything else when
    a log was folded: a tool set rebuilds its in-process state from ``Call.observed``. ``key``
    names the log (default: ``name`` plus a hash of the inputs). ``llm`` replaces
    ``ctx.llm_tools(role)``; ``call_options`` go with every call the client accepts them for.

    ``ask_user`` adds the tool that asks the researcher (``ctx.ask_async``); ``context`` sets when
    old tool results leave the prompt (``ContextPolicy``)."""
    agent = _Agent(
        ctx,
        name,
        role=role,
        system=system,
        task=task if isinstance(task, str) else _dumps(task),
        tools=tools,
        finish=finish,
        limits=limits,
        finish_name=finish_name,
        max_rejections=max_rejections,
        observer=observer or AgentObserver(),
        ask_user=ask_user,
        context=context,
        resume=resume,
        key=key,
        llm=llm,
        call_options=call_options,
        restore=restore,
    )
    return await agent.run()


async def run_call[T: BaseModel](
    ctx: Any,
    name: str,
    *,
    role: Literal["stage", "review"] | str,
    system: str,
    task: str | dict[str, Any],
    finish: Finish[T],
    repairs: int = 2,
    max_tokens: int = AgentLimits.max_tokens,
    max_attempts: int | None = None,
    finish_name: str = FINISH_TOOL,
    resume: Resume = "auto",
    key: str | None = None,
    llm: Any = None,
    call_options: dict[str, Any] | None = None,
) -> AgentResult[T]:
    """One structured answer: ``run_agent`` with no tools, so a plain call gets the same log,
    budget, replay and metrics as an agent.

    The model answers by calling ``finish_name``; with ``finish.from_text`` it answers in its
    reply's text instead (sent with a JSON response format, unless ``call_options`` sets
    ``response_format``). A rejected answer goes back to the model with its problems, at most
    ``repairs`` times; ``Trace.final`` tells a check that no try is left after this one (it may
    then accept a partly valid answer), and repeated identical problems do not cut the tries
    short. Returns like
    ``run_agent`` and raises what it raises; ``AgentResult.error`` holds a provider error.
    ``max_tokens`` caps the tokens of all tries, ``max_attempts`` the provider attempts.
    A call emits no progress activity: its log is its record (a reply without reported usage
    is still announced, as for an agent)."""
    options = dict(call_options or {})
    if finish.from_text is not None:
        options.setdefault("response_format", {"type": "json_object"})
    agent = _Agent(
        ctx,
        name,
        role=role,
        system=system,
        task=task if isinstance(task, str) else _dumps(task),
        tools=[],
        finish=finish,
        limits=AgentLimits(max_turns=repairs + 1, max_tokens=max_tokens, max_attempts=max_attempts),
        finish_name=finish_name,
        max_rejections=repairs + 1,
        observer=AgentObserver(),
        ask_user=False,
        context=ContextPolicy(),
        resume=resume,
        key=key,
        llm=llm,
        call_options=options,
        restore=None,
        kind="call",
    )
    return await agent.run()


def _blocking(ctx: Any, call: Awaitable[AgentResult[Any]]) -> AgentResult[Any]:
    """Run ``call`` from a sync step (a worker thread); never from async code. A host without a
    run's event loop (``StandaloneHost``) runs it with ``asyncio.run``."""
    blocking = getattr(ctx, "_blocking", None)
    return blocking(call) if blocking is not None else asyncio.run(call)  # type: ignore[arg-type]


def run_agent_blocking(ctx: Any, *args: Any, **kwargs: Any) -> AgentResult[Any]:
    """``run_agent`` for sync steps (run in a worker thread); never call it from async code."""
    return _blocking(ctx, run_agent(ctx, *args, **kwargs))


def run_call_blocking(ctx: Any, *args: Any, **kwargs: Any) -> AgentResult[Any]:
    """``run_call`` for sync steps (run in a worker thread); never call it from async code."""
    return _blocking(ctx, run_call(ctx, *args, **kwargs))
