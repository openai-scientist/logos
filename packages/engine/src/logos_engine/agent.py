"""A bounded tool-calling agent for steps whose next action depends on what they observe.

Use an agent only when the next action depends on observations from a real environment (search
results, files, a tool's output). Otherwise a plain call or a pipeline is simpler and cheaper.

The loop is bounded by turns and tokens. The model ends it with the terminal ``finish`` tool; code
checks that output and sends the problems back as the tool result so the model may retry. Limits
and errors never raise out of ``run_agent``: the result says why it stopped and the step
decides (fallback or gap). Only ``RunInterrupted`` (pause, cancel), a provider outage and a spent
stage budget propagate, so the runner can pause the run or end the stage.

The loop is a reducer over an append-only log (``host.agent_logs()``): every model call, tool
call and context decision is a record, and the state (messages, trace, counters) changes only by
applying records. A rerun folds the log and goes on where the last run stopped: no finished model
call or tool call runs twice, and an accepted answer is returned without a model call. The same
log is the agent's transcript.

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
import logging
import threading
import time
import traceback
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

import httpx
from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from . import loop_rules as rules
from .budget import BudgetExhausted, StageCapReached, TokenBudget
from .context import AskLimitReached, AskOption, RunInterrupted
from .framing import RULE as OUTSIDE_RULE
from .framing import frame, nonce_for
from .host import AgentLogStore, MemoryLogStore
from .language import language_rule
from .narrate import cause_of, narrate, turn_note
from .note import NOTE_TOOL, read_note
from .provider import ProviderError, ProviderUnavailable, ServiceUnavailable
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
LOG_VERSION = 2
NO_PROGRESS_STREAK = 3  # identical rejections, or turns of only repeated calls, before stopping
_SUMMARY_CHARS = 200
#: The most ids of one kind a compaction carries forward.
_SEEN_IDS = 200
#: The characters of an agent's words a turn event keeps.
_NOTE_CHARS = 2000
#: The answer to a reply in words: it stays in the conversation as the agent's note.
_PLAIN_TEXT = (
    "Your note is kept. Act on it with a tool, or call {tool} with your final answer when you "
    "are done."
)
_CUT = (
    "your reply was cut at the output limit (max_tokens), so the arguments are incomplete; "
    "send a shorter call"
)
_UNKNOWN_OUTCOME = (
    "outcome unknown: the run stopped during this call; check the state before you call it again"
)
Stopped = Literal["finished", "turns", "tokens", "error", "rejected", "no_progress", "time"]
#: The sentence kind of an agent's end, by how it stopped (``narrate``).
_DONE_KINDS = {
    "finished": "agent.done.finished",
    "turns": "agent.done.turns",
    "tokens": "agent.done.tokens",
    "time": "agent.done.time",
    "error": "agent.done.error",
    "rejected": "agent.done.rejected",
    "no_progress": "agent.done.rejected",
}
Resume = Literal["auto", "finished", "never"]
_SUSPENDING = (RunInterrupted, ProviderUnavailable, BudgetExhausted, StageCapReached)
_REQUEST_OPTIONS = (
    "response_format",
    "temperature",
    "max_tokens",
    "max_output_tokens",
    "reasoning_effort",
)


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
    #: True: an identical repeat runs again, and when its result is the very text the earlier
    #: one gave, the model is shown a pointer to that earlier reply instead of the text again.
    #: A result that differs is always shown whole.
    unchanged_pointer: bool = False
    #: True: the tool changes what other tools return, so earlier calls may run again; a call
    #: cut by a crash is not run again on resume (its outcome is unknown).
    mutates: bool = False
    #: True: the tool only reads and is safe to run beside another such call, so the calls of one
    #: turn that read run at once when the agent allows it (``run_agent(parallel_reads=True)``).
    read_only: bool = False


@dataclass(frozen=True)
class AgentLimits:
    #: None: no turn limit; the task ends by its tokens, its time, its attempts or for want of
    #: progress.
    max_turns: int | None = 12
    max_tokens: int = 150_000
    #: An optional operational limit; tokens, context and time already bound the default run.
    max_calls_per_turn: int | None = None
    #: None when the tool itself paginates its records, including batched reads.
    max_result_chars: int | None = 12_000
    #: Provider attempts of the whole task, retries included (None: only each call's own retry
    #: limit). A call is sent with no more attempts than are left.
    max_attempts: int | None = None


#: The name in the spec; ``logos_engine.Limits`` is the run's limits, so the root exports
#: ``AgentLimits``.
Limits = AgentLimits


@dataclass(frozen=True)
class Compaction:
    """When an agent's old turns are folded into a summary. The window is the model's context
    window in tokens; before a turn whose projected prompt passes ``threshold`` of it, every turn
    but the last ``keep_turns`` becomes one structured summary."""

    window_tokens: int
    threshold: float = 0.6
    keep_turns: int = 4

    def __post_init__(self) -> None:
        if self.window_tokens < 1 or not 0 < self.threshold <= 1 or self.keep_turns < 1:
            raise ValueError("a compaction needs a window, a threshold in (0, 1], keep_turns >= 1")


class _Result(BaseModel):
    what: str = Field(description="One result, with its figures as the turns state them.")
    ref: str = Field(
        default="",
        description="The id of the computation, call or object that produced it, copied exactly "
        "from the turns; empty when it has none.",
    )


class CompactSummary(BaseModel):
    """What the agent keeps of the turns that were folded away."""

    tried: list[str] = Field(description="What was tried, one line each, failures included.")
    results: list[_Result]
    assumptions: list[str]
    open_items: list[str] = Field(description="What is still to do.")
    questions_for_researcher: list[str]


_COMPACT_SYSTEM = (
    "You fold the earlier turns of a working session into a summary the same worker reads in "
    "their place. Keep what it needs to go on: what was tried and why it failed or worked, each "
    "result with the id it came from (copy ids exactly, never invent one), the assumptions it "
    "made, what is still open and any question for the researcher. Carry forward everything in "
    "previous_summary and notes that still holds. Write no figure that the turns do not state."
)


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
    #: What a lenient check left out of an answer it accepted, and why: the log of the call says it.
    dropped: list[str] = field(default_factory=list)
    #: The text of the agent's latest reply that had any, for a task that goes on from this one.
    last_words: str = ""

    def seen(self, key: str) -> set[str]:
        """Values that tools recorded under ``key`` with ``observe``."""
        return set(self._seen.get(key, ()))

    def _observe(self, key: str, values: Iterable[str]) -> None:
        self._seen.setdefault(key, set()).update(str(v) for v in values)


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
    #: The tokens the task charged, those of its compactions included.
    tokens: int = 0
    #: On the replay of a run that stopped at a limit: each answer its check rejected, with the
    #: problems it was given then. The check is not run again, so a caller that kept the best of
    #: the rejected answers live (it saw them in its check) finds the same one from these.
    rejected: list[tuple[T, list[str]]] = field(default_factory=list)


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


# -- the ask_user tool ------------------------------------------------------------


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


#: Why a tool call failed, as code reads it; the model never states it. ``refused`` is a tool or a
#: check that answered with an error, ``undetermined`` a call whose outcome is not known.
_EXTERNAL = (ServiceUnavailable, ProviderError, httpx.HTTPError)


def _error_text(result: Any, record: dict[str, Any]) -> Any:
    """What a failed call answered: its error, or the problems of a rejected answer."""
    if isinstance(result, dict) and "error" in result:
        return result["error"]
    return record.get("problems") or result


_LOG = logging.getLogger(__name__)


def _where(exc: Exception) -> str:
    """The code path of an exception: the file, line and function of its last four frames,
    innermost last. It holds no message and no source line, so no cell of the table is in it."""
    frames = traceback.extract_tb(exc.__traceback__)[-4:]
    return " > ".join(f"{Path(f.filename).name}:{f.lineno} {f.name}" for f in frames)


def _exception_failure(exc: Exception) -> tuple[str, str]:
    """The cause and the event text of an exception a tool raised. A library's message can quote a
    cell of the table, so an unexpected exception shows its class name alone; the agent log keeps
    the message."""
    if isinstance(exc, _EXTERNAL):
        return "external_source", _short(f"{type(exc).__name__}: {exc}")
    return "tool_exception", type(exc).__name__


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
    usage.add(role, 0, cap, to=budget, measured=False)
    _emit_quietly(
        host,
        f"{host.engine_key}.agent.usage_assumed",
        {"agent": agent, "tokens": cap},
        narrate(
            host,
            "usage.assumed",
            f"The provider reported no usage; {cap} tokens were charged.",
            tokens=cap,
        ),
    )
    return cap


def json_digest(value: Any) -> str:
    """SHA-256 of ``value`` as canonical JSON."""
    text = json.dumps(value, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def request_digest(
    messages: list[dict[str, Any]], tools: list[dict[str, Any]], tool_choice: Any = None
) -> str:
    """The identity of one request: what the model was sent. A replay compares it turn by turn."""
    return json_digest({"messages": messages, "tools": tools, "tool_choice": tool_choice})


def inputs_digest(
    *,
    system: str,
    task: str,
    role: str,
    tools: list[dict[str, Any]],
    finish_name: str,
    limits: AgentLimits,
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
    }
    if request:
        body["request"] = request
    if text_answer:
        body["answer"] = "text"
    return json_digest(body)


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


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _group_starts(messages: list[dict[str, Any]], base: int, finish_name: str) -> list[int]:
    """Where each turn's messages begin from ``base`` on: its assistant message, or the notice
    of a final turn just before it."""
    notice = rules.final_notice(finish_name)
    starts = []
    for i in range(base, len(messages)):
        if messages[i].get("role") != "assistant":
            continue
        starts.append(i - 1 if i - 1 >= base and messages[i - 1] == notice else i)
    return starts


def _summary_message(record: dict[str, Any]) -> dict[str, str]:
    """What stands in the conversation for the turns a ``compact`` record folded."""
    parts = [
        f"Turns 1 to {record['from_turn'] - 1} were folded into this summary to make room.",
        "Summary:\n" + _dumps(record["summary"]),
    ]
    if record.get("observed"):
        parts.append("Ids your tools reported in those turns:\n" + _dumps(record["observed"]))
    if record.get("notes"):
        parts.append("Your notes:\n" + _dumps(record["notes"]))
    return {"role": "user", "content": "\n\n".join(parts)}


def _folded(
    messages: list[dict[str, Any]], body: int, has_summary: bool, finish_name: str, record: dict
) -> list[dict[str, Any]]:
    """The messages after a ``compact`` record: the opening, the summary, the last ``keep``
    turns."""
    starts = _group_starts(messages, body + (1 if has_summary else 0), finish_name)
    return [*messages[:body], _summary_message(record), *messages[starts[-record["keep"]] :]]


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
    seen: dict[str, tuple[str, str]] = field(default_factory=dict)  # call key -> (digest, ref)
    begun: set[tuple[int, int]] = field(default_factory=set)  # mutating calls started
    last_prompt: tuple[int, int] | None = None  # (prompt tokens, prompt chars) of the last call
    body: int = -1  # the messages before the turns: the opening, set from ``messages``
    summary: dict[str, Any] | None = None  # the folded turns' summary, after a compaction
    compactions: int = 0
    compaction_failed: bool = False  # a summary failed: none is tried again in this run
    metrics: dict[str, int | None] = field(
        default_factory=lambda: {
            "tool_calls": 0,
            "tool_errors": 0,
            "memo_hits": 0,
            "truncated_replies": 0,
            "cached_tokens": None,  # None until a reply reports it: unknown is not zero
            "failed_calls": 0,
        }
    )

    def __post_init__(self) -> None:
        if self.body < 0:
            self.body = len(self.messages)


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
        if reply.content.strip():
            s.trace.last_words = reply.content.strip()
        if record.get("final_turn"):
            s.messages.append(rules.final_notice(self.finish_name))
        s.messages.append(_assistant(reply))
        s.turn = record["turn"]
        s.attempts += record.get("attempts", 1)
        s.tokens += record.get("charged", 0)
        usage = record.get("usage") or {}
        if usage.get("prompt") is not None:
            s.last_prompt = (usage["prompt"], record["prompt_chars"])
        if usage.get("cached") is not None:
            s.metrics["cached_tokens"] = (s.metrics["cached_tokens"] or 0) + usage["cached"]
        if reply.finish_reason == "length":
            s.metrics["truncated_replies"] += 1
        over = bool(record.get("over"))
        calls = [c for c in reply.tool_calls if not over or c.name == self.finish_name]
        if self.text_answer:
            calls = [ToolCall(f"answer-{record['turn']}", self.finish_name, reply.content)]
        s.open = _Turn(record["turn"], reply, calls, over, record.get("projected_prompt"))
        if not calls and not over:
            if reply.finish_reason == "length":
                self._reject([_CUT])
                s.messages.append({"role": "user", "content": _rejected_text([_CUT])})
            else:
                s.messages.append(
                    {"role": "user", "content": _PLAIN_TEXT.format(tool=self.finish_name)}
                )

    def _reject(self, problems: list[str]) -> None:
        s = self.s
        s.rejections += 1
        s.same_rejections = s.same_rejections + 1 if problems == s.last_problems else 1
        s.last_problems = problems
        s.trace.rejections.append(problems)

    def _compact(self, record: dict[str, Any]) -> None:
        self.close_turn()
        s = self.s
        s.messages = _folded(s.messages, s.body, s.summary is not None, self.finish_name, record)
        s.summary = record["summary"]
        s.compactions += 1
        s.tokens += record.get("charged", 0)
        # a pointer to a folded result would point at nothing
        s.memo = {k: ref for k, ref in s.memo.items() if _turn_of(ref) >= record["from_turn"]}
        s.seen = {k: v for k, v in s.seen.items() if _turn_of(v[1]) >= record["from_turn"]}

    def _compact_failed(self, record: dict[str, Any]) -> None:
        self.s.compaction_failed = True
        self.s.tokens += record.get("charged", 0)

    def _call_failed(self, record: dict[str, Any]) -> None:
        self.s.tokens += record.get("charged", 0)
        self.s.attempts += record.get("attempts", 0)
        self.s.metrics["failed_calls"] += 1

    def _tool_begin(self, record: dict[str, Any]) -> None:
        self.s.begun.add((record["turn"], record["index"]))

    def _tool_unbegin(self, record: dict[str, Any]) -> None:
        # the call stopped while it still waited for the researcher: it changed nothing, so a
        # resume runs it again and asks once more
        self.s.begun.discard((record["turn"], record["index"]))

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
            self._reject(problems)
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
            if "asks_used" in record:
                s.asks = record["asks_used"]
            if record.get("memo_reset"):
                s.memo.clear()
            if record.get("memo_key"):
                s.memo.setdefault(record["memo_key"], ref)
            if record.get("seen_key"):
                s.seen[record["seen_key"]] = (record["seen_digest"], ref)
        content = record["content"]
        s.messages.append({"role": "tool", "tool_call_id": record["call_id"], "content": content})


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
        resume: Resume,
        key: str | None,
        llm: Any,
        call_options: dict[str, Any] | None,
        restore: Callable[[Trace], None] | None,
        kind: Literal["agent", "call"] = "agent",
        frame_results: bool = False,
        time_limit_s: float | None = None,
        stage_token_end: int | None = None,
        clock: Callable[[], float] | None = None,
        parallel_reads: bool = False,
        compaction: Compaction | None = None,
    ):
        self.host, self.name, self.role, self.kind = host, name, role, kind
        self.compaction = compaction
        self.time_limit_s = time_limit_s
        self.stage_token_end = stage_token_end
        self.clock = clock or time.monotonic
        self.parallel_reads = parallel_reads
        #: Calls of the open turn that read, started at once: (turn, index) to their task.
        self._prefetched: dict[tuple[int, int], asyncio.Task[Any]] = {}
        # a tool result is data from outside the run: it reaches the model inside markers
        self.result_nonce = nonce_for(host, f"{name}.tool-result") if frame_results else None
        if frame_results and OUTSIDE_RULE not in system:
            system = f"{system}\n\n{OUTSIDE_RULE}"
        # the agent writes to the researcher in the language they read (``language``)
        if (rule := language_rule(host.language)) and rule not in system:
            system = f"{system}\n\n{rule}"
        self.finish, self.limits, self.finish_name = finish, limits, finish_name
        self.max_rejections, self.watch, self.ask_user = max_rejections, observer, ask_user
        self.resume_mode = resume
        self.text_answer = finish.from_text is not None
        if self.text_answer and (tools or ask_user):
            raise SpecError(f"agent {name}: an answer read from the reply's text takes no tools")
        if ask_user:
            tools = [*tools, _ask_tool()]
            system = system + "\n\n" + ASK_USER_PROMPT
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
        sent_cap = self.options.get("max_output_tokens", self.options.get("max_tokens"))
        self.reply_cap = sent_cap if isinstance(sent_cap, int) else _cap(self.llm)
        self.can_choose = _accepts(self.llm.complete, "tool_choice")
        self.restore = restore
        self.state = _State(messages=self._opening())
        self.fold = _Fold(self.state, finish_name, self.text_answer)
        self.error: BaseException | None = None  # the provider error that ended the run
        self.deferred: RunInterrupted | None = None
        self.output: T | None = None  # the answer accepted live
        self.resumed = self.replayed = False
        self.rejected: list[tuple[T, list[str]]] = []  # logged rejected answers, on a replay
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
            self.rejected = self._logged_rejections(segment)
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

    def _seen_before(self, from_turn: int) -> dict[str, list[str]]:
        """The ids tools reported (``observe``) in the turns before ``from_turn``."""
        seen: dict[str, list[str]] = {}
        for call in self.state.trace.calls:
            if call.turn < from_turn:
                for key, values in call.observed.items():
                    kept = seen.setdefault(key, [])
                    kept.extend(v for v in values if v not in kept)
        return {key: values[-_SEEN_IDS:] for key, values in seen.items()}

    async def _maybe_compact(self, budget: TokenBudget, turn: int) -> None:
        """Fold the old turns into a summary when the next prompt would pass the threshold."""
        c, s = self.compaction, self.state
        if c is None or not self.by_name or self.kind != "agent" or s.compaction_failed:
            return
        before = self._projected(s.messages)
        if before <= c.window_tokens * c.threshold:
            return
        has_summary = s.summary is not None
        starts = _group_starts(s.messages, s.body + (1 if has_summary else 0), self.finish_name)
        if len(starts) <= c.keep_turns:
            return
        from_turn = s.turn - c.keep_turns + 1
        notes = read_note(self.host) if NOTE_TOOL in self.by_name else {}
        source = _dumps(
            {
                "previous_summary": s.summary,
                "notes": notes,
                "turns": s.messages[s.body + (1 if has_summary else 0) : starts[-c.keep_turns]],
            }
        )

        def cited(out: CompactSummary, trace: Trace) -> list[str]:
            bad = [r.ref for r in out.results if r.ref and r.ref not in source]
            return [f"these ids are not in the turns: {', '.join(bad)}"] if bad else []

        result = await run_call(
            self.host,
            f"{self.name}-compact",
            role=self.role,
            system=_COMPACT_SYSTEM,
            task=source,
            finish=Finish(CompactSummary, cited),
            repairs=1,
            max_tokens=self.limits.max_tokens,
            key=f"{self.key}.compact{turn}",
            llm=self.llm,
        )
        if result.output is None:
            # the session goes on with the turns it has: a failed summary is no reason to lose
            # the work, and no further summary is tried in this run
            failure = {
                "op": "compact_failed",
                "turn": turn,
                "reason": scrub(f"compaction failed: {result.reason}"),
                "tokens_before": before,
                "charged": result.tokens,
            }
            self._write(failure)
            budget.charge(result.tokens, ancestors=False)
            self._note(
                "agent.compact_failed",
                {"agent": self.name, "turn": turn, "reason": failure["reason"]},
                f"{self.name}: earlier turns not folded",
            )
            return
        record = {
            "op": "compact",
            "turn": turn,
            "keep": c.keep_turns,
            "from_turn": from_turn,
            "summary": result.output.model_dump(mode="json"),
            "notes": notes,
            "observed": self._seen_before(from_turn),
            "tokens_before": before,
            "charged": result.tokens,
        }
        after = self._projected(_folded(s.messages, s.body, has_summary, self.finish_name, record))
        record["tokens_after"] = after
        self._write(record)
        budget.charge(result.tokens, ancestors=False)  # the call's own budget holds the parents
        self._note(
            "agent.compact",
            {
                "agent": self.name,
                "turn": turn,
                "tokens_before": before,
                "tokens_after": after,
                "folded_turns": from_turn - 1,
                "kept_turns": c.keep_turns,
            },
            narrate(self.host, "agent.compact", f"{self.name}: earlier turns folded", turn=turn),
        )

    def _tokens_left(self, budget: TokenBudget) -> int:
        if self.stage_token_end is None:
            return budget.remaining
        return min(budget.remaining, self.stage_token_end - self.host.budget.used)

    async def _call_model(self, budget: TokenBudget) -> None:
        s = self.state
        turn = s.turn + 1
        await self._maybe_compact(budget, turn)
        send_tools = self.tools
        messages = s.messages
        choice: Any = None
        # With no tool but the answer there is nothing to stop using on a last turn.
        final = bool(self.by_name) and rules.needs_final_turn(
            used=0,
            messages=messages,
            reply_cap=self.reply_cap,
            budget=self._tokens_left(budget),
            turn=turn,
            max_turns=self.limits.max_turns,
            prompt=self._projected(messages),
        )
        if final:
            messages = [*messages, rules.final_notice(self.finish_name)]
            send_tools = [self.tools[-1]]
            if self.can_choose:
                choice = rules.forced_choice(self.finish_name)
        elif self.by_name and self.can_choose:
            # the agent may reason in words before it acts; its notes stay in the conversation
            choice = rules.turn_choice(messages)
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
        self._model_ms = round((time.monotonic() - started) * 1000)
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
        cause, error, where = "", "", ""
        if self.limits.max_calls_per_turn is not None and index >= self.limits.max_calls_per_turn:
            result, ok = (
                {"error": f"at most {self.limits.max_calls_per_turn} calls per turn"},
                False,
            )
            cause = "refused"
        elif tool is not None and tool.mutates and (turn.number, index) in s.begun:
            result, ok = {"error": _UNKNOWN_OUTCOME}, False  # a crash cut it: never run it twice
            cause = "undetermined"
        else:
            try:
                if call.name == self.finish_name and turn.reply.finish_reason == "length":
                    raise _CutReply(_CUT)
                try:
                    if self.finish.from_text is not None:  # the text-answer mode
                        args = self.finish.from_text(str(call.arguments))
                    else:
                        args = _parse(call.arguments)
                except ValueError as exc:
                    if turn.reply.finish_reason == "length":
                        raise _CutReply(_CUT) from exc
                    cause = "invalid_arguments"
                    raise
                if call.name == self.finish_name:
                    token = _current.set(observed)  # a check's observe goes into this record
                    limit = self.limits.max_turns
                    s.trace.final = (limit is not None and turn.number >= limit) or (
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
                elif tool is not None:
                    memo_key = rules.CallMemo.key(call.name, args) if tool.memo else None
                    earlier = s.memo.get(memo_key) if memo_key else None
                    if earlier is not None:
                        record["memo_of"] = earlier
                        result = rules.CallMemo.pointer(_turn_of(earlier))
                    else:
                        if tool.mutates:
                            self._write({"op": "tool_begin", "turn": turn.number, "index": index})
                        token = _current.set(observed)
                        try:
                            started_read = self._prefetched.pop((turn.number, index), None)
                            if started_read is not None:
                                result, observed.values = await started_read
                            else:
                                result = await _run_tool(self.host, tool, args)
                        except RunInterrupted as exc:
                            if tool.mutates and getattr(exc, "before_effect", False):
                                self._write(
                                    {"op": "tool_unbegin", "turn": turn.number, "index": index}
                                )
                            raise
                        finally:
                            _current.reset(token)
                            if call.name == ASK_USER_TOOL:  # what a resume restores
                                record["asks_used"] = getattr(self.host, "asks_used", 0)
                        failed = isinstance(result, dict) and "error" in result
                        if tool.unchanged_pointer and not failed:
                            key = rules.CallMemo.key(call.name, args)
                            digest = hashlib.sha256(_dumps(result).encode()).hexdigest()
                            held = s.seen.get(key)
                            if held is not None and held[0] == digest:
                                result = rules.CallMemo.unchanged(_turn_of(held[1]))
                            else:
                                record["seen_key"], record["seen_digest"] = key, digest
                        if tool.mutates:
                            record["memo_reset"] = True
                        elif memo_key and not failed:  # a retry of a failure runs again
                            record["memo_key"] = memo_key
                else:
                    result, ok = {"error": f"unknown tool {call.name!r}"}, False
                    cause = "unknown_tool"
            except RunInterrupted:
                raise
            except ValidationError as exc:
                result, ok = {"error": "; ".join(_errors(exc))}, False
                cause = "invalid_arguments"
            except _CutReply as exc:
                result, ok = {"error": str(exc)}, False
                cause = "reply_cut"
            except Exception as exc:  # noqa: BLE001 - a tool failure goes to the model
                result, ok = {"error": scrub(f"{type(exc).__name__}: {exc}")}, False
                if not cause:
                    cause, error = _exception_failure(exc)
                if cause == "tool_exception":
                    where = _where(exc)
                    _LOG.error("tool %s raised %s at %s", call.name, type(exc).__name__, where)
            if isinstance(result, dict) and "error" in result:
                ok = False
                cause = cause or "refused"
        if call.name == self.finish_name and not record.get("accepted"):
            # An answer that does not parse is a rejection with that problem.
            record["accepted"] = False
            record.setdefault("problems", [str(result.get("error", "no answer"))])
            cause = cause or "refused"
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
            content=self._shown(
                call,
                ok,
                text
                if self.limits.max_result_chars is None
                else rules.cap_result(text, self.limits.max_result_chars),
            ),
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
                "ms": record["latency_ms"],
                # a tool that checks hard rules says what it found: "accepted" or the rules broken
                **(
                    {"check": result["check"]}
                    if isinstance(result, dict) and isinstance(result.get("check"), str)
                    else {}
                ),
                **(
                    {
                        "cause": cause or "undetermined",
                        "error": error or _short(_error_text(result, record)),
                        # the code path of an unexpected exception: files, lines and functions,
                        # never its message
                        **({"where": scrub(where)} if where else {}),
                    }
                    if not ok
                    else {}
                ),
            },
            # a stage words what each of its tools did ("agent.tool.<tool>"); a tool it does not
            # word reads as the plain sentence of any finished action
            narrate(
                self.host,
                f"agent.tool.{call.name}",
                narrate(self.host, "agent.tool", f"{self.name}: {call.name}"),
            )
            if ok
            else narrate(
                self.host,
                "agent.tool.failed",
                f"{self.name}: {call.name} (failed)",
                cause=cause_of(self.host, cause or "undetermined"),
            ),
        )
        self.watch.after_tool(turn.number, call, args, result, ok)

    def _shown(self, call: ToolCall, ok: bool, text: str) -> str:
        """A tool result as the model reads it: inside the markers when the run frames results.
        The answer tool and a failed call stay plain."""
        if self.result_nonce is None or not ok or call.name == self.finish_name:
            return text
        return frame(text, self.result_nonce)

    def _readable_call(self, turn: _Turn, index: int) -> dict[str, Any] | None:
        """The parsed arguments of a call that may run beside the other reads of its turn: a call
        of a read-only tool within the turn's limit that the memo does not answer."""
        call = turn.calls[index]
        tool = self.by_name.get(call.name)
        if (
            tool is None
            or not tool.read_only
            or call.name == self.finish_name
            or self.text_answer
            or (
                self.limits.max_calls_per_turn is not None
                and index >= self.limits.max_calls_per_turn
            )
        ):
            return None
        try:
            args = _parse(call.arguments)
        except ValueError:
            return None
        if tool.memo and self.state.memo.get(rules.CallMemo.key(call.name, args)) is not None:
            return None
        return args

    def _prefetch(self, turn: _Turn, start: int) -> None:
        """Start at once the run of read-only calls that begins at ``start``, when it holds two
        or more. A read never starts before a write the model put ahead of it; the records are
        still written one by one in the model's order (``_run_call`` takes each result)."""
        group: list[tuple[int, dict[str, Any]]] = []
        for index in range(start, len(turn.calls)):
            args = self._readable_call(turn, index)
            if args is None:
                break
            group.append((index, args))
        if len(group) < 2:
            return

        async def read(tool: Tool[Any], args: dict[str, Any]) -> tuple[Any, dict[str, list[str]]]:
            observed = _Observed()
            _current.set(observed)  # this task's own copy of the context
            return await _run_tool(self.host, tool, args), observed.values

        for index, args in group:
            tool = self.by_name[turn.calls[index].name]
            self._prefetched[(turn.number, index)] = asyncio.ensure_future(read(tool, args))

    async def _finish_turn(self) -> bool:
        """Run the open turn's calls that have no record yet; True when an answer was accepted."""
        turn = self.state.open
        assert turn is not None
        calls_started = time.monotonic()
        try:
            for index in range(turn.done, len(turn.calls)):
                if self.state.accepted is not None:
                    break
                self._safe_point()
                if self.parallel_reads and (turn.number, index) not in self._prefetched:
                    self._prefetch(turn, index)
                await self._run_call(turn, index, turn.calls[index])
        finally:
            for task in self._prefetched.values():  # reads the turn did not reach
                task.cancel()
            self._prefetched.clear()
        usage = turn.reply.usage
        self._note(
            "agent.turn",
            {
                "agent": self.name,
                "turn": turn.number,
                "prompt_tokens": usage.input_tokens if usage else 0,
                "completion_tokens": usage.output_tokens if usage else 0,
                "cached_tokens": usage.cached_tokens if usage else None,
                "projected_prompt": turn.projected,
                "finish_reason": turn.reply.finish_reason,
                "tools": [c.name for c in turn.reply.tool_calls],
                # what the agent wrote in words this turn: its reasoning, for the researcher
                "note": turn.reply.content.strip()[:_NOTE_CHARS],
                "result_chars": turn.result_chars,
                # the wait for the model and the time of this turn's tools, in milliseconds
                "model_ms": getattr(self, "_model_ms", 0),
                "tools_ms": round((time.monotonic() - calls_started) * 1000),
            },
            turn_note(
                self.host, turn.number, turn.reply.content, f"{self.name}: turn {turn.number}"
            ),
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

    def _logged_rejections(self, segment: list[dict[str, Any]]) -> list[tuple[T, list[str]]]:
        """The answers of ``segment`` its check rejected, each with its logged problems. Only an
        answer of the schema reached the check, so one that does not parse is left out, as live."""
        asked = {  # a call id is unique within its turn only
            (r.get("turn"), c.get("id")): c.get("arguments")
            for r in segment
            if r["op"] == "chat"
            for c in (r.get("reply") or {}).get("tool_calls") or []
            if c.get("name") == self.finish_name
        }
        adapter = TypeAdapter(self.finish.schema)
        found: list[tuple[T, list[str]]] = []
        for r in segment:
            if r["op"] != "tool" or r.get("tool") != self.finish_name or r.get("accepted"):
                continue
            try:
                args = asked.get((r.get("turn"), r.get("call_id")))
                args = json.loads(args) if isinstance(args, str) else args
                output = adapter.validate_python(args)
            except (TypeError, ValueError):
                continue
            found.append((output, list(r.get("problems") or [])))
        return found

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
        began = self.clock()
        if s.open is not None:  # a resumed turn: run its calls that have no record
            if await self._finish_turn():
                return await self._accepted_or_none()
            if self._stop_after_turn(budget):
                return None
        while True:
            self._safe_point()
            if self.limits.max_turns is not None and s.turn >= self.limits.max_turns:
                self.stopped = "turns"
                self.reason = f"no accepted answer within {self.limits.max_turns} turns"
                return None
            allowed = self.limits.max_attempts
            if allowed is not None and s.attempts >= allowed:
                self.stopped = "turns"
                self.reason = f"{s.attempts} provider attempts used; the task allows {allowed}"
                return None
            if self._tokens_left(budget) <= 0:
                if budget.parent is not None:
                    budget.parent.ensure_open()  # the stage or run budget: pause or end the stage
                self.stopped = "tokens"
                self.reason = f"token limit {budget.limit} reached"
                return None
            if self.time_limit_s is not None and self.clock() - began >= self.time_limit_s:
                # checked before a model call, so a turn never stops half done
                self.stopped = "time"
                self.reason = f"no accepted answer within {self.time_limit_s:g} s of active time"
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
            "compactions": s.compactions,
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
            narrate(
                self.host,
                _DONE_KINDS.get(self.stopped, "agent.done.other"),
                f"{self.name}: {self.stopped} after {s.turn} turns",
                turns=s.turn,
            ),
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
            self.state.tokens,
            list(self.rejected),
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
    resume: Resume = "auto",
    key: str | None = None,
    llm: Any = None,
    call_options: dict[str, Any] | None = None,
    restore: Callable[[Trace], None] | None = None,
    frame_results: bool = False,
    time_limit_s: float | None = None,
    stage_token_end: int | None = None,
    clock: Callable[[], float] | None = None,
    parallel_reads: bool = False,
    compaction: Compaction | None = None,
) -> AgentResult[T]:
    """Run the loop. Never raises for limits or errors; see ``AgentResult.stopped`` and
    ``reason``. A pause, a provider outage and a spent stage budget propagate; the log keeps the
    work, so a rerun of the step continues it.

    ``ctx`` is the host (``RunContext``, or ``host.StandaloneHost``). ``finish_name`` names the
    terminal tool. The agent's token budget is a child of ``ctx.budget`` capped at
    ``limits.max_tokens`` that counts what the logged run already spent. ``stage_token_end``
    also ends the task at that total stage spend, including model calls made by tools.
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

    ``ask_user`` adds the tool that asks the researcher (``ctx.ask_async``). ``frame_results``
    puts every result of a tool between the markers of ``logos_engine.framing`` and adds its rule
    to the system prompt: use it when tools return text from the data or from the literature.

    ``time_limit_s`` ends the task with ``stopped="time"`` before a model call once that many
    seconds of ``clock`` have passed since this run of the loop began (``clock`` defaults to the
    wall clock; the harness passes the stage's active time, which leaves out the waits for the
    researcher). ``parallel_reads`` runs the calls of one turn to read-only tools at once.

    ``limits.max_turns=None`` sets no turn limit. ``compaction`` folds the old turns into a
    structured summary (one ``run_call``, logged as a ``compact`` record) when the projected
    prompt passes its share of the model's window; the opening, the summary, the agent's note
    (``note.note_tool``) and the last turns stay. A resume rebuilds the same messages from the
    log."""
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
        resume=resume,
        key=key,
        llm=llm,
        call_options=call_options,
        restore=restore,
        frame_results=frame_results,
        time_limit_s=time_limit_s,
        stage_token_end=stage_token_end,
        clock=clock,
        parallel_reads=parallel_reads,
        compaction=compaction,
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
