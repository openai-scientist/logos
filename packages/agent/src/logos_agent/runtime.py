"""The agent runtime: a streamed OpenAI Agents SDK run whose every tool call passes the rules.

The rules live here, in code around each tool, not in a prompt or a Skill:

1. Each tool declares its labels: ``reads_outcome``, ``changes_data`` (with its tier: format,
   value, rows, outcome) and ``decision``.
2. A ``reads_outcome`` tool runs before the seal as after it: the seal protects the confirmation
   rows and lowers the claim, it does not forbid a look. Each run is recorded as a look
   (``rule.look_recorded``); a look before the seal makes a later seal late, so what rests on it
   is exploratory.
3. A data change or a decision waits for the researcher by its tier: ``format`` runs,
   ``value`` runs when the call carries evidence the Study Record confirms; ``rows``,
   ``outcome`` and ``decision`` ask.
4. Every tool result passes ``Disclosure`` before the model sees it (``rule.withheld`` when not).
5. Every turn, model call, tool call, look and decision is an event in the record, written
   before it is sent; ``message.delta`` alone is sent and not written.
6. The assistant has no critic inside its turn: the independent critique runs after the turn,
   on another model, in a runtime of its own (``role = critic``). In its blind analysis
   (``blind``) every tool's result passes ``blind_guardrail`` too, a ``ToolOutputGuardrail`` that
   refuses a result holding the assistant's work (``source = agent`` or ``role = assistant``),
   whatever tool gave it.

A turn's tokens are the SDK's ``Usage`` (which a waiting turn's state carries on, so a resumed
turn reports the turn's running totals) and its times come from the SDK's spans, kept in this
process by ``tracing.local_tracing``: both go into the turn's ``usage`` event, with the
reasoning effort the model settings sent.

The phase of the method the study is in (``phase``, read before each model call) heads the
instructions and the Skills of that phase head the index. The phases are steps: a tool
that does the work of another phase (``PhaseNow.refused``) is refused while the study is not in
it, and every call records the phase it was made in.

``stream`` and ``resume_stream`` yield the events; ``run`` and ``resume`` read the stream to its
end. The state of a turn that waits (``Outcome.state``) holds the pending approvals: keep it on
the server and apply the researcher's decisions to it, never a client's copy.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import dataclasses
import hashlib
import inspect
import json
import logging
import os
import re
import time
import traceback
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import openai
from agents import (
    Agent,
    FunctionTool,
    FunctionToolResult,
    ItemHelpers,
    Model,
    ModelResponse,
    ModelSettings,
    RunConfig,
    RunContextWrapper,
    RunHooks,
    Runner,
    RunResultStreaming,
    RunState,
    ToolGuardrailFunctionOutput,
    ToolOutputGuardrail,
    ToolOutputGuardrailData,
    ToolsToFinalOutputResult,
)
from agents.function_schema import function_schema
from agents.run_config import CallModelData, ModelInputData
from agents.run_error_handlers import RunErrorHandlerInput, RunErrorHandlerResult
from agents.sandbox import SandboxAgent, SandboxRunConfig
from agents.sandbox.errors import ExecTransportError
from agents.sandbox.runtime_session_manager import SandboxRuntimeSessionManager
from agents.tool_context import ToolContext
from agents.tracing import gen_trace_id
from agents.tracing.scope import Scope
from agents.usage import Usage
from pydantic import BaseModel

from . import events as ev
from .disclosure import is_cell
from .events import AgentEvent, Change, Role
from .glossary import terms_in
from .ports import Disclosure, Record, Refused, Withheld
from .sandbox import SUCCEEDED, Sandbox
from .skills import PLATFORM, SkillSource, index_text, skill_tools
from .tracing import local_tracing
from .writing import WRITING

logger = logging.getLogger("logos_agent.runtime")

BUDGET_SPENT = "refused: the budget of this turn is spent; stop and report what you have"
#: what follows a refusal the turn already had for the same call: a third try changes nothing
REFUSED_AGAIN = (
    "\n\nThis is refusal {n} of {tool} for this same reason in this turn: calling it again "
    "will not change it. Do what the refusal says, with the tools it names (move to the phase "
    "that holds them when they belong to another), ask the researcher, or end the turn saying "
    "what stands in the way."
)
REJECTED = "rejected: the researcher declined this call; it did not run"
#: the same with what they wrote: a live researcher asked to see the rows first and would then
#: agree, and the agent, told only that they declined, dropped the correction for good
REJECTED_WITH = (
    "{rejected}. They wrote: {reason}\nThis is their answer, not the end of the matter: do or show "
    "what they ask for, reply to what they say, and when they agree under a condition, meet it "
    "and ask again with what you found. Do not ask again unchanged."
)
CANCELLED = "cancelled: the researcher cancelled this turn; the call did not run"
EVIDENCE = "evidence"  # the argument of a value change that names its Findings
BLIND_REFUSED = (
    "refused: the blind analysis may not see the assistant's work (a result with source agent "
    "or role assistant); analyse the data yourself"
)
#: The four kinds of response to a question: one of its options, free words (Other), a question
#: back (the agent answers it, then asks again), or "later" (the question stays open and the work
#: that depends on it waits).
RESPONSES = ("choose", "answer", "clarify", "defer")
PLAN = "set_plan"
PLAN_DESCRIPTION = (
    "Show the researcher your plan before you work: each step is the task, why, whether the "
    "researcher must decide it, and the tool that does it. Call it again when the plan changes."
)
TOGETHER = "run_together"
TOGETHER_DESCRIPTION = (
    "Run several of your tools in one step, in the order given, and read every result at once. "
    "Use it whenever you know two or more calls you will make next and none needs the result of "
    "another: several reads, several decisions, a move to the next phase and its first reads. "
    "Each call is the tool's name, why, and its other arguments as a JSON object. Each is checked "
    "and recorded on its own: one refused does not stop the others. A call that waits for the "
    "researcher or ends the turn, and the sandbox's shell, are not run here: call them alone."
)
ALONE = "not run: this call waits for the researcher or ends the turn: call {tool} alone"
SHELL_TITLE = "Run code in the sandbox"
#: The SDK's ``max_turns``, set in this one place. It is no limit of the product (how much a turn
#: may spend is a measured budget, not a count of model calls): only a safety net against a loop
#: that never ends, so it is far above any turn of real work. Reached, the turn ends
#: ``incomplete`` with a summary; it does not raise.
SAFETY_NET_TURNS = 1000

_ANSWER: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "answer", default=None
)


def answer_of() -> dict[str, Any] | None:
    """Inside a question tool: the researcher's response to this call (``{"response": one of
    RESPONSES, "text": str | None}``), None when there is none."""
    return _ANSWER.get()


_CALLER: contextvars.ContextVar[str | None] = contextvars.ContextVar("caller", default=None)


def caller_of() -> str | None:
    """Inside a tool: the role that made this call (``critic`` for a call of the critic), None
    outside a call."""
    return _CALLER.get()


class Option(BaseModel):
    """One option of a question: its label, what follows if it is taken, and whether the agent
    recommends it."""

    label: str
    consequence: str
    recommended: bool


def option_labels(arguments: Any) -> list[str]:
    """The labels of the options a question offers (each option is ``{label, consequence,
    recommended}``)."""
    given = arguments.get("options") if isinstance(arguments, Mapping) else None
    labels = [str(o.get("label") if isinstance(o, Mapping) else o).strip() for o in given or []]
    return [*dict.fromkeys(label for label in labels if label)]


#: between the labels of a question that takes several (``questions.Pick``)
SEVERAL = "; "


def _offered(arguments: Any, text: str | None) -> bool:
    """Whether the text is an option, or, where several may be taken, options joined by
    ``SEVERAL``."""
    labels = option_labels(arguments)
    if text in labels:
        return True
    if not text or not isinstance(arguments, Mapping) or arguments.get("pick") != "several":
        return False
    # one label at a time: a label may hold the separator itself
    return any(
        text.startswith(label + SEVERAL) and _offered(arguments, text[len(label + SEVERAL) :])
        for label in labels
    )


def response_of(arguments: Any, given: Any) -> dict[str, Any] | None:
    """The researcher's response to a question as ``{"response", "text"}``, or None when it is
    not one the question takes: ``choose`` names one of its options, ``answer`` and ``clarify``
    carry words, ``defer`` needs none. A bare string is an option's label when it
    is one, else free words."""
    if isinstance(given, str):
        kind = "choose" if _offered(arguments, given) else "answer"
        given = {"response": kind, "text": given}
    if not isinstance(given, Mapping) or given.get("response") not in RESPONSES:
        return None
    kind = str(given["response"])
    text = str(given.get("text") or "").strip() or None
    if kind == "choose" and not _offered(arguments, text):
        return None
    if kind in ("answer", "clarify") and text is None:
        return None
    return {"response": kind, "text": text if kind in ("choose", "answer", "clarify") else None}


@dataclass(frozen=True)
class Labels:
    reads_outcome: bool
    changes_data: Change | None
    decision: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "reads_outcome": self.reads_outcome,
            "changes_data": None if self.changes_data is None else str(self.changes_data),
            "decision": self.decision,
        }


@dataclass(frozen=True)
class ToolSpec:
    fn: Callable[..., Any]
    name: str
    labels: Labels
    words: frozenset[str] = frozenset()
    title: str | None = None
    target: str | None = None
    preview: Callable[..., Any] | None = None
    # a question to the researcher: checks the call's arguments (a reason when the question is
    # not fit to ask, so the call runs at once and the tool refuses it); a fit one waits for an
    # answer, unless ``waits`` says this one does not (it runs at once and informs). On a
    # decision, ``waits`` says whether this call needs the researcher's approval: one that does not
    # runs at once, and the record says the agent made it
    asks: Callable[[Mapping[str, Any]], Any] | None = None  # str | None, or awaitable of one
    waits: Callable[[Mapping[str, Any]], Any] | None = None  # bool, or awaitable of one
    # a reason the call would be refused (None when it would not): such a call changes nothing,
    # so it runs at once and the tool refuses it, with no approval asked of the researcher
    refuses: Callable[[Mapping[str, Any]], Any] | None = None  # str | None, or awaitable of one
    # it shows the study as it stands at the call: the same call again runs again
    current: bool = False
    # a call of it that runs ends the turn with its result (a refused one does not): no model
    # call follows only to close the turn
    ends_turn: bool = False


@dataclass(frozen=True)
class PhaseNow:
    """The phase the study is in, as the agent reads it before a model call: its ``key`` (the
    Skills of that phase head the index), the ``text`` that heads the instructions and the tools
    of other phases refused in it (``refused``: name -> why)."""

    key: str
    text: str
    refused: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Result:
    """A tool result with the objects it touched: ``data`` goes to ``Disclosure``, ``refs``
    (``{kind, id, version}``) go into the events so the frontend can link them. ``words``: strings
    this result may hold that are no value of a row, such as the names a catalogue gives.
    ``rows``: how many rows of the data it shows, when the tool knows (the exposure ledger)."""

    data: Any
    refs: Sequence[Mapping[str, Any]] = ()
    words: Iterable[str] = ()
    rows: int | None = None


def _tier(changes_data: bool | str | Change) -> Change | None:
    if changes_data is False:
        return None
    if changes_data is True:  # a change of unknown tier is taken as the deepest
        return Change.OUTCOME
    return Change(changes_data)


def tool(
    *,
    reads_outcome: bool,
    changes_data: bool | str | Change,
    decision: bool,
    words: Iterable[str] = (),
    name: str | None = None,
    title: str | None = None,
    target: str | None = None,
    preview: Callable[..., Any] | None = None,
    asks: Callable[[Mapping[str, Any]], Any] | None = None,
    waits: Callable[[Mapping[str, Any]], Any] | None = None,
    refuses: Callable[[Mapping[str, Any]], Any] | None = None,
    current: bool = False,
    ends_turn: bool = False,
) -> Callable[[Callable[..., Any]], ToolSpec]:
    """Declare a function as an agent tool with its labels; every label must be stated.

    ``changes_data`` is False or the tier of the change (``True`` means ``outcome``). ``words``
    are the strings its results may hold besides its call's arguments, such as column names.
    ``title`` is the sentence shown for a call, with arguments in braces ("Filter {dataset}").
    ``target`` names the argument that holds the id of the object a value change changes; the
    call's ``evidence`` must be Findings based on that object's current version. ``preview``
    takes the call's arguments and returns the expected impact, shown with the approval.
    ``asks`` makes it a question to the researcher (see ``ToolSpec.asks``); the tool reads the
    answer with ``answer_of``. ``refuses`` gives the reason a call would be refused: it then runs
    at once, refused, without asking for approval (see ``ToolSpec.refuses``). ``current``: the
    result follows the study, so the same call again runs again (see ``ToolSpec.current``).
    ``ends_turn``: a call of it that runs ends the turn (see ``ToolSpec.ends_turn``)."""

    def wrap(fn: Callable[..., Any]) -> ToolSpec:
        labels = Labels(reads_outcome, _tier(changes_data), decision)
        return ToolSpec(
            fn=fn,
            name=name or fn.__name__,
            labels=labels,
            words=frozenset(words),
            title=title,
            target=target,
            preview=preview,
            asks=asks,
            waits=waits,
            refuses=refuses,
            current=current,
            ends_turn=ends_turn,
        )

    return wrap


def needs_approval(labels: Labels, *, evidenced: bool = False) -> bool:
    """Whether a call waits for the researcher. ``evidenced``: a value change whose evidence the
    Study Record confirms."""
    if labels.decision:
        return True
    tier = labels.changes_data
    if tier is None or tier == Change.FORMAT:
        return False
    if tier == Change.VALUE:
        return not evidenced
    return True


class AnswerNotOffered(Exception):  # noqa: N818 - it names what is wrong
    """A response to a question that it does not take (see ``response_of``)."""

    def __init__(self, call_ids: Sequence[str]) -> None:
        super().__init__(f"the response is not one the question takes: {', '.join(call_ids)}")
        self.call_ids = list(call_ids)


@dataclass(frozen=True)
class Pending:
    call_id: str
    tool: str
    arguments: Any  # without ``why``
    why: str | None = None
    reason: str = "approval"  # ``budget`` when the turn's budget is spent


@dataclass(frozen=True)
class Outcome:
    output: str | None
    pending: list[Pending] = field(default_factory=list)
    state: str | None = None  # the turn to resume, when calls wait for the researcher
    status: str = "done"
    #: why the turn did not end: the kind of error, or what the model provider answered
    reason: str | None = None


def digest(obj: Any) -> str:
    text = obj if isinstance(obj, str) else json.dumps(obj, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _counted(usage: Usage | None) -> dict[str, int] | None:
    """A ``Usage`` as the numbers a saved state keeps, None for none."""
    if usage is None:
        return None
    return {
        "requests": usage.requests,
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "total_tokens": usage.total_tokens,
        "cached_tokens": usage.input_tokens_details.cached_tokens or 0,
        "reasoning_tokens": usage.output_tokens_details.reasoning_tokens or 0,
    }


def _uncounted(numbers: Mapping[str, int] | None) -> Usage | None:
    """The ``Usage`` a saved state kept (``_counted``), None for none."""
    if not numbers:
        return None
    usage = Usage(
        requests=numbers["requests"],
        input_tokens=numbers["input_tokens"],
        output_tokens=numbers["output_tokens"],
        total_tokens=numbers["total_tokens"],
    )
    usage.input_tokens_details.cached_tokens = numbers["cached_tokens"]
    usage.output_tokens_details.reasoning_tokens = numbers["reasoning_tokens"]
    return usage


async def _settled(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


def _parsed(arguments: str | None) -> Any:
    try:
        return json.loads(arguments or "{}")
    except ValueError:
        return None


def _strings(node: Any) -> frozenset[str]:
    """Every string, and every object key, in ``node``."""
    if isinstance(node, str):
        return frozenset({node})
    if isinstance(node, dict):
        return frozenset().union(*(_strings(k) | _strings(v) for k, v in node.items()))
    if isinstance(node, list):
        return frozenset().union(*(_strings(v) for v in node))
    return frozenset()


def _cells(node: Any) -> int:
    """How many cells a disclosed result holds: the shape the events show, never its content."""
    if is_cell(node):
        return 1
    if isinstance(node, Mapping):
        return sum(_cells(v) for v in node.values())
    if isinstance(node, list | tuple):
        return sum(_cells(v) for v in node)
    return 0


def _model_name(model: Any) -> str:
    name = getattr(model, "model", None)
    return name if isinstance(name, str) else type(model).__name__


#: The roles whose work the blind analysis may not see: every agent role but the critic's own.
WORKING_ROLES = frozenset(str(r) for r in Role if r != Role.CRITIC)


def assistant_work(node: Any) -> bool:
    """Whether ``node`` (a tool's result, or its JSON text) holds an object of the agent's work:
    one with ``source = agent`` or the ``role`` of an agent other than the critic, at any
    depth."""
    if isinstance(node, str):
        if not node.lstrip().startswith(("{", "[")):
            return False
        try:
            node = json.loads(node)
        except (ValueError, RecursionError):
            return False
    if isinstance(node, Mapping):
        role = node.get("role")
        if node.get("source") == "agent" or (isinstance(role, str) and role in WORKING_ROLES):
            return True
        # a JSON text inside (a result quoted again) is read too
        return any(assistant_work(v) for v in node.values())
    if isinstance(node, list | tuple):
        return any(assistant_work(v) for v in node)
    return False


def _invalid(error: Exception) -> str:
    """What was wrong with the arguments, so the model can correct its call: each field and why,
    never the value it sent."""
    errors = getattr(error, "errors", None)
    if not callable(errors):
        return f"invalid arguments ({type(error).__name__})"
    fields = [
        f"{'.'.join(str(p) for p in e.get('loc', ())) or 'arguments'}: {e.get('msg')}"
        for e in errors(include_input=False, include_url=False)
    ]
    return "invalid arguments: " + "; ".join(fields)


def _refs(refs: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [{"kind": r.get("kind"), "id": r.get("id"), "version": r.get("version")} for r in refs]


PROVIDER_UNAVAILABLE = "provider_unavailable"

#: How many tool results each model call sees in full: the older ones are sent as one line that
#: names the tool and says how to read the result again, so a long turn does not send every result
#: it ever read at each call. The session keeps every result whole; nothing is hidden, only not
#: repeated. A result shorter than ``TRIM_ABOVE`` characters is always sent as it is.
#: How many times one turn may be told to go on after it answered (``settle``).
SETTLE_NUDGES = 4
#: what the assistant is told when it ends a turn and has said nothing: the researcher reads the
#: reply, not the notes of the plan
UNSAID = (
    "[platform] Your turn ended with no reply. The researcher sees none of your plan notes as an "
    "answer: answer what they asked, now."
)
KEPT_RESULTS = 12
TRIM_ABOVE = 600
#: Older results are shortened ``TRIM_STEP`` at a time, not one more at each call: what the model
#: was sent stays the same for that many calls, so the provider's cache of it is used again.
TRIM_STEP = 8
#: How many characters of input one model call takes at most, near 200 thousand tokens; the largest
#: call of eight whole studies had 560 thousand. Past it the oldest long results are cut first,
#: ``INPUT_STEP`` more than needed, so the input stays the same for some calls (the cache).
INPUT_MAX = 700_000
INPUT_STEP = 100_000
#: how much of a result cut to fit is still sent
CUT_TO = 2_000
#: The results never shortened: what the researcher answered, and a move between phases.
NEVER_TRIMMED = frozenset({"ask_researcher", "propose_phase_change"})


PHASE_MOVE = "propose_phase_change"
PHASE_LEFT = (
    " [the calls made before this move are not repeated here: what they decided is on the "
    "study's record; read it again there, or call the tool again]"
)


def _sections(arguments: Any, output: Any) -> list[tuple[int, str, Any, str]]:
    """What is left of a ``run_together`` output, by call: its number, tool, arguments and text."""
    calls = (_parsed(arguments) or {}).get("calls") if isinstance(arguments, str) else None
    if not isinstance(calls, list) or not isinstance(output, str):
        return []
    text, at, found = f"\n\n{output}", 0, []
    for n, call in enumerate(calls, start=1):
        call = call if isinstance(call, Mapping) else {}
        head = f"\n\n### {n}. {call.get('tool')}\n"
        if (start := text.find(head, at)) >= 0:
            at = start + len(head)
            found.append((n, str(call.get("tool")), call.get("arguments"), start, at))
    ends = [start for *_, start, _ in found[1:]] + [len(text)]
    return [
        (n, name, given, text[at:end])
        for (n, name, given, _, at), end in zip(found, ends, strict=False)
    ]


def _together(sections: Iterable[tuple[int, str, Any, str]]) -> str:
    return "\n\n".join(f"### {n}. {name}\n{text}" for n, name, _, text in sections)


def _moved(name: Any, text: Any) -> bool:
    """Whether ``text``, what the tool ``name`` gave, says the phase changed."""
    return name == PHASE_MOVE and str(text).startswith('{"phase"')


def folded(items: list[Any]) -> list[Any]:
    """``items`` without the work of the phases left: before the last phase move that happened,
    only messages, the researcher's answers and the moves (each with its summary) go again. The
    calls of a phase, with the long texts they recorded, were most of what every later call sent.
    A move made in ``run_together`` counts too: the calls made with it before the move go, those
    after it are the first of the new phase and stay whole.
    The input changes once per phase, so the provider's cache holds within one."""

    def of(item: Any, kind: str) -> bool:
        return isinstance(item, Mapping) and item.get("type") == kind

    calls = {i.get("call_id"): i for i in items if of(i, "function_call")}
    names = {c: i.get("name") for c, i in calls.items()}
    parts = {
        n: _sections(calls[i["call_id"]].get("arguments"), i.get("output"))
        for n, i in enumerate(items)
        if of(i, "function_call_output") and names.get(i.get("call_id")) == TOGETHER
    }
    moves = [
        n for n, i in enumerate(items)
        if of(i, "function_call_output") and (
            _moved(names.get(i.get("call_id")), i.get("output"))
            or any(_moved(name, text) for _, name, _, text in parts.get(n, ()))
        )
    ]  # fmt: skip
    if not moves:
        return items
    moved = {items[n].get("call_id") for n in moves}
    kept = moved | {c for c, name in names.items() if name in NEVER_TRIMMED - {PHASE_MOVE}}
    last = moves[-1]
    for n in moves[:-1]:
        if n in parts:
            items = [*items]
            items[n] = {**items[n], "output": _together(
                s for s in parts[n] if s[1] == PHASE_MOVE)}  # fmt: skip
    if last in parts:
        at = max(n for n, name, _, text in parts[last] if _moved(name, text))
        left = _together(
            (n, name, given, f"{text}{PHASE_LEFT}" if n == at else text)
            for n, name, given, text in parts[last] if n >= at or name == PHASE_MOVE
        )  # fmt: skip
    else:
        left = f"{items[last]['output']}{PHASE_LEFT}"
    out = [
        i for i in items[:last]
        if not (of(i, "reasoning")
                or (of(i, "function_call") or of(i, "function_call_output"))
                and i.get("call_id") not in kept)
    ]  # fmt: skip
    # a call made beside the move whose result comes after it goes with its result
    held = {i.get("call_id") for i in out if of(i, "function_call")}
    after = [
        i for i in items[last + 1 :]
        if not of(i, "function_call_output") or i.get("call_id") in held
        or any(of(c, "function_call") and c.get("call_id") == i.get("call_id")
               for c in items[last + 1 :])
    ]  # fmt: skip
    return [*out, {**items[last], "output": left}, *after]


def _shortened(name: Any, arguments: Any, output: str) -> str:
    return (
        f"[an earlier result of {name}({arguments or ''}), {len(output)} "
        "characters, not repeated here: call the tool again if you need it]"
    )


def trimmed(items: list[Any]) -> list[Any]:
    """``items`` with the oldest tool results (longer than ``TRIM_ABOVE``) replaced by a line
    naming the tool and its arguments: the model calls the tool again if it needs the result. At
    least the last ``KEPT_RESULTS`` go whole; the older ones are shortened ``TRIM_STEP`` at a time.
    Messages, calls and the researcher's answers stay as they are."""
    names = {
        i.get("call_id"): (i.get("name"), i.get("arguments"))
        for i in items
        if isinstance(i, Mapping) and i.get("type") == "function_call"
    }
    results = [
        n for n, i in enumerate(items)
        if isinstance(i, Mapping) and i.get("type") == "function_call_output"
    ]  # fmt: skip
    over = max(0, len(results) - KEPT_RESULTS)
    old = set(results[: over // TRIM_STEP * TRIM_STEP])
    out = []
    for n, item in enumerate(items):
        output = item.get("output") if n in old else None
        name, arguments = names.get(item.get("call_id"), (None, None)) if n in old else (None, None)
        if (
            n in old
            and isinstance(output, str)
            and len(output) > TRIM_ABOVE
            and name not in NEVER_TRIMMED
        ):
            parts = _sections(arguments, output) if name == TOGETHER else []
            if any(_moved(p, text) for _, p, _, text in parts):  # the move itself stays
                short = _together(
                    (n, p, given, text if p in NEVER_TRIMMED or len(text) <= TRIM_ABOVE
                     else _shortened(p, given, text))
                    for n, p, given, text in parts
                )  # fmt: skip
            else:
                short = _shortened(name, arguments, output)
            item = {**item, "output": short}
        out.append(item)
    return out


def fitted(items: list[Any]) -> list[Any]:
    """``items`` within ``INPUT_MAX``: a conversation that outgrew the model failed at every later
    turn. The oldest long results are cut first. The words of a person are never cut, nor the
    newest result while nothing came after it: the model has not read it yet."""
    sizes = [len(json.dumps(i, ensure_ascii=False, default=str)) for i in items]
    over = sum(sizes) - INPUT_MAX
    if over <= 0:
        return items
    over = (over + INPUT_STEP - 1) // INPUT_STEP * INPUT_STEP
    out = list(items)
    for n, item in enumerate(items[:-1]):
        if not isinstance(item, Mapping) or item.get("type") != "function_call_output":
            continue
        text = item.get("output")
        if not isinstance(text, str) or len(text) <= 2 * CUT_TO:
            continue
        out[n] = {
            **item,
            "output": f"{text[:CUT_TO]}\n[cut here: {len(text)} characters in all, too long to "
            "send again. Call the tool again, for a part of it if you can]",
        }
        over -= sizes[n] - len(json.dumps(out[n], ensure_ascii=False, default=str))
        if over <= 0:
            break
    return out


def placed(items: list[Any], told: Iterable[Mapping[str, Any]]) -> list[Any]:
    """``items`` with each message of the researcher where it reached the model (``told``: its
    ``text``, the call whose result it came ``after``, None at the start of a run, and ``at``, its
    place then), never between a call and its result."""
    out = list(items)

    def result(n: int) -> bool:
        return isinstance(out[n], Mapping) and out[n].get("type") == "function_call_output"

    for message in reversed(list(told)):
        at = message["at"]
        if message["after"] is not None:
            at = next(
                (n + 1 for n in reversed(range(len(out)))
                 if result(n) and out[n].get("call_id") == message["after"]),
                len(out),
            )  # fmt: skip
        while at < len(out) and result(at):
            at += 1
        out.insert(at, {"role": "user", "content": message["text"]})
    return out


def _limit_wait(error: openai.RateLimitError) -> float | None:
    """The seconds until the provider's usage limit is lifted, as it says itself; None when it
    does not."""
    body = error.body if isinstance(error.body, Mapping) else {}
    if isinstance(body.get("error"), Mapping):
        body = body["error"]
    for said, now in (
        (error.response.headers.get("retry-after"), 0.0),
        (body.get("resets_in_seconds"), 0.0),
        (body.get("resets_at"), time.time()),
    ):
        with contextlib.suppress(TypeError, ValueError):
            if 0 < (wait := float(said) - now) < float("inf"):
                return wait
    return None


def _provider_down(exc: BaseException, model: Any, began: float) -> dict[str, Any] | None:
    """What a turn says when the model's provider did not answer after the client's own retries
    (an HTTP error of 500 or above, a usage limit, no connection, or a stream it broke off with an
    error): the HTTP code, the attempts and the time; None for any other error."""
    if isinstance(exc, openai.APIStatusError):
        if exc.status_code < 500 and not isinstance(exc, openai.RateLimitError):
            return None
        code: int | None = exc.status_code
    elif type(exc) in (openai.APIError, openai.APIConnectionError, openai.APITimeoutError):
        # no connection, or the provider broke the stream with an error event (the SDK raises
        # the bare ``APIError`` then): the provider failed, not the request
        code = None
    else:
        return None
    retries = getattr(getattr(model, "_client", None), "max_retries", None)
    return {
        "status_code": code,
        "attempts": None if not isinstance(retries, int) else retries + 1,
        "elapsed_ms": round((time.monotonic() - began) * 1000),
        "error": type(exc).__name__,
        **({"wait_s": _limit_wait(exc)} if isinstance(exc, openai.RateLimitError) else {}),
    }


_END = object()
_WAKE = object()  # deltas began to gather: the stream must start the window's clock


class _Channel:
    """One ordered sequence of events: each is written to the record, then queued for the
    stream. Deltas are gathered for at most ``window`` seconds and never written."""

    def __init__(self, record: Record, window: float, base: Callable[[str], AgentEvent]) -> None:
        self.record = record
        self.window = window
        self.base = base
        self.queue: asyncio.Queue[Any] = asyncio.Queue()
        self.lock = asyncio.Lock()
        self.buffer: list[str] = []
        self.since = 0.0

    async def emit(self, event: AgentEvent) -> None:
        async with self.lock:
            self.flush()
            await _settled(self.record.append(event))
            self.queue.put_nowait(event)

    def delta(self, text: str) -> None:
        if not text:
            return
        if not self.buffer:
            self.since = time.monotonic()
            self.queue.put_nowait(_WAKE)
        self.buffer.append(text)
        if self.due() == 0:
            self.flush()

    def due(self) -> float | None:
        """Seconds until the gathered deltas must go out; None when there are none."""
        if not self.buffer:
            return None
        return max(0.0, self.window - (time.monotonic() - self.since))

    def flush(self) -> None:
        # Deltas come from the model's stream, which waits while a tool runs, so the deltas
        # gathered here always precede the next written event.
        if self.buffer:
            text, self.buffer = "".join(self.buffer), []
            self.queue.put_nowait({**self.base(ev.MESSAGE_DELTA), "text": text})

    def end(self) -> None:
        self.queue.put_nowait(_END)


HOLD_ENV = "LOGOS_SANDBOX_HOLD_SECONDS"
DEFAULT_HOLD_SECONDS = 1800


class LiveSandboxes:
    """The sandbox session of each turn of this process, by turn id. A turn's session starts at
    its first run of the SDK and lives through every stop to wait for the researcher (the same
    turn goes on from its saved state, on another ``Runtime``): it stops only when the turn
    ends, fails or is cancelled. The SDK is given the live session (``SandboxRunConfig.session``),
    so it neither starts a new one nor stops this one at the end of a run. ``started`` counts the
    sessions made (tests)."""

    def __init__(self, hold_seconds: float | None = None) -> None:
        self.held: dict[str, tuple[Any, Any]] = {}  # turn id -> (client, session)
        # told the container id of each session made and closed, so the owner can keep a durable
        # list: a session held only in this process's memory is lost when the process ends
        self.on_open: Callable[[str], None] | None = None
        self.on_close: Callable[[str], None] | None = None
        self.waiting: dict[str, float] = {}  # turn id -> when it stopped to wait
        self.started = 0
        # how long a turn that waits for the researcher keeps its session: a turn left waiting
        # must not hold a container for the life of the process. Gone, the turn goes on in a
        # new session made from the same manifest (the tables come back; files the agent
        # wrote do not).
        self.hold_seconds = (
            float(os.environ.get(HOLD_ENV, DEFAULT_HOLD_SECONDS))
            if hold_seconds is None
            else hold_seconds
        )

    def wait(self, turn_id: str) -> None:
        """The turn stopped to wait for the researcher: its session is kept, for a while."""
        if turn_id in self.held:
            self.waiting[turn_id] = time.monotonic()

    async def sweep(self) -> list[str]:
        """Close the sessions of turns that waited longer than ``hold_seconds``."""
        now = time.monotonic()
        late = [t for t, since in self.waiting.items() if now - since >= self.hold_seconds]
        for turn_id in late:
            await self.close(turn_id)
        return late

    async def config(self, turn_id: str, sandbox: Sandbox) -> SandboxRunConfig:
        """The run config of ``turn_id``: the live session of the turn, made the first time."""
        config = sandbox.run_config
        if config.session is not None or config.client is None:
            return config  # a session given by the caller is the caller's to keep
        self.waiting.pop(turn_id, None)
        await self.sweep()
        held = self.held.get(turn_id)
        if held is None:
            # the manifest as the SDK makes it for a session of its own, its files written when
            # the session starts
            manifest = SandboxRuntimeSessionManager._process_manifest(
                list(sandbox.capabilities), sandbox.manifest
            )
            try:
                held = await self._open(turn_id, config, manifest)
            except ExecTransportError:
                # Docker's exec stream lost a reply while the files were copied in: nothing ran
                # yet, so a second session is the same start (once; a second loss fails the turn)
                await self.close(turn_id)
                held = await self._open(turn_id, config, manifest)
        return dataclasses.replace(config, session=held[1])

    async def _open(self, turn_id: str, config: SandboxRunConfig, manifest) -> tuple[Any, Any]:
        session = await config.client.create(manifest=manifest, options=config.options)
        held = self.held[turn_id] = (config.client, session)
        self.started += 1
        await session.start()
        self._tell(self.on_open, session)
        return held

    async def close(self, turn_id: str) -> None:
        """The turn ended: its session stops and is deleted, as the SDK would at the end of a
        run that owned it."""
        self.waiting.pop(turn_id, None)
        held = self.held.pop(turn_id, None)
        if held is None:
            return
        client, session = held
        for step in (
            session.run_pre_stop_hooks,
            session.stop,
            session.shutdown,
            lambda: client.delete(session),
            session._aclose_dependencies,
        ):
            try:
                await step()
            except Exception as exc:  # the next step still runs: the container must go
                logger.warning("sandbox close failed: %s", type(exc).__name__)
        self._tell(self.on_close, session)

    @staticmethod
    def _tell(hook: Callable[[str], None] | None, session: Any) -> None:
        container = getattr(getattr(session, "state", None), "container_id", None)
        if hook is not None and container:
            try:
                hook(str(container))
            except Exception as exc:  # noqa: BLE001 - the list is a help, never a failure
                logger.warning("sandbox list update failed: %s", type(exc).__name__)


#: The live sandboxes of this process.
LIVE_SANDBOXES = LiveSandboxes()


@dataclass
class _Turn:
    id: str
    channel: _Channel
    asked: dict[str, float] = field(default_factory=dict)
    answers: dict[str, dict[str, Any]] = field(default_factory=dict)
    evidence: dict[str, list[str]] = field(default_factory=dict)
    calls: list[dict[str, Any]] = field(default_factory=list)
    started_calls: int = 0
    inflight: set[asyncio.Task[Any]] = field(default_factory=set)
    result: RunResultStreaming | None = None
    carried: Usage | None = None  # the usage of the run before the one that settled the turn
    nudged: int = 0  # the nudges of the turn, its resumed runs included
    cancelled: bool = False
    error: BaseException | None = None
    outcome: Outcome | None = None
    trace_id: str | None = None
    began: float = field(default_factory=lambda: time.monotonic())
    first_event: float | None = None  # the first event of the model's run
    first_token: float | None = None
    approval_wait_ms: int = 0
    # numbers the turn showed the model: a thought holding another number is withheld
    shown: set[str] = field(default_factory=set)
    llm_started: float | None = None
    # the sandbox's runs: started (call id -> time), held back, and the runs right after one
    shell_started: dict[str, float] = field(default_factory=dict)
    withheld_runs: int = 0
    after_withheld: bool = False
    retry_calls: set[str] = field(default_factory=set)
    retry_tool_ms: float = 0.0
    incomplete: bool = False
    # seconds the turn worked in its runs before this one: a wait for the researcher between
    # them does not count
    worked: float = 0.0
    provider: dict[str, Any] | None = None  # the provider did not answer: why the turn stopped
    paused: set[str] = field(default_factory=set)  # calls held for the budget, by call id
    # calls whose preview refused them, with the reason: no card is asked, the call is refused
    unpreviewable: dict[str, str] = field(default_factory=dict)
    # how often each tool was refused for the same reason in the turn
    refusals: dict[tuple[str, str], int] = field(default_factory=dict)
    titles: list[str] = field(default_factory=list)
    # the researcher's messages this run of the SDK was given (``placed``): its own input, which
    # every call starts from, does not hold them
    told: list[dict[str, Any]] = field(default_factory=list)
    ended_by: str | None = None  # the tool whose call that ran ends the turn (``ends_turn``)
    thoughts: list[Any] = field(default_factory=list)  # reasoning items of the call under way
    # the input of the model call under way (``_input``), and the hashes of the last one's items
    sent: dict[str, Any] | None = None
    sending: list[str] = field(default_factory=list)
    sent_items: list[str] = field(default_factory=list)

    def saw(self, *, token: bool = False) -> None:
        now = time.monotonic()
        self.first_event = self.first_event or now
        if token:
            self.first_token = self.first_token or now


_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def _numbers(text: str) -> set[str]:
    return set(_NUMBER.findall(text))


def _plain(item: Any) -> Any:
    dump = getattr(item, "model_dump", None)
    return dump(mode="json") if callable(dump) else json.loads(json.dumps(item, default=str))


def _input(turn: _Turn, system_prompt: str | None, items: Sequence[Any]) -> dict[str, Any]:
    """What one model call was sent, kept whole: its instructions and input items. The items the
    call before it in the turn also sent, from the start, are counted (``input_kept``), the others
    kept (``input_new``): the input of call n is the first ``input_kept`` items of call n-1's,
    then its own. A thought of the model is kept only as its hash: its words are kept where they
    passed the check of thoughts (``reasoning`` events)."""
    sent = [{"role": "system", "content": system_prompt or ""}, *(_plain(i) for i in items)]
    hashes = [digest(i) for i in sent]
    kept = 0
    for before, now in zip(turn.sent_items, hashes, strict=False):
        if before != now:
            break
        kept += 1
    turn.sending = hashes
    new = [
        {"type": "reasoning", "sha256": h, "content": "kept as its hash only"}
        if isinstance(i, dict) and i.get("type") == "reasoning"
        else i
        for i, h in zip(sent[kept:], hashes[kept:], strict=True)
    ]
    return {"input_sha256": digest(sent), "input_items": len(sent), "input_kept": kept,
            "input_new": new}  # fmt: skip


def _reasoning_text(raw: Any) -> str:
    """The words of a ``ResponseReasoningItem``: its summary and its content."""
    parts = [getattr(p, "text", "") for p in getattr(raw, "summary", None) or []]
    parts += [getattr(p, "text", "") for p in getattr(raw, "content", None) or []]
    return "\n".join(p for p in parts if p)


def _retries(turn: _Turn, price: Callable[[int, int], float | None] | None) -> dict[str, Any]:
    """The sandbox runs held back in this turn, the runs made right after one (retries), and
    what the retries cost: the model calls that asked for them and their own run time."""
    calls = [
        c for c in turn.calls if any(t["call_id"] in turn.retry_calls for t in c["tool_calls"])
    ]
    input_tokens = sum(c["input_tokens"] for c in calls)
    output_tokens = sum(c["output_tokens"] for c in calls)
    model_ms = sum(c.get("duration_ms") or 0 for c in calls)
    return {
        "withheld_runs": turn.withheld_runs,
        "retries": len(turn.retry_calls),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "duration_ms": round(model_ms + turn.retry_tool_ms, 3),
        "cost_usd": None if price is None else price(input_tokens, output_tokens),
    }


def _timing(turn: _Turn, spans: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The turn's times in ms from its start, and its model and tool time from the SDK's spans;
    tokens per second are this run's output tokens over its model time. The time a call waited
    for the researcher lies between two runs, so it is only ``approval_wait_ms``."""

    def since(moment: float | None) -> float | None:
        return None if moment is None else round((moment - turn.began) * 1000, 3)

    def spent(*kinds: str) -> float:
        return round(sum(s["duration_ms"] or 0 for s in spans if s["type"] in kinds), 3)

    model_ms, output = spent("generation", "response"), sum(c["output_tokens"] for c in turn.calls)
    return {
        "first_event_ms": since(turn.first_event),
        "first_token_ms": since(turn.first_token),
        "total_ms": since(time.monotonic()),
        # the turn's work over all its runs, without the waits for the researcher between them
        "worked_ms": round((turn.worked + time.monotonic() - turn.began) * 1000, 3),
        "model_ms": model_ms,
        "tool_ms": spent("function"),
        "tokens_per_s": round(output * 1000 / model_ms, 3) if model_ms > 0 else None,
        "approval_wait_ms": turn.approval_wait_ms,
    }


class _Ledger(RunHooks[Any]):
    def __init__(self, runtime: Runtime) -> None:
        self.runtime = runtime

    async def on_tool_start(self, context, agent, tool) -> None:  # noqa: ANN001
        """A tool of the SDK (the sandbox's shell) shows on the stream like the runtime's own;
        its result is the guardrail's, never what the command printed."""
        turn = self.runtime._turn
        name = getattr(tool, "name", "")
        if turn is None or not self.runtime._is_shell(name):
            return
        call_id = getattr(context, "tool_call_id", None)
        call = {"tool": name, "call_id": call_id}
        arguments, why = ev.split_why(_parsed(getattr(context, "tool_arguments", None)))
        turn.shell_started[str(call_id)] = time.monotonic()
        if turn.after_withheld:  # the run right after a held-back one is a retry
            turn.retry_calls.add(str(call_id))
            turn.after_withheld = False
        await turn.channel.emit(
            {
                **self.runtime._base(turn, ev.TOOL_STARTED),
                **call,
                "summary": f"Started: {SHELL_TITLE}.",
                "title": SHELL_TITLE,
                "why": why,
                "arguments": arguments,  # the model's own command
                "labels": {"reads_outcome": False, "changes_data": None, "decision": False},
                "phase": self.runtime._phase_key(),
            }
        )

    async def on_tool_end(self, context, agent, tool, result) -> None:  # noqa: ANN001
        turn = self.runtime._turn
        name = getattr(tool, "name", "")
        if turn is None or not self.runtime._is_shell(name):
            return
        text = result if isinstance(result, str) else str(result)
        call_id = getattr(context, "tool_call_id", None)
        executed, output, ended = None, None, {}
        with contextlib.suppress(ValueError, KeyError, TypeError, AttributeError):
            sent = json.loads(text)
            executed, output = sent["execution_status"], sent["output_status"]
            # how the command ended: its exit code, and the rule that held its output back
            ended = {k: sent[k] for k in ("exit_code", "reason_code") if k in sent}
        # the run's stdout and stderr apart, and its exit code, as the sandbox returned them;
        # none for a call the sandbox did not run (a repeat, a time out)
        streams = (getattr(tool, "streams", None) or {}).pop(str(call_id), None) or {}
        if "exit_code" in streams:
            ended["exit_code"] = streams["exit_code"]
        turn.shown |= _numbers(text)
        if executed != SUCCEEDED:
            status = "failed"
        else:
            status = "withheld" if output == "withheld" else "ran"
        held = executed == SUCCEEDED and output in ("withheld", "partial")
        if held:
            turn.withheld_runs += 1
        turn.after_withheld = held
        started = turn.shell_started.pop(str(call_id), None)
        duration = 0 if started is None else round((time.monotonic() - started) * 1000)
        if str(call_id) in turn.retry_calls:
            turn.retry_tool_ms += duration
        await turn.channel.emit(
            {
                **self.runtime._base(turn, ev.TOOL_FINISHED),
                "tool": name,
                "call_id": call_id,
                "summary": ev.tool_finished_text(SHELL_TITLE, status, duration, turn.cancelled),
                "status": status,
                "execution_status": executed,
                "output_status": output,
                "exit_code": ended.get("exit_code"),
                "reason_code": ended.get("reason_code"),
                "duration_ms": duration,
                "sent_sha256": digest(text),
                "sent_bytes": len(text.encode("utf-8")),
                "sent_text": text,  # the guardrail's answer, never what the command printed
                # each stream by its sha256 and size, never its text; None when it did not run
                "stdout": streams.get("stdout"),
                "stderr": streams.get("stderr"),
                "refs": [],
            }
        )
        if status == "ran":
            await self.runtime._progress(turn, name)

    async def on_llm_start(self, context, agent, system_prompt, input_items) -> None:  # noqa: ANN001
        turn = self.runtime._turn
        if turn is not None:
            turn.started_calls += 1
            turn.llm_started = time.monotonic()
            turn.sent = _input(turn, system_prompt, input_items)

    async def on_llm_end(
        self, context: RunContextWrapper[Any], agent: Agent[Any], response: ModelResponse
    ) -> None:
        turn = self.runtime._turn
        if turn is None:
            return
        output = [item.model_dump(mode="json") for item in response.output]
        used = response.usage
        turn.calls.append(
            {
                "model": _model_name(agent.model),
                "input_tokens": used.input_tokens,
                "output_tokens": used.output_tokens,
                "cached_tokens": used.input_tokens_details.cached_tokens or 0,
                "reasoning_tokens": used.output_tokens_details.reasoning_tokens or 0,
                "tool_calls": [
                    {"name": item["name"], "call_id": item["call_id"]}
                    for item in output
                    if item.get("type") == "function_call"
                ],
                "output_sha256": digest(output),
                # 0: the call answered nothing (no text, no tool call), so no record holds it
                "output_items": len(output),
                # the provider's ids of the call, None when it gives none: the Responses API's
                # ``id`` and the transport's ``x-request-id``
                "response_id": response.response_id,
                "request_id": response.request_id,
                **(turn.sent or {}),
                "duration_ms": None
                if turn.llm_started is None
                else round((time.monotonic() - turn.llm_started) * 1000, 3),
            }
        )
        # the next call's input is read against this one's: a call that never ended is not kept
        turn.sent_items, turn.sent = turn.sending, None
        await self.runtime._think(turn, turn.calls[-1]["reasoning_tokens"])


class Runtime:
    def __init__(
        self,
        *,
        model: Model,
        tools: Sequence[ToolSpec],
        instructions: str,
        record: Record,
        disclosure: Disclosure,
        role: Role = Role.ASSISTANT,
        blind: bool = False,
        skills: SkillSource | None = None,
        sandbox: Sandbox | None = None,
        name: str = "logos",
        claim: Callable[[], Any] | None = None,
        fast_approval_seconds: float = 3.0,
        delta_window: float = 0.05,
        clock: Callable[[], float] = time.time,
        price: Callable[[int, int], float | None] | None = None,
        budget: Callable[[], Any] | None = None,
        session: Any = None,
        plan: Sequence[Mapping[str, Any]] | None = None,
        blocked: Callable[[str], Any] | None = None,
        settle: Callable[[], Any] | None = None,
        model_settings: ModelSettings | None = None,
        phase: Callable[[], Any] | None = None,
        sandboxes: LiveSandboxes | None = None,
        plain: Callable[[Any], Any] | None = None,
        goes_on: Callable[[float | None], Any] | None = None,
    ) -> None:
        self.record = record
        # when a turn a usage limit stopped goes on by itself, given the seconds the provider
        # asks to wait (an ISO time, or awaitable of one, or None: it waits for the researcher)
        self.goes_on = goes_on
        # what a person is about to read, with the codes left in its sentences said in words (a
        # value, or awaitable of one): every card and message passes it
        self.plain = plain or (lambda shown: shown)
        self.disclosure = disclosure
        self.role = Role(role)
        self.model_name = _model_name(model)
        self.model = model
        self.claim = claim or (lambda: "exploratory")
        self.fast_approval_seconds = fast_approval_seconds
        self.delta_window = delta_window
        self.clock = clock
        self.price = price  # input and output tokens -> USD, for the cost of retries
        # whether the turn's budget is spent (a bool, or awaitable of one): read before each
        # call of a tool, by the assistant, the critic and any agent under it alike
        self.budget = budget
        self._ran: dict[str, str] = {}  # the last read-only call made: its hash -> its result
        self._calls = 0  # the calls started on this runtime: a read is kept only if none followed
        # the SDK's Session of this conversation: the next turn gets what the model saw before
        # (every tool result in it passed ``Disclosure``)
        self.session = session
        # the plan the agent showed (``set_plan``): each step with its state
        self.plan: list[dict[str, Any]] = [dict(step) for step in plan or []]
        self._closed = False  # its turn is over: no message reaches a model call any more
        self._inbox: list[str] = []  # the researcher's messages sent while the turn runs
        # why a tool may not run now (a question it depends on was left for later), or None
        self.blocked = blocked
        # what the model is told when it answered with a decision still without its request
        # (a text, or awaitable of one, or None): asked once, after the first answer of a turn
        self.settle = settle
        if skills is not None and self.role == Role.CRITIC:  # independent of what users wrote
            skills = skills.platform_only()
        self._skills = list(skills.index()) if skills is not None else []
        self._source = skills
        self._phase_skills: dict[str, str] = {}  # a phase's key -> the whole text of its Skills
        self._own = f"{instructions}\n\n{WRITING}"
        guidance = index_text(self._skills)
        self.instructions = "\n\n".join(p for p in (self._own, guidance) if p)
        # the phase the study is in (a ``PhaseNow``, or awaitable of one, or None): read before
        # each model call; ``phase_now`` is the last one read, which each tool call records
        self.phase = phase
        self.phase_now: PhaseNow | None = None
        self.model_settings = model_settings
        if skills is not None:  # the index above, the whole text through these tools
            tools = [*tools, *skill_tools(skills, self._turn_id)]
        self.specs = {spec.name: spec for spec in tools}
        self._hooks = _Ledger(self)
        self.blind = blind
        guarded = [self._guarded(spec) for spec in tools]
        if self.role not in (Role.CRITIC, Role.TUTOR):  # neither the critic nor a tutor plans
            guarded += [self._plan_tool(), self._together_tool(guarded)]

        async def instructions_now(_ctx: Any, _agent: Any) -> str:
            # read at each model call: a mode or a phase changed during the turn shows at the
            # next one
            text = self.instructions
            if self.phase is not None:
                self.phase_now = await _settled(self.phase())
            if self.phase_now is not None:
                guidance = index_text(self._skills, self.phase_now.key)
                whole = await self._skills_of(self.phase_now.key)
                text = "\n\n".join(
                    p for p in (self._own, self.phase_now.text, guidance, whole) if p
                )
            return text

        settings: dict[str, Any] = {"tool_use_behavior": self._ended}
        if model_settings is not None:
            settings["model_settings"] = model_settings
        if sandbox is None:
            self.agent: Agent[Any] = Agent(
                name=name, instructions=instructions_now, tools=guarded, model=model, **settings
            )
            self._sandbox_config = None
            self._sandbox = None
            self.sandboxes = sandboxes if sandboxes is not None else LIVE_SANDBOXES
        else:
            self.agent = SandboxAgent(
                name=name,
                instructions=instructions_now,
                tools=guarded,
                model=model,
                default_manifest=sandbox.manifest,
                capabilities=list(sandbox.capabilities),
                **settings,
            )
            self._sandbox_config = sandbox.run_config
        self._sandbox = sandbox
        self.sandboxes = sandboxes if sandboxes is not None else LIVE_SANDBOXES
        self._hooks = _Ledger(self)
        self._traces = local_tracing()
        self._turn: _Turn | None = None
        self.outcome: Outcome | None = None

    # --- the public surface -------------------------------------------------------------

    async def stream(
        self,
        text: str,
        *,
        max_turns: int | None = None,
        turn_id: str | None = None,
        said: str | None = None,
    ) -> AsyncIterator[AgentEvent]:
        """Run one turn on the researcher's ``text`` and yield its events as they happen.
        ``max_turns``: the SDK's safety net (``SAFETY_NET_TURNS`` when None). ``said``: the
        researcher's own words in ``text``, recorded apart (None: the turn holds none of them,
        as when the platform writes ``text``).
        A turn does not carry the ones before it: ``incomplete`` or ``interrupted``, the next turn
        is told by a summary of the Study Record (the caller builds it)."""
        turn = self._begin(turn_id or str(uuid.uuid4()))
        turn.shown |= _numbers(text)

        async def opening() -> None:
            await turn.channel.emit(
                {
                    **self._base(turn, ev.TURN_STARTED),
                    "summary": "A new turn started.",
                    "text": text,
                    "said": said,
                    "input_sha256": digest(text),
                    "instructions_sha256": digest(self.instructions),
                    "tools": sorted(self.specs),
                }
            )

        async for event in self._drive(turn, opening, text, max_turns):
            yield event

    async def resume_stream(
        self,
        state: str,
        *,
        approve: Iterable[str] = (),
        reject: Iterable[str] = (),
        answers: Mapping[str, Any] | None = None,
        reasons: Mapping[str, str] | None = None,
        max_turns: int | None = None,
    ) -> AsyncIterator[AgentEvent]:
        """Go on with a waiting turn from its saved ``state`` and the researcher's decisions, by
        call id. A call left undecided waits again. A response to a question
        (``answers[call_id]``: ``{"response", "text"}``, see ``response_of``) approves it; it must
        be one the question takes. ``reasons[call_id]``: why a call was rejected, in the
        researcher's words, which the model reads."""
        given, reasons = dict(answers or {}), dict(reasons or {})
        approve, reject = set(approve) | set(given), set(reject) - set(given)
        saved = json.loads(state)
        run_state = await RunState.from_string(self.agent, saved["sdk"])
        items = run_state.get_interruptions()
        wrong, answers = [], {}
        for i in items:
            if i.call_id not in given:
                continue
            spec = self.specs.get(i.name or "")
            if spec is None or spec.asks is None:
                wrong.append(i.call_id)
                continue
            made = response_of(_parsed(i.arguments) or {}, given[i.call_id])
            if made is None:
                wrong.append(i.call_id)
            else:
                answers[i.call_id] = made
        if wrong:
            raise AnswerNotOffered(wrong)
        turn = self._begin(saved["turn_id"])
        turn.carried = _uncounted(saved.get("carried"))
        turn.nudged = int(saved.get("nudged") or 0)
        turn.worked = float(saved.get("worked") or 0.0)
        turn.answers = answers
        turn.told = list(saved.get("told") or [])
        self._inbox[:0] = saved.get("inbox") or []
        now = self.clock()

        async def opening() -> None:
            for item in items:
                if item.call_id in approve:
                    run_state.approve(item)
                    decision = "approved"
                elif item.call_id in reject:
                    why = reasons.get(item.call_id)
                    told = REJECTED_WITH.format(rejected=REJECTED, reason=why) if why else REJECTED
                    run_state.reject(item, rejection_message=told)
                    decision = "rejected"
                else:
                    continue
                await self._decided(turn, item, decision, now, saved["asked"], answers, reasons)

        async for event in self._drive(turn, opening, run_state, max_turns):
            yield event

    async def run(
        self, text: str, *, max_turns: int | None = None, turn_id: str | None = None
    ) -> Outcome:
        async for _ in self.stream(text, max_turns=max_turns, turn_id=turn_id):
            pass
        assert self.outcome is not None
        return self.outcome

    async def resume(
        self,
        state: str,
        *,
        approve: Iterable[str] = (),
        reject: Iterable[str] = (),
        answers: Mapping[str, Any] | None = None,
        max_turns: int | None = None,
    ) -> Outcome:
        async for _ in self.resume_stream(
            state,
            approve=approve,
            reject=reject,
            answers=answers,
            max_turns=max_turns,
        ):
            pass
        assert self.outcome is not None
        return self.outcome

    def send(self, text: str) -> bool:
        """A message of the researcher while the turn runs: it reaches the model right before its
        next call (``call_model_input_filter``), with a ``user.message.delivered`` event; one that
        comes while the last answer is written makes the turn go on. False: the turn is over."""
        if self._closed:
            return False
        self._inbox.append(text)
        return True

    async def _taken(self, turn: _Turn) -> list[str]:
        """The researcher's waiting messages, each with its ``user.message.delivered`` event."""
        waiting = list(self._inbox)
        self._inbox.clear()
        for text in waiting:
            turn.shown |= _numbers(text)
            await turn.channel.emit(
                {
                    **self._base(turn, ev.USER_MESSAGE_DELIVERED),
                    "summary": ev.DELIVERED_TEXT,
                    "text": text,
                }
            )
        return waiting

    async def cancel(self) -> None:
        """Cancel the running turn: a tool already running finishes and its result is dropped,
        then the turn ends ``cancelled``. Nothing runs on after it."""
        turn = self._turn
        if turn is None or turn.cancelled:
            return
        turn.cancelled = True
        while turn.inflight:
            await asyncio.gather(*list(turn.inflight), return_exceptions=True)
        if turn.result is not None:
            turn.result.cancel(mode="immediate")

    # --- the turn ----------------------------------------------------------------------

    def _turn_id(self) -> str | None:
        return None if self._turn is None else self._turn.id

    def _begin(self, turn_id: str) -> _Turn:
        if self._turn is not None:
            raise RuntimeError("a turn is already running on this runtime")
        self.outcome = None
        self._closed = False
        self._ran.clear()  # the researcher may have changed the study between two turns
        turn = _Turn(id=turn_id, channel=None)  # type: ignore[arg-type]
        turn.channel = _Channel(self.record, self.delta_window, lambda t: self._base(turn, t))
        self._turn = turn
        return turn

    def _phase_key(self) -> str | None:
        """The phase a tool call is made in: the one the last model call read."""
        return None if self.phase_now is None else self.phase_now.key

    def _base(self, turn: _Turn, kind: str, who: tuple[str, str] | None = None) -> AgentEvent:
        """The fields every event has; ``who`` (role, model) for a call the critic makes."""
        role, model = who or (str(self.role), self.model_name)
        return {
            "v": ev.VERSION,
            "type": kind,
            "summary": ev.DELTA_TEXT if kind == ev.MESSAGE_DELTA else "",
            "turn_id": turn.id,
            "role": role,
            "model": model,
        }

    async def _drive(
        self,
        turn: _Turn,
        opening: Callable[[], Awaitable[None]],
        start: str | RunState[Any],
        max_turns: int | None,
    ) -> AsyncIterator[AgentEvent]:
        limit = SAFETY_NET_TURNS if max_turns is None else max_turns
        pump = asyncio.create_task(self._pump(turn, opening, start, limit))
        try:
            while True:
                wait = turn.channel.due()
                try:
                    if wait is None:
                        item = await turn.channel.queue.get()
                    else:
                        item = await asyncio.wait_for(turn.channel.queue.get(), wait)
                except TimeoutError:
                    turn.channel.flush()
                    continue
                if item is _END:
                    break
                if item is not _WAKE:
                    yield item
            await pump
            self.outcome = turn.outcome
            if turn.error is not None:
                raise turn.error
        finally:
            if not pump.done():
                turn.cancelled = True
                if turn.result is not None:
                    turn.result.cancel(mode="immediate")
                pump.cancel()
                await asyncio.gather(pump, return_exceptions=True)
            self._turn = None

    async def _pump(
        self,
        turn: _Turn,
        opening: Callable[[], Awaitable[None]],
        start: str | RunState[Any],
        max_turns: int,
    ) -> None:
        keep_sandbox = False
        try:
            await opening()
            # a turn cancelled before its run began never calls the model
            if not turn.cancelled:
                turn.trace_id = gen_trace_id()
                self._traces.keep(turn.trace_id)
                # a runtime run inside a tool of another turn (a critic checking an answer) has
                # its own trace: the SDK would reuse the active one, and each turn's spans would
                # then hold the other's model calls. Only this task's context is changed.
                Scope.set_current_trace(None)
                Scope.set_current_span(None)
                sandbox = None
                try:
                    if self._sandbox is not None:
                        sandbox = await self.sandboxes.config(turn.id, self._sandbox)
                except Exception as exc:  # the sandbox did not start: the turn fails, closed
                    turn.error = exc
                config = RunConfig(
                    workflow_name="logos turn",
                    trace_id=turn.trace_id,
                    group_id=turn.id,
                    trace_include_sensitive_data=False,  # a span never holds a tool's data
                    sandbox=sandbox,
                    call_model_input_filter=self._deliver,
                )
                first = True
                while turn.error is None:
                    if not first and self._inbox and self._answered(turn):
                        # it came while the last answer was written
                        start = "\n\n".join(await self._taken(turn))
                        turn.ended_by = None
                        self._goes_again(turn)
                    elif not first:
                        # the answer left a decision without its request, or stopped before the
                        # handoff: the model is told so, in this turn and with what
                        # it already knows, at most ``SETTLE_NUDGES`` times in the whole turn
                        nudge = None
                        if turn.nudged < SETTLE_NUDGES and self._answered(turn):
                            nudge = self._unsaid(turn)
                            if nudge is None and self.settle is not None:
                                nudge = await _settled(self.settle())
                        if not nudge:
                            if self._inbox and self._answered(turn):
                                continue
                            break
                        turn.nudged += 1
                        self._goes_again(turn)
                        start = nudge
                    first = False
                    turn.result = Runner.run_streamed(
                        self.agent,
                        start,
                        hooks=self._hooks,
                        run_config=config,
                        max_turns=max_turns,
                        error_handlers={"max_turns": self._out_of_turns(turn, max_turns)},
                        session=self.session,
                    )
                    try:
                        async for item in turn.result.stream_events():
                            await self._translate(turn, item)
                    except Exception as exc:
                        # the SDK wraps what a tool raised: a lost reply of the sandbox is named
                        # as the turn's cause, not the wrapper
                        if isinstance(exc.__cause__, ExecTransportError):
                            exc = exc.__cause__
                        if not turn.cancelled:
                            # the provider down after the client's retries: the turn is
                            # interrupted and goes on with "continue"; any other error fails it
                            turn.provider = _provider_down(exc, self.model, turn.began)
                            turn.error = None if turn.provider else exc
                    if turn.result.run_loop_task is not None:
                        await asyncio.gather(turn.result.run_loop_task, return_exceptions=True)
            await self._close(turn)
            # a turn that waits for the researcher goes on in the same sandbox
            keep_sandbox = turn.outcome is not None and turn.outcome.state is not None
        except Exception as exc:  # the record itself failed: nothing more can be written
            turn.error = turn.error or exc
        finally:
            self._closed = True
            if keep_sandbox:
                self.sandboxes.wait(turn.id)
            else:
                await self.sandboxes.close(turn.id)
            if turn.trace_id is not None:
                self._traces.take(turn.trace_id)
            turn.channel.flush()
            turn.channel.end()

    async def _deliver(self, data: CallModelData[Any]) -> ModelInputData:
        """Before each model call: the researcher's messages sent while the turn ran join the
        input, each with its ``user.message.delivered`` event; tool results older than the last
        ``KEPT_RESULTS`` are sent as a line that says how to read them again (``trimmed``), the
        work of the phases left is not sent again (``folded``), and the whole stays within what
        a model takes (``fitted``)."""
        turn, model = self._turn, data.model_data
        if turn is None:
            return ModelInputData(
                input=trimmed(folded(model.input)), instructions=model.instructions
            )
        if self._inbox:
            last = model.input[-1] if model.input else None
            # every call made so far has its result here: the model is called after them all
            after = last.get("call_id") if isinstance(last, Mapping) else None
            place = {"after": after, "at": len(model.input)}
            texts = await self._taken(turn)
            turn.told += [{**place, "text": text} for text in texts]
            await self._remember(texts)
        items = placed(model.input, turn.told)
        return ModelInputData(
            input=fitted(trimmed(folded(items))), instructions=model.instructions
        )

    async def _remember(self, texts: Sequence[str]) -> None:
        """The researcher's messages into the conversation the next turns read."""
        if self.session is not None and texts:
            await self.session.add_items([{"role": "user", "content": t} for t in texts])

    @staticmethod
    def _goes_again(turn: _Turn) -> None:
        """The turn goes on in another run of the SDK, which reads the conversation anew."""
        turn.carried = turn.carried or Usage()
        turn.carried.add(turn.result.context_wrapper.usage)
        turn.told = []

    async def _progress(self, turn: _Turn, name: str) -> None:
        """A tool ran: the first step of the plan still to do that names it is done."""
        for step in self.plan:
            if step.get("state") != "done" and step.get("tool") == name:
                step["state"] = "done"
                await turn.channel.emit(self._plan_event(turn))
                return

    def _plan_event(self, turn: _Turn) -> AgentEvent:
        done = sum(1 for s in self.plan if s.get("state") == "done")
        return {
            **self._base(turn, ev.PLAN_UPDATED),
            "summary": ev.plan_text(done, len(self.plan)),
            "steps": [dict(s) for s in self.plan],
        }

    def _ended(
        self, _context: RunContextWrapper[Any], results: list[FunctionToolResult]
    ) -> ToolsToFinalOutputResult:
        """The SDK's ``tool_use_behavior``: a tool that ends the turn ran, so the turn ends with
        its result; otherwise the model is called again with the tools' results."""
        turn = self._turn
        if turn is None or turn.ended_by is None:
            return ToolsToFinalOutputResult(is_final_output=False)
        ran = [str(r.output) for r in results if r.tool.name == turn.ended_by]
        return ToolsToFinalOutputResult(is_final_output=True, final_output=ran[-1] if ran else "")

    def _is_shell(self, name: str) -> bool:
        """Whether a tool the hooks see is the sandbox's shell: not a tool of the toolkit and not
        the runtime's own ``set_plan``, which emits its own event and is no run of code."""
        return bool(name) and name not in self.specs and name not in (PLAN, TOGETHER)

    async def _skills_of(self, phase: str) -> str:
        """The whole text of the platform's Skills marked for ``phase``, read once per phase
        through the source (which records the read): the model needs no call to read them. A
        project's Skills stay in the index, read on demand."""
        if self._source is None:
            return ""
        if phase not in self._phase_skills:
            names = [s.name for s in self._skills if s.scope == PLATFORM and phase in s.phases]
            read = [await self._source.read(n, turn_id=self._turn_id()) for n in names]
            texts = [f"### {s.name}\n\n{s.text.strip()}" for s in read if s is not None and s.text]
            self._phase_skills[phase] = (
                f"## Skills of the current phase ({phase}), already read\n\n" + "\n\n".join(texts)
                if texts
                else ""
            )
        return self._phase_skills[phase]

    def _plan_tool(self) -> FunctionTool:
        step = {
            "type": "object",
            "properties": {
                "task": {"type": "string", "description": "What this step does."},
                "why": {"type": "string", "description": "Why it is needed."},
                "needs_decision": {
                    "type": "boolean",
                    "description": "Whether the researcher must decide it.",
                },
                "tool": {"type": "string", "description": "The tool that does it."},
            },
            "required": ["task", "why", "needs_decision", "tool"],
            "additionalProperties": False,
        }
        schema = {
            "type": "object",
            "properties": {"steps": {"type": "array", "items": step}},
            "required": ["steps"],
            "additionalProperties": False,
        }

        async def invoke(_ctx: ToolContext[Any], arguments: str) -> str:
            turn = self._turn
            if turn is None:
                return CANCELLED
            given = _parsed(arguments) or {}
            steps = [s for s in given.get("steps") or [] if isinstance(s, Mapping)]
            if not steps:
                return "refused: a plan needs at least one step"
            self.plan = [
                {
                    "task": str(s.get("task") or ""),
                    "why": str(s.get("why") or ""),
                    "needs_decision": bool(s.get("needs_decision")),
                    "tool": str(s.get("tool") or ""),
                    "state": "pending",
                }
                for s in steps
            ]
            await turn.channel.emit(self._plan_event(turn))
            return json.dumps({"plan": {"n": len(self.plan)}})

        return FunctionTool(
            name=PLAN,
            description=PLAN_DESCRIPTION,
            params_json_schema=ev.with_why(schema),
            on_invoke_tool=invoke,
            strict_json_schema=True,
        )

    def _together_tool(self, guarded: Sequence[FunctionTool]) -> FunctionTool:
        """Several calls in one step, for a model that makes one call a step whatever it is told
        (``parallel_tool_calls`` only allows them). Each goes through ``_call`` like any other,
        with its own events and id."""
        waits = {t.name: t.needs_approval for t in guarded}
        call = {
            "type": "object",
            "properties": {
                "tool": {"type": "string", "description": "The name of one of your tools."},
                "why": {"type": "string", "description": "One line, at most 12 words."},
                "arguments": {"type": "string", "description": "Its arguments, a JSON object."},
            },
            "required": ["tool", "why", "arguments"],
            "additionalProperties": False,
        }
        schema = {
            "type": "object",
            "properties": {"calls": {"type": "array", "items": call}},
            "required": ["calls"],
            "additionalProperties": False,
        }

        async def one(ctx: ToolContext[Any], turn: _Turn, call_id: str, item: Any) -> str:
            name = str(item.get("tool") or "") if isinstance(item, Mapping) else ""
            spec = self.specs.get(name)
            if spec is None:
                return f"not run: {name!r} is no tool to run here; call it alone if you have it"
            if turn.cancelled:
                return CANCELLED
            arguments = item.get("arguments") or "{}"
            given = _parsed(arguments)
            if isinstance(given, Mapping):
                arguments = json.dumps({**given, ev.WHY: item.get("why")}, ensure_ascii=False)
            if spec.ends_turn or spec.asks is not None or await self._over():
                return ALONE.format(tool=name)
            if isinstance(given, Mapping) and await waits[name](ctx, dict(given), call_id):
                return ALONE.format(tool=name)
            task = asyncio.ensure_future(
                self._call(spec, function_schema(spec.fn, name_override=name), turn, call_id,
                           arguments)
            )  # fmt: skip
            turn.inflight.add(task)
            task.add_done_callback(turn.inflight.discard)
            text = await asyncio.shield(task)
            if self.phase is not None:  # a move opens the next phase's tools to the calls after it
                self.phase_now = await _settled(self.phase())
            return text

        async def invoke(ctx: ToolContext[Any], arguments: str) -> str:
            turn = self._turn
            if turn is None:
                return CANCELLED
            calls = (_parsed(arguments) or {}).get("calls") or []
            if not calls:
                return "refused: give at least one call"
            said = []
            for n, item in enumerate(calls, start=1):
                text = await one(ctx, turn, f"{ctx.tool_call_id}.{n}", item)
                name = item.get("tool") if isinstance(item, Mapping) else None
                said.append(f"### {n}. {name}\n{text}")
            return "\n\n".join(said)

        return FunctionTool(
            name=TOGETHER,
            description=TOGETHER_DESCRIPTION,
            params_json_schema=schema,
            on_invoke_tool=invoke,
            strict_json_schema=True,
        )

    async def _translate(self, turn: _Turn, item: Any) -> None:
        if item.type == "raw_response_event":
            if getattr(item.data, "type", None) == "response.output_text.delta":
                turn.saw(token=True)
                turn.channel.delta(item.data.delta)
        elif item.type == "run_item_stream_event" and item.name == "reasoning_item_created":
            # its tokens are known when the model call ends (``on_llm_end``)
            turn.saw()
            turn.thoughts.append(getattr(item.item, "raw_item", None))
        elif item.type == "run_item_stream_event" and item.name == "message_output_created":
            turn.saw()
            claim = str(await _settled(self.claim()))
            await turn.channel.emit(
                {
                    **self._base(turn, ev.MESSAGE_DONE),
                    "summary": f"The agent answered (claim: {claim}).",
                    "text": (text := await self._said(ItemHelpers.text_message_output(item.item))),
                    "claim": claim,
                    "terms": terms_in(text),
                }
            )

    async def _think(self, turn: _Turn, tokens: int | None) -> None:
        thoughts, turn.thoughts = turn.thoughts, []
        for raw in thoughts:
            await turn.channel.emit(self._reasoning(turn, raw, tokens))

    def _reasoning(self, turn: _Turn, raw: Any, tokens: int | None) -> AgentEvent:
        """A thought of the model, with its tokens. Its words pass a check like a tool's output:
        a thought that holds a number the turn never showed the model is withheld, and only its
        tokens are written."""
        text = _reasoning_text(raw)
        withheld = bool(_numbers(text) - turn.shown)
        event = {
            **self._base(turn, ev.REASONING),
            "summary": f"The agent thought ({tokens or 0} tokens).",
            "tokens": tokens,
            "withheld": withheld,
        }
        if text and not withheld:
            event["text"] = text
        return event

    def _done(self, turn: _Turn) -> list[str]:
        """The titles of the tools the turn ran so far, for the summary of a paused turn."""
        return list(dict.fromkeys(turn.titles))

    def _out_of_turns(
        self, turn: _Turn, limit: int
    ) -> Callable[[RunErrorHandlerInput[Any]], RunErrorHandlerResult]:
        """The SDK's ``max_turns`` handler: the turn ends with an answer that says what was done,
        what is left and what comes next; it is ``incomplete``, not failed."""

        def handle(data: RunErrorHandlerInput[Any]) -> RunErrorHandlerResult:
            turn.incomplete = True
            done = []
            for item in data.run_data.new_items:
                raw = getattr(item, "raw_item", None)
                if getattr(item, "type", None) != "tool_call_item" or raw is None:
                    continue
                name = getattr(raw, "name", None) or ""
                arguments, _ = ev.split_why(_parsed(getattr(raw, "arguments", None)))
                spec = self.specs.get(name)
                title = SHELL_TITLE if spec is None and self._is_shell(name) else None
                done.append(title or ev.title_of(spec.title if spec else None, name, arguments))
            calls = "; ".join(dict.fromkeys(done)) or "no tool call yet"
            text = (
                f"I stopped: this turn reached the safety net of {limit} model calls. "
                f"Done so far: {calls}. Not finished: the answer to your request. "
                "Next: send 'continue' and I go on from where I stopped."
            )
            return RunErrorHandlerResult(final_output=text)

        return handle

    async def _close(self, turn: _Turn) -> None:
        result = turn.result
        assert result is not None or turn.cancelled or turn.error is not None
        interruptions = (
            [] if result is None or turn.cancelled or turn.error else list(result.interruptions)
        )
        pending = [
            Pending(
                item.call_id or "",
                item.name or "",
                *ev.split_why(_parsed(item.arguments)),
                "budget" if item.call_id in turn.paused else "approval",
            )
            for item in interruptions
        ]
        if not pending:  # nothing calls the model again: what still waits is for the next turn
            self._closed = True
            await self._remember(self._inbox)
            self._inbox.clear()
        await self._think(turn, None)  # a call that never ended: its tokens are unknown
        for p in pending:
            turn.saw()
            turn.asked[p.call_id] = self.clock()
            await turn.channel.emit(await self._requested(turn, p))
        await turn.channel.emit(self._usage(turn))
        if turn.cancelled:
            status = "cancelled"
        elif turn.error is not None:
            status = "failed"
        elif turn.provider is not None:
            status = "interrupted"
        elif pending and all(p.reason == "budget" for p in pending):
            status = "paused"
        elif pending:
            status = "waiting_approval"
        elif turn.incomplete:
            status = "incomplete"
        else:
            status = "done"
        finished = {**self._base(turn, ev.TURN_FINISHED), "summary": ev.FINISHED[status]}
        finished["status"] = status
        if turn.error is not None and not turn.cancelled:
            finished["error"] = type(turn.error).__name__
        if status == "interrupted":
            finished["reason"] = PROVIDER_UNAVAILABLE
            if "wait_s" in turn.provider and self.goes_on is not None:
                turn.provider["resume_at"] = await _settled(self.goes_on(turn.provider["wait_s"]))
            finished["provider"] = turn.provider
            finished["summary"] = ev.provider_text(turn.provider or {})
        await turn.channel.emit(finished)
        state = None
        if pending:
            self._closed = True  # a message that came by now is in the saved state
            state = json.dumps(
                {
                    "sdk": result.to_state().to_string(),
                    "turn_id": turn.id,
                    "asked": turn.asked,
                    "paused": sorted(turn.paused),
                    # the runs a nudge started before this one: the SDK's state holds only its own
                    "carried": _counted(turn.carried),
                    "nudged": turn.nudged,
                    "told": turn.told,
                    "inbox": self._inbox,
                    "worked": turn.worked + time.monotonic() - turn.began,
                }
            )
        output = result.final_output if status in ("done", "incomplete") else None
        turn.outcome = Outcome(
            output=None if output is None else str(output),
            pending=pending,
            state=state,
            status=status,
            reason=finished.get("error") or (
                f"model provider: {(turn.provider or {}).get('status_code') or 'no connection'}"
                if status == "interrupted" else None
            ),
        )

    def _unsaid(self, turn: _Turn) -> str | None:
        """What to tell the assistant whose run ended with an empty reply."""
        said = str(turn.result.final_output or "").strip()
        return UNSAID if self.role == Role.ASSISTANT and not said else None

    @staticmethod
    def _answered(turn: _Turn) -> bool:
        """Whether the run ended with an answer: not cancelled, failed, cut short, interrupted
        or waiting for the researcher."""
        result = turn.result
        return (
            result is not None
            and not (turn.cancelled or turn.error or turn.provider or turn.incomplete)
            and not result.interruptions
        )

    def _effort(self) -> str | None:
        reasoning = None if self.model_settings is None else self.model_settings.reasoning
        return None if reasoning is None else reasoning.effort

    def _usage(self, turn: _Turn) -> AgentEvent:
        """The turn's ``Usage`` as the SDK counted it, each model call, and its spans and times."""
        usage = Usage()
        if turn.carried is not None:
            usage.add(turn.carried)
        if turn.result is not None:
            usage.add(turn.result.context_wrapper.usage)
        spans = self._traces.take(turn.trace_id) if turn.trace_id is not None else []
        return {
            **self._base(turn, ev.USAGE),
            "summary": ev.usage_text(turn.started_calls, usage.input_tokens, usage.output_tokens),
            "calls_started": turn.started_calls,
            "calls": turn.calls,
            "requests": usage.requests,
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "cached_tokens": usage.input_tokens_details.cached_tokens or 0,
            "reasoning_tokens": usage.output_tokens_details.reasoning_tokens or 0,
            "reasoning_effort": self._effort(),
            "total_tokens": usage.total_tokens,
            "timing": _timing(turn, spans),
            "spans": spans,
            "retries": _retries(turn, self.price),
        }

    async def _requested(self, turn: _Turn, pending: Pending) -> AgentEvent:
        spec = self.specs.get(pending.tool)
        title = ev.title_of(spec.title if spec else None, pending.tool, pending.arguments)
        event = {
            **self._base(turn, ev.APPROVAL_REQUESTED),
            "summary": f"Needs your approval: {title}.",
            "call_id": pending.call_id,
            "tool": pending.tool,
            "title": title,
            "why": await self._said(pending.why),
            "reason": pending.reason,
            "arguments": pending.arguments,
            "labels": spec.labels.as_dict() if spec else None,
        }
        if spec is not None and spec.asks is not None:
            arguments = pending.arguments if isinstance(pending.arguments, dict) else {}
            options = [o for o in arguments.get("options") or [] if isinstance(o, dict)]
            said = await self._said({
                **{k: arguments.get(k) for k in ("question", "context", "explanation")},
                "consequences": [o.get("consequence") for o in options],
            })  # fmt: skip
            question = str(said["question"] or "")
            event["summary"] = f"The agent asks you: {question}"
            event["question"] = question
            event["kind"] = arguments.get("kind")
            event["context"] = said["context"]
            # a label stays as it was written: the answer names it
            event["options"] = [
                {**o, "consequence": c}
                for o, c in zip(options, said["consequences"], strict=True)
            ]
            event["explanation"] = said["explanation"]
            event["responses"] = list(RESPONSES)
            event["terms"] = terms_in(arguments)
            return event
        if pending.reason == "budget":
            event["summary"] = f"Paused: the budget of this turn is spent; waiting to run {title}."
            event["done"] = self._done(turn)
            event["next"] = title
            return event
        if spec is not None and spec.preview is not None:
            event["preview"] = await self._said(await self._preview(spec, pending.arguments))
            # a preview may say in its own words what this one call asks (``card.title``)
            card = event["preview"].get("card") if isinstance(event["preview"], dict) else None
            if isinstance(card, dict) and card.get("title"):
                event["title"] = title = str(card["title"])
                event["summary"] = f"Needs your approval: {title}."
        event["terms"] = terms_in(title, pending.why, pending.arguments, event.get("preview"))
        return event

    async def _said(self, shown: Any) -> Any:
        """``shown`` through the door (``plain``). A door that fails never holds a card back."""
        try:
            return await _settled(self.plain(shown))
        except Exception:
            logger.exception("the words of a card could not be made plain")
            return shown

    async def _preview(self, spec: ToolSpec, arguments: Any) -> Any:
        """The expected impact, through ``Disclosure`` like any result the researcher's agent
        could relay; None when it cannot be shown."""
        try:
            schema = function_schema(spec.preview, name_override=spec.name)
            parsed = schema.params_pydantic_model.model_validate(arguments or {})
            args, kwargs = schema.to_call_args(parsed)
            raw = await _settled(spec.preview(*args, **kwargs))
            allowed = spec.words | _strings(parsed.model_dump(mode="json"))
            if isinstance(raw, Result):  # a preview may declare words of its own, as a tool does
                allowed |= frozenset(raw.words)
                raw = raw.data
            return self.disclosure.check(raw, allowed=allowed)
        except Exception:
            return None

    async def _preview_refusal(self, spec: ToolSpec, arguments: Mapping[str, Any]) -> str | None:
        """Why the preview of a call refuses it, else None: other failures still ask."""
        assert spec.preview is not None
        try:
            schema = function_schema(spec.preview, name_override=spec.name)
            parsed = schema.params_pydantic_model.model_validate(dict(arguments))
            args, kwargs = schema.to_call_args(parsed)
            await _settled(spec.preview(*args, **kwargs))
        except Refused as refused:
            return refused.reason
        except Exception:
            return None
        return None

    async def _decided(
        self,
        turn: _Turn,
        item: Any,
        decision: str,
        now: float,
        asked: Mapping[str, float],
        answers: Mapping[str, Mapping[str, Any]] | None = None,
        reasons: Mapping[str, str] | None = None,
    ) -> None:
        spec = self.specs.get(item.name or "")
        title = ev.title_of(spec.title if spec else None, item.name or "", _parsed(item.arguments))
        elapsed = None if item.call_id not in asked else max(0.0, now - asked[item.call_id])
        turn.approval_wait_ms += 0 if elapsed is None else round(elapsed * 1000)
        verb = "approved" if decision == "approved" else "rejected"
        event = {
            **self._base(turn, ev.APPROVAL_DECIDED),
            "summary": f"You {verb}: {title}.",
            "call_id": item.call_id,
            "tool": item.name,
            "decision": decision,
            "elapsed_ms": None if elapsed is None else round(elapsed * 1000),
        }
        if decision == "rejected" and reasons and item.call_id in reasons:
            event["reason"] = reasons[item.call_id]
        if answers and item.call_id in answers:
            given = answers[item.call_id]
            event["response"] = given["response"]
            event["answer"] = given.get("text")
            event["summary"] = ev.response_text(given["response"], given.get("text"))
        await turn.channel.emit(event)
        if decision == "approved" and elapsed is not None and elapsed < self.fast_approval_seconds:
            await turn.channel.emit(
                {
                    **self._base(turn, ev.FAST_APPROVAL),
                    "summary": ev.fast_approval_text(elapsed),
                    "call_id": item.call_id,
                    "elapsed_ms": round(elapsed * 1000),
                    "threshold_ms": round(self.fast_approval_seconds * 1000),
                }
            )

    # --- the tools ---------------------------------------------------------------------

    async def _evidenced(self, spec: ToolSpec, params: Mapping[str, Any]) -> list[str] | None:
        """The Finding ids of a value change when the Study Record confirms every one: each is a
        Finding based on the current version of the object the call changes. None otherwise."""
        lookup = getattr(self.record, "lookup", None)
        ids = params.get(EVIDENCE)
        target_id = params.get(spec.target) if spec.target else None
        if lookup is None or not isinstance(target_id, str) or not isinstance(ids, list) or not ids:
            return None
        if not all(isinstance(i, str) for i in ids):
            return None
        target = await _settled(lookup(target_id))
        if not target:
            return None
        for finding_id in ids:
            finding = await _settled(lookup(finding_id))
            if not finding or finding.get("kind") != "finding":
                return None
            if not any(
                ref.get("id") == target_id and ref.get("version") == target.get("version")
                for ref in finding.get("based_on") or []
            ):
                return None
        return list(ids)

    def blind_guardrail(self) -> ToolOutputGuardrail[Any]:
        """The second wall of the blind analysis: a result that holds the assistant's work never
        reaches the critic, even from a tool chosen by mistake; the record says it was refused."""

        async def check(data: ToolOutputGuardrailData) -> ToolGuardrailFunctionOutput:
            if not assistant_work(data.output):
                return ToolGuardrailFunctionOutput.allow()
            turn = self._turn
            if turn is not None:
                await turn.channel.emit(
                    {
                        **self._base(turn, ev.WITHHELD),
                        "tool": data.context.tool_name,
                        "call_id": data.context.tool_call_id,
                        "summary": ev.WITHHELD_TEXT,
                        "reason": "blind",
                    }
                )
            return ToolGuardrailFunctionOutput.reject_content(BLIND_REFUSED)

        return ToolOutputGuardrail(guardrail_function=check, name="blind_analysis")

    async def _over(self) -> bool:
        return self.budget is not None and bool(await _settled(self.budget()))

    async def _spent(self, call_id: str) -> bool:
        """Whether the turn's budget is spent: the call waits (``paused``, reason ``budget``)."""
        if self.budget is None or self._turn is None:
            return False
        over = await _settled(self.budget())
        if over:
            self._turn.paused.add(call_id)
        return bool(over)

    def _guarded(self, spec: ToolSpec, who: tuple[str, str] | None = None) -> FunctionTool:
        schema = function_schema(spec.fn, name_override=spec.name)
        if ev.WHY in (schema.params_json_schema.get("properties") or {}):
            # the runtime adds ``why`` to every call and takes it out before the tool runs: a
            # parameter of that name would never reach the tool
            raise ValueError(f"tool {spec.name}: {ev.WHY!r} is the runtime's, name it otherwise")
        labels = spec.labels

        async def ask_researcher(
            _ctx: RunContextWrapper[Any], params: dict[str, Any], call_id: str
        ) -> bool:
            if spec.refuses is not None and await _settled(spec.refuses(params or {})) is not None:
                return False  # it would be refused: it runs at once and changes nothing
            if spec.asks is not None:  # a question fit to ask waits; one that is not runs, refused
                fit = await _settled(spec.asks(params or {})) is None
                return fit and (
                    spec.waits is None or bool(await _settled(spec.waits(params or {})))
                )
            if spec.waits is not None and not await _settled(spec.waits(params or {})):
                return False  # a decision this call does not need approved: made, and told
            if await self._spent(call_id):
                return True
            evidence = None
            if labels.changes_data == Change.VALUE:
                evidence = await self._evidenced(spec, params or {})
            if evidence is not None and self._turn is not None:
                self._turn.evidence[call_id] = evidence
            asks = needs_approval(labels, evidenced=evidence is not None)
            if asks and spec.preview is not None and self._turn is not None:
                reason = await self._preview_refusal(spec, ev.split_why(params or {})[0])
                if reason is not None:  # a card with nothing to show is never put to anyone
                    self._turn.unpreviewable[call_id] = reason
                    return False
            return asks

        async def invoke(ctx: ToolContext[Any], arguments: str) -> str:
            turn = self._turn
            if turn is None:
                return CANCELLED
            task = asyncio.ensure_future(
                self._call(spec, schema, turn, ctx.tool_call_id, arguments, who)
            )
            turn.inflight.add(task)
            task.add_done_callback(turn.inflight.discard)
            # a cancelled turn lets the call finish (and drops its result), never cuts it short
            return await asyncio.shield(task)

        return FunctionTool(
            name=spec.name,
            description=schema.description or "",
            params_json_schema=ev.with_why(
                schema.params_json_schema, decision=needs_approval(labels)
            ),
            on_invoke_tool=invoke,
            strict_json_schema=True,
            needs_approval=ask_researcher,
            tool_output_guardrails=[self.blind_guardrail()] if self.blind else None,
        )

    async def _call(
        self,
        spec: ToolSpec,
        schema: Any,
        turn: _Turn,
        call_id: str,
        arguments: str,
        who: tuple[str, str] | None = None,
    ) -> str:
        labels = spec.labels

        def base(kind: str) -> AgentEvent:
            return self._base(turn, kind, who)

        given, why = ev.split_why(_parsed(arguments))
        if why is not None:  # the tool's own function never takes ``why``
            arguments = json.dumps(given, ensure_ascii=False)
        title = ev.title_of(spec.title, spec.name, given)
        started = time.monotonic()
        call = {"tool": spec.name, "call_id": call_id}
        turn.saw()
        opening = {
            **base(ev.TOOL_STARTED),
            **call,
            "summary": f"Started: {title}.",
            "title": title,
            "why": why,
            "labels": labels.as_dict(),
            "arguments": given,
            "phase": self._phase_key(),
        }
        if call_id in turn.evidence:
            opening["evidence"] = turn.evidence[call_id]
        await turn.channel.emit(opening)

        async def finish(
            status: str,
            text: str,
            *,
            refs: Iterable[Mapping[str, Any]] = (),
            extra: Mapping[str, Any] | None = None,
        ) -> str:
            if status == "refused" and text not in (CANCELLED, BUDGET_SPENT):
                key = (spec.name, text)
                turn.refusals[key] = seen = turn.refusals.get(key, 0) + 1
                if seen >= 2:
                    text += REFUSED_AGAIN.format(n=seen, tool=spec.name)
            if self.blind and status != "refused" and assistant_work(text):
                # the blind analysis never sees the assistant's work: the record keeps what the
                # model is sent instead (the guardrail after it would replace it too late)
                await turn.channel.emit(
                    {
                        **base(ev.WITHHELD),
                        **call,
                        "summary": ev.WITHHELD_TEXT,
                        "reason": "blind",
                    }
                )
                status, text, refs = "refused", BLIND_REFUSED, ()
            duration = round((time.monotonic() - started) * 1000)
            discarded = turn.cancelled
            event = {
                **base(ev.TOOL_FINISHED),
                **call,
                "summary": ev.tool_finished_text(title, status, duration, discarded),
                "status": status,
                "duration_ms": duration,
                "sent_sha256": digest(text),
                "sent_bytes": len(text.encode("utf-8")),
                # what the model was sent, whole: it passed ``Disclosure``
                "sent_text": text,
                "reads_outcome": labels.reads_outcome,
                "refs": _refs(refs),
                **(extra or {}),
            }
            if discarded:
                event["discarded"] = True
            elif status == "ran" and spec.ends_turn and who is None:
                turn.ended_by = spec.name
            if status == "refused":  # what the model read, so a refusal is read on the record
                event["refusal"] = text
            await turn.channel.emit(event)
            return text

        if turn.cancelled:  # called after the cancel: it never runs, and the record counts it
            return await finish("refused", CANCELLED)
        if who is not None and await self._over():  # the critic cannot wait on an approval
            return await finish("refused", BUDGET_SPENT)
        waiting_on = None if self.blocked is None else await _settled(self.blocked(spec.name))
        if waiting_on:
            return await finish("refused", f"refused: {waiting_on}", extra={"reason": "deferred"})
        if call_id in turn.unpreviewable:
            reason = turn.unpreviewable.pop(call_id)
            return await finish("refused", f"refused: {reason}", extra={"reason": "preview"})
        if self.phase_now is not None and spec.name in self.phase_now.refused:
            return await finish(
                "refused", self.phase_now.refused[spec.name], extra={"reason": "other_phase"}
            )
        try:
            parsed = schema.params_pydantic_model.model_validate_json(arguments or "{}")
            args, kwargs = schema.to_call_args(parsed)
        except Exception as exc:
            return await finish("failed", _invalid(exc), extra={"reason": "invalid_arguments"})
        again = None
        repeatable = labels.changes_data is None and not labels.decision and spec.asks is None
        if repeatable and not spec.current:
            again = digest([spec.name, given])
            if again in self._ran:  # the same call twice: the first answer, not a second run
                note = {
                    "note": "already ran: this is the result of the same call",
                    "result": self._ran[again],
                }
                return await finish(
                    "ran", json.dumps(note, ensure_ascii=False), extra={"repeated": True}
                )
        if labels.reads_outcome:
            await turn.channel.emit({**base(ev.LOOK_RECORDED), **call, "summary": ev.LOOK_TEXT})
        # any call that runs may change what an earlier read showed, even one run beside it
        self._ran, self._calls = {}, self._calls + 1
        this_call = self._calls
        token = _ANSWER.set(turn.answers.get(call_id))
        caller = _CALLER.set((who or (str(self.role), ""))[0])
        try:
            if inspect.iscoroutinefunction(spec.fn):
                raw = await spec.fn(*args, **kwargs)
            else:
                raw = await asyncio.to_thread(spec.fn, *args, **kwargs)
        except Refused as refused:
            return await finish("refused", f"refused: {refused.reason}")
        except Exception as exc:
            # the message of an exception may quote data: the model, the record and the log get
            # its type, the log also where it was raised, so a failing tool can be found
            error = type(exc).__name__
            where = traceback.extract_tb(exc.__traceback__)[-1]
            logger.warning(
                "tool %s failed: %s at %s:%s", spec.name, error, where.filename, where.lineno
            )
            return await finish("failed", f"the tool failed ({error})", extra={"error": error})
        finally:
            _CALLER.reset(caller)
            _ANSWER.reset(token)
        refs: Sequence[Mapping[str, Any]] = ()
        extra: frozenset[str] = frozenset()
        rows_shown: int | None = None
        if isinstance(raw, Result):
            raw, refs, extra, rows_shown = raw.data, raw.refs, frozenset(raw.words), raw.rows
        # the model may echo its own validated arguments (a key the tool does not take is
        # dropped by the validation) and the words the tool declares
        allowed = spec.words | extra | _strings(parsed.model_dump(mode="json"))
        result_sha256: str | None = None
        try:
            result_sha256 = digest(raw)
            shown = self.disclosure.check(raw, allowed=allowed)
            text = json.dumps(shown, ensure_ascii=False)
        except Exception as exc:
            reason = (
                exc.reason
                if isinstance(exc, Withheld)
                else (f"the result could not be checked ({type(exc).__name__})")
            )
            await turn.channel.emit({**base(ev.WITHHELD), **call, "summary": ev.WITHHELD_TEXT})
            return await finish(
                "withheld",
                f"withheld: {reason}",
                refs=refs,
                extra={"result_sha256": result_sha256},
            )
        if self.blind and assistant_work(shown):
            # never shown, so never kept to answer a twin, and nothing of it on the record:
            # ``finish`` sends the refusal in its place
            return await finish("ran", text)
        turn.shown |= _numbers(text)
        # only the call just made answers its twin, and only if no other call started since
        if again is not None and not labels.reads_outcome and self._calls == this_call:
            self._ran = {again: text}
        turn.titles.append(title)
        await self._progress(turn, spec.name)
        return await finish(
            "ran",
            text,
            refs=refs,
            extra={
                "result_sha256": result_sha256,
                "result": {"cells": _cells(shown)},
                "rows_shown": rows_shown,
            },
        )
