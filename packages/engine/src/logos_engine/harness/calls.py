"""The calls of a stage that are one model call, not an agent: a declared call.

A stage declares each such call once (``CallSpec``): its name, the hard rules of its answer
(``ToolRule``), what code does when the call fails and how long it may take. The system prompt is
built from the same rule list that checks the answer, so the words the model reads and the checks
code runs cannot differ: a caller that gives no ``Finish.validate`` gets every rule checked on the
answer by the harness itself. Every call emits one event of the same shape, ``<engine_key>.agent.
call``, with the result of the check, whether the words of code stood in its place (``fallback``),
whether it ran out of time (``timeout``) and the milliseconds it took, and one ``<engine_key>.span``
of kind ``call`` with how it ended.

The time limit of a call goes down to the model client (``deadline_at``, on the caller's clock): the
HTTP request is cut and its slot in the process's call limiter is freed, not only the wait of the
caller. A call with
no limit of its own takes the stage's ``Budgets.call_s`` when the stage enforces its budgets.

A call that fails or runs out of time returns ``None``: the caller keeps the words of code and the
run goes on. A provider outage does the same for an ``optional`` call; for any other call it
propagates, as it does from ``run_call``, so the runner pauses the run instead of hiding the outage
behind the words of code.

``Budgets`` holds the time limits a stage declares: of the stage, of the wait for the first question
and for the one after each answer, and of a call and of a task of an agent. A limit that is not set
is no limit.

``FanOut`` runs one declared call for each of many items, a bounded number at a time, each with its
share of the token budget and its own span.
"""

from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import Awaitable, Callable, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Any

from logos_engine.agent import AgentResult, Finish, _blocking, _emit_quietly, run_call
from logos_engine.framing import RULE
from logos_engine.harness.rules import HarnessRule
from logos_engine.harness.timing import emit_span
from logos_engine.harness.tool_rules import ACCEPTED, ToolRule, describe, violations
from logos_engine.provider import CallDeadline, ProviderError, ServiceUnavailable

REJECTED = "rejected"  # the value of ``check`` of a call that gave no answer that passed
PROVIDER_UNAVAILABLE = "provider_unavailable"  # the span result of a call the provider failed
TIMEOUT = "timeout"
FALLBACK = "fallback"

#: The time limit of a call that declares none, while a stage enforces its ``Budgets.call_s``.
call_limit: ContextVar[float | None] = ContextVar("harness_call_limit", default=None)


@dataclass(frozen=True)
class Budgets:
    """The time limits of a stage in seconds; ``None`` sets no limit."""

    stage_s: float | None = None
    first_question_s: float | None = None
    after_answer_s: float | None = None
    call_s: float | None = None
    task_s: float | None = None


@dataclass(frozen=True)
class CallSpec:
    """One declared call: its name, the hard rules of its answer, what code does when it fails,
    its time limit and whether the stage goes on when the provider fails (``optional``)."""

    name: str
    rules: Sequence[ToolRule | HarnessRule]
    fallback: str  # what code does when no answer passes, in one sentence
    timeout_s: float | None = None
    #: True: a provider outage ends in the words of code, as a rejected answer does. False: the
    #: outage propagates and the runner pauses the run.
    optional: bool = True


def system_of(spec: CallSpec, prose: str) -> str:
    """The system prompt: the prose of the stage, every rule of the call word for word, and the
    rule that frames what a model reads."""
    return f"{describe(prose, spec.rules)}\n\n{RULE}"


def _self_checked(spec: CallSpec, finish: Finish[Any]) -> Finish[Any]:
    """``finish`` with every rule of the call checked on the answer, after the caller's own check,
    when the caller gives no ``validate`` of its own. A problem comes back to the model with the
    rule's fix."""
    if finish.validate is not None or not spec.rules:
        return finish
    own = finish.check

    def check(output: Any, trace: Any) -> list[str]:
        found = list(own(output, trace))
        found += [f"{problem} ({rule.fix})" for rule, problem in violations(spec.rules, output)]
        return found

    return replace(finish, check=check)


def _watched(finish: Finish[Any], seen: list[str]) -> Finish[Any]:
    """``finish`` that also keeps in ``seen`` the problems of every answer it rejects, so a call
    cut at its time limit still says what its earlier tries broke."""
    check = finish.check
    validate = finish.validate

    def watch_check(output: Any, trace: Any) -> list[str]:
        found = check(output, trace)
        seen.extend(found)
        return found

    if validate is None:
        return replace(finish, check=watch_check)

    async def watch_validate(raw: dict[str, Any], trace: Any) -> Any:
        checked = validate(raw, trace)
        output, found = await checked if inspect.isawaitable(checked) else checked
        seen.extend(found)
        return output, found

    return replace(finish, check=watch_check, validate=watch_validate)


def _event(
    ctx: Any,
    spec: CallSpec,
    result: AgentResult[Any] | None,
    ms: int,
    ended: str | None,
    earlier: Sequence[str] = (),
) -> None:
    """The ``agent.call`` event and the span of one call. ``ended`` names a call that ended
    without an answer for a reason other than a rejected answer (``timeout``, a provider
    outage). ``earlier`` holds the problems of the tries before a timeout."""
    answered = result is not None and result.output is not None
    timeout = ended == TIMEOUT
    payload = {
        "call": spec.name,
        "check": ACCEPTED if answered else REJECTED,
        "fallback": not answered,
        "timeout": timeout,
        "ms": ms,
    }
    if not answered and (why := (result.problems if result is not None else None) or earlier):
        # why the words of code stood in place: the rules the last try broke, or on a timeout
        # the rules the tries before it broke
        payload["problems"] = [p[:300] for p in list(why)[:6]]
    if result is not None and result.trace.dropped:
        payload["dropped"] = [p[:300] for p in result.trace.dropped[:6]]
    summary = f"{spec.name}: {payload['check']}{' (timeout)' if timeout else ''}"
    try:
        _emit_quietly(ctx, f"{ctx.engine_key}.agent.call", payload, summary)
    except AttributeError:  # a context with no engine to speak for
        return
    emit_span(ctx, "call", spec.name, ms, result=ACCEPTED if answered else (ended or FALLBACK))


def _limit(spec: CallSpec) -> float | None:
    return spec.timeout_s if spec.timeout_s else call_limit.get()


async def call(
    ctx: Any, spec: CallSpec, *, system: str, whole: bool = False, **kwargs: Any
) -> AgentResult[Any] | None:
    """The declared call ``spec``; ``None`` when no model answers, no answer passes its rules or it
    runs out of time. ``kwargs`` are those of ``run_call`` (role, task, finish, repairs...).

    ``whole`` is for a call whose caller keeps the valid part of a rejected try or must end on a
    failed model: it returns the result even when no answer passed, ``None`` only when time ran
    out, and a provider outage propagates as it does from ``run_call``."""
    started = time.monotonic()
    result: AgentResult[Any] | None = None
    ended: str | None = None
    limit = _limit(spec)
    tried: list[str] = []
    if "finish" in kwargs:
        kwargs["finish"] = _watched(_self_checked(spec, kwargs["finish"]), tried)
    if limit:
        # the client cuts its request at the limit and frees its slot, on the clock of the wait
        # below (its wait for a slot included), so the caller never gives up on a request that
        # still holds a slot; the wait below also ends the call for a client that cannot cut
        kwargs["call_options"] = {
            **(kwargs.get("call_options") or {}),
            "deadline_sec": limit,
            "deadline_at": time.monotonic() + limit,
        }
    try:
        running = run_call(ctx, spec.name, system=system_of(spec, system), **kwargs)
        result = await (asyncio.wait_for(running, limit) if limit else running)
    except TimeoutError:
        ended = TIMEOUT
    except (ProviderError, ServiceUnavailable):
        _event(ctx, spec, None, _ms(started), PROVIDER_UNAVAILABLE)
        if whole or not spec.optional:
            raise
        return None
    if result is not None and isinstance(result.error, CallDeadline):
        ended = TIMEOUT
    _event(ctx, spec, result, _ms(started), ended, tried)
    if ended == TIMEOUT:
        return None
    if whole:
        return result
    return result if result is not None and result.output is not None else None


def _ms(started: float) -> int:
    return int((time.monotonic() - started) * 1000)


def call_blocking(
    ctx: Any, spec: CallSpec, *, system: str, whole: bool = False, **kwargs: Any
) -> AgentResult[Any] | None:
    """``call`` for a sync step (run in a worker thread); never call it from async code."""
    running = call(ctx, spec, system=system, whole=whole, **kwargs)
    return _blocking(ctx, running)  # type: ignore[arg-type]


@dataclass(frozen=True)
class FanOut:
    """One declared call made for each of many items: ``build(item)`` gives the keyword arguments
    of ``call`` for that item (its task, finish and key). At most ``concurrency`` calls run at once
    (the stage's setting of that name, read from ``ctx.settings`` when it is a string), and each
    call may spend ``share`` of the budget left when the fan-out first starts, split evenly
    (a rerun of the step keeps it)."""

    call: CallSpec
    build: Callable[[Any], dict[str, Any]]
    concurrency: int | str = 4
    share: float = 1.0


def _width(ctx: Any, concurrency: int | str) -> int:
    if isinstance(concurrency, str):
        concurrency = int(getattr(getattr(ctx, "settings", None), concurrency, 1))
    return max(1, concurrency)


def _share_each(ctx: Any, spec: FanOut, count: int) -> int | None:
    """The tokens each item may spend: ``share`` of the budget left when the fan-out first
    started, split evenly. A host that keeps the step's state saves it then, so a rerun of the
    step after a pause gives each item the same share, whatever the budget has left by then.
    ``None`` for a host with no budget."""
    left = getattr(getattr(ctx, "budget", None), "remaining", None)
    if not isinstance(left, int):
        return None
    claim = getattr(ctx, "claim_key", None)
    load = getattr(ctx, "load_step_state", None)
    save = getattr(ctx, "save_agent_state", None)
    key = claim(f"fanout-{spec.call.name}") if callable(claim) else None
    if key is not None and callable(load):
        saved = load(key)
        if saved is not None and isinstance(saved.get("each"), int):
            return saved["each"]
    each = max(1, int(left * spec.share / count))
    if key is not None and callable(save):
        save(key, {"each": each})
    return each


async def fan_out(
    ctx: Any, spec: FanOut, items: Sequence[Any], *, system: str
) -> list[AgentResult[Any] | None]:
    """The answer of the declared call for each item, in the order of ``items`` (``None`` where
    ``call`` gives none). Each call runs under the process's call limiter like any other and
    emits its own span of kind ``fanout`` beside the span of the call."""
    if not items:
        return []
    gate = asyncio.Semaphore(_width(ctx, spec.concurrency))
    each = _share_each(ctx, spec, len(items))

    async def one(index: int, item: Any) -> AgentResult[Any] | None:
        queued = time.monotonic()
        async with gate:
            waited = _ms(queued)
            started = time.monotonic()
            kwargs = dict(spec.build(item))
            if each is not None:
                kwargs["max_tokens"] = min(kwargs.get("max_tokens", each), each)
            outcome = "error"
            try:
                found = await call(ctx, spec.call, system=system, **kwargs)
                outcome = ACCEPTED if found is not None else FALLBACK
                return found
            finally:
                emit_span(
                    ctx,
                    "fanout",
                    f"{spec.call.name}[{index}]",
                    _ms(started),
                    result=outcome,
                    queued_ms=waited,
                )

    return list(await asyncio.gather(*(one(i, item) for i, item in enumerate(items))))


def fan_out_blocking(
    ctx: Any, spec: FanOut, items: Sequence[Any], *, system: str
) -> list[AgentResult[Any] | None]:
    """``fan_out`` for a sync step (run in a worker thread); never call it from async code."""
    running: Awaitable[Any] = fan_out(ctx, spec, items, system=system)
    return _blocking(ctx, running)  # type: ignore[arg-type]
