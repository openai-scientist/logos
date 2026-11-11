"""The calls of a stage that are one model call, not an agent: a declared call.

A stage declares each such call once (``CallSpec``): its name, the hard rules of its answer
(``ToolRule``), what code does when the call fails and how long it may take. The system prompt is
built from the same rule list that checks the answer, so the words the model reads and the checks
code runs cannot differ. Every call emits one event of the same shape, ``<engine_key>.agent.call``,
with the result of the check, whether the words of code stood in its place (``fallback``), whether
it ran out of time (``timeout``) and the milliseconds it took. A call that fails or runs out of
time returns ``None``: the caller keeps the words of code and the run goes on.

``Budgets`` holds the time limits a stage declares: of the stage, of the wait for the first question
and for the one after each answer, and of a call and of a task of an agent. A limit that is not set
is no limit.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from logos_engine.agent import AgentResult, _blocking, _emit_quietly, run_call
from logos_engine.framing import RULE
from logos_engine.harness.tool_rules import ACCEPTED, ToolRule, describe
from logos_engine.provider import ProviderError, ServiceUnavailable

REJECTED = "rejected"  # the value of ``check`` of a call that gave no answer that passed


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
    the object it reads (empty for none) and its time limit."""

    name: str
    rules: Sequence[ToolRule]
    fallback: str  # what code does when no answer passes, in one sentence
    view: str = ""
    timeout_s: float | None = None


def system_of(spec: CallSpec, prose: str) -> str:
    """The system prompt: the prose of the stage, every rule of the call word for word, and the
    rule that frames what a model reads."""
    return f"{describe(prose, spec.rules)}\n\n{RULE}"


def _event(
    ctx: Any, spec: CallSpec, result: AgentResult[Any] | None, ms: int, timeout: bool
) -> None:
    answered = result is not None and result.output is not None
    payload = {
        "call": spec.name,
        "check": ACCEPTED if answered else REJECTED,
        "fallback": not answered,
        "timeout": timeout,
        "ms": ms,
    }
    summary = f"{spec.name}: {payload['check']}{' (timeout)' if timeout else ''}"
    try:
        _emit_quietly(ctx, f"{ctx.engine_key}.agent.call", payload, summary)
    except AttributeError:  # a context with no engine to speak for
        return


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
    timeout = False
    try:
        running = run_call(ctx, spec.name, system=system_of(spec, system), **kwargs)
        result = await (asyncio.wait_for(running, spec.timeout_s) if spec.timeout_s else running)
    except TimeoutError:
        timeout = True
    except (ProviderError, ServiceUnavailable):
        _event(ctx, spec, None, int((time.monotonic() - started) * 1000), False)
        if whole:
            raise
        return None
    _event(ctx, spec, result, int((time.monotonic() - started) * 1000), timeout)
    if whole:
        return result
    return result if result is not None and result.output is not None else None


def call_blocking(
    ctx: Any, spec: CallSpec, *, system: str, whole: bool = False, **kwargs: Any
) -> AgentResult[Any] | None:
    """``call`` for a sync step (run in a worker thread); never call it from async code."""
    running = call(ctx, spec, system=system, whole=whole, **kwargs)
    return _blocking(ctx, running)  # type: ignore[arg-type]
