"""Test double: a model call host for a hand-built ``StageContext`` (no engine run)."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from logos_engine import (
    AgentResult,
    MemoryLogStore,
    StandaloneHost,
    TokenBudget,
    UsageMeter,
    run_call,
)


def standalone_call(
    llm: Any, logs: MemoryLogStore | None = None
) -> Callable[..., Awaitable[AgentResult[Any]]]:
    """``StageContext.call`` over a standalone host. A new host over the same ``logs`` is a rerun
    of the step: it replays what the logs hold."""
    host = StandaloneHost(
        llm,
        budget=TokenBudget(10**9, name="test"),
        usage=UsageMeter(),
        logs=logs or MemoryLogStore(),
    )

    async def call(name: str, **kwargs: Any) -> AgentResult[Any]:
        return await run_call(host, name, **kwargs)

    return call
