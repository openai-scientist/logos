"""Does the configured model (LOGOS_AGENT_MODEL) return its thoughts? A short turn through the
runtime reports whether a ``ResponseReasoningItem`` came back. Spends quota: marker ``live``, run
by hand; skipped without the settings."""

from __future__ import annotations

import pytest
from test_live import _load_env

from logos_agent import (
    AgentConfig,
    CellDisclosure,
    ConfigError,
    MemoryRecord,
    Runtime,
    build_model,
)

pytestmark = pytest.mark.live


async def test_the_model_returns_its_thoughts_or_says_it_does_not():
    _load_env()
    try:
        config = AgentConfig.from_env()
    except ConfigError as exc:
        pytest.skip(str(exc))
    record = MemoryRecord()
    rt = Runtime(
        model=build_model(config),
        tools=[],
        instructions="Think step by step, then answer with the number only.",
        record=record,
        disclosure=CellDisclosure(),
    )
    # the runtime gives every working agent its plan tool, so the model may call it first
    out = await rt.run("What is 17 * 23?", max_turns=3)
    assert out.status == "done"
    thoughts = record.of_type("agent.reasoning")
    (used,) = record.of_type("usage")
    print(
        f"\nmodel {config.model}: ResponseReasoningItem "
        f"{'returned' if thoughts else 'not returned'} ({len(thoughts)}), "
        f"reasoning_tokens {used['reasoning_tokens']}"
    )
