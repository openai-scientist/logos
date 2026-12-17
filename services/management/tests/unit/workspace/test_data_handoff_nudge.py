"""In auto mode the data agent does not end its turn at a handoff that published nothing: a
refusal it read is work left (real-4 ended with no package after one refused handoff)."""

from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

import pytest

from management.workspace.data import agent


class _Jobs:
    async def run(self, *_args, **_kwargs):
        return []  # nothing proposed and left undecided


@pytest.mark.parametrize(("published", "told"), [(False, agent.HANDOFF_ON), (True, None)])
async def test_an_unpublished_handoff_in_auto_mode_tells_the_agent_to_go_on(
    monkeypatch, published, told
):
    async def is_published(*_args):
        return published

    monkeypatch.setattr(agent, "jobs_of", lambda _state: _Jobs())
    monkeypatch.setattr(agent, "_published", is_published)
    actor = agent.Actor("agent", uuid4(), "assistant:test")
    hanging = agent.hanging_of(
        SimpleNamespace(), uuid4(), actor, "auto", lambda: SimpleNamespace(key="handoff")
    )
    assert await hanging() == told


async def test_together_mode_leaves_the_end_of_the_turn_to_the_researcher(monkeypatch):
    monkeypatch.setattr(agent, "jobs_of", lambda _state: _Jobs())
    actor = agent.Actor("agent", uuid4(), "assistant:test")
    hanging = agent.hanging_of(
        SimpleNamespace(), uuid4(), actor, "together", lambda: SimpleNamespace(key="handoff")
    )
    assert await hanging() is None
