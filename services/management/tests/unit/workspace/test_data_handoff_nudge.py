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


@pytest.mark.parametrize(
    ("phase", "published", "reported", "told"),
    [
        ("handoff", False, False, agent.HANDOFF_ON),
        ("handoff", True, False, agent.REPORT_ON),
        ("handoff", True, True, None),
        ("intake", False, False, agent.GO_ON.format(phase="intake")),
        # the researcher published by hand: after a request was answered, a live agent was sent
        # through every phase again and asked to hand on the same version (bench run c3e1)
        ("intake", True, False, None),
    ],
)
async def test_an_unpublished_handoff_tells_the_agent_to_go_on(
    monkeypatch, phase, published, reported, told
):
    async def is_published(*_args, **_kwargs):
        return published

    monkeypatch.setattr(agent, "jobs_of", lambda _state: _Jobs())

    async def is_reported(*_args):
        return reported

    monkeypatch.setattr(agent, "_published", is_published)
    monkeypatch.setattr(agent, "_reported", is_reported)
    actor = agent.Actor("agent", uuid4(), "assistant:test")
    hanging = agent.hanging_of(
        SimpleNamespace(), uuid4(), actor, lambda: SimpleNamespace(key=phase)
    )
    assert await hanging() == told
