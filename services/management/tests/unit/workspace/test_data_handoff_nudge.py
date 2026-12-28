"""In auto mode the data agent does not end its turn at a handoff that published nothing: a
refusal it read is work left (real-4 ended with no package after one refused handoff)."""

from __future__ import annotations

from contextlib import asynccontextmanager
from types import SimpleNamespace
from uuid import uuid4

import pytest

from management.workspace.data import agent
from management.workspace.phases import GO_ON_OR_SAY


class _Jobs:
    async def run(self, *_args, **_kwargs):
        return []  # nothing proposed and left undecided


@asynccontextmanager
async def _reads(*_args):
    async def get(*_):
        return None

    yield SimpleNamespace(get=get)


@pytest.mark.parametrize(
    ("phase", "published", "reported", "told"),
    [
        ("handoff", False, False, agent.HANDOFF_ON),
        ("handoff", True, False, agent.REPORT_ON),
        ("handoff", True, True, None),
        ("intake", False, False, GO_ON_OR_SAY.format(phase="intake")),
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

    asks = []

    async def still_asks(*_args):
        return asks

    monkeypatch.setattr(agent, "study_reads", _reads)
    monkeypatch.setattr(agent.critic, "still_asks", still_asks)
    monkeypatch.setattr(agent, "_published", is_published)
    monkeypatch.setattr(agent, "_reported", is_reported)
    actor = agent.Actor("agent", uuid4(), "assistant:test")
    hanging = agent.hanging_of(
        SimpleNamespace(), uuid4(), actor, lambda: SimpleNamespace(key=phase)
    )
    assert await hanging() == told
    if told == agent.HANDOFF_ON:  # a weighty point of the critic is work before the handoff
        asks.append("999 is a code")
        assert "999 is a code" in await hanging()


async def test_a_turn_is_told_to_go_on_once_a_phase_and_not_past_where_its_run_stops(monkeypatch):
    """A Run "up to intake" was told to end its turn there, and four times not to."""

    async def no(*_args, **_kwargs):
        return False

    monkeypatch.setattr(agent, "jobs_of", lambda _state: _Jobs())
    monkeypatch.setattr(agent, "_published", no)
    now = SimpleNamespace(key="intake")
    hanging = agent.hanging_of(
        SimpleNamespace(), uuid4(), agent.Actor("agent", uuid4(), "a"), lambda: now, "survey"
    )
    assert "end the turn" in await hanging() and await hanging() is None
    now.key = "survey"
    assert await hanging() is None
