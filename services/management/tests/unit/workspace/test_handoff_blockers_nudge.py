"""The handoff nudge: open critique blockers are named once per set, so a run does not loop on
asking the researcher for a change they have no screen for."""

from types import SimpleNamespace

import pytest

from management.workspace.data import agent as data_agent


class _Jobs:
    async def run(self, *_args, **_kwargs):
        return []  # no proposed step or feature waits


def _hanging(monkeypatch, phase_key: str, found, published=False):
    monkeypatch.setattr(data_agent, "jobs_of", lambda _state: _Jobs())

    async def blockers(*_args):
        return found

    async def is_published(*_args, **_kwargs):
        return published

    monkeypatch.setattr(data_agent, "_blockers_text", blockers)
    monkeypatch.setattr(data_agent, "_published", is_published)
    monkeypatch.setattr(data_agent, "_reported", is_published)
    phase = lambda: SimpleNamespace(key=phase_key)  # noqa: E731
    return data_agent.hanging_of(None, None, None, phase)


@pytest.mark.asyncio
async def test_open_blockers_in_the_handoff_are_named_once(monkeypatch):
    hanging = _hanging(monkeypatch, "handoff", ("review:1:1,3", "#1 customer_email"))

    told = await hanging()

    assert told is not None and "#1 customer_email" in told
    assert "record_finding_recheck" in told
    assert await hanging() is None  # the same set is not told again


@pytest.mark.asyncio
async def test_without_blockers_only_an_unpublished_handoff_goes_on(monkeypatch):
    assert await _hanging(monkeypatch, "handoff", None, published=True)() is None
    assert await _hanging(monkeypatch, "handoff", None)() == data_agent.HANDOFF_ON


@pytest.mark.asyncio
async def test_before_the_handoff_it_still_goes_on(monkeypatch):
    told = await _hanging(monkeypatch, "verify", ("review:1:1", "#1 x"))()

    assert told == data_agent.GO_ON.format(phase="verify")
