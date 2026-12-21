"""While the question's review waits on the researcher's next round, the agent is told once and
the turn may end, instead of being told to go on until the nudges run out."""

import pytest

from management.workspace.question import settle as question_settle


def _hook(monkeypatch, waits, inner=None):
    async def review_waits(*_args):
        return waits

    monkeypatch.setattr(question_settle, "review_waits", review_waits)
    return question_settle.waiting_on_review(None, None, inner)


@pytest.mark.asyncio
async def test_a_stale_review_is_told_once(monkeypatch):
    hook = _hook(monkeypatch, True, inner=lambda: "go on")

    assert await hook() == question_settle.REVIEW_WAITS
    assert await hook() is None  # the turn may end now


@pytest.mark.asyncio
async def test_without_a_stale_review_the_inner_hook_decides(monkeypatch):
    async def inner():
        return "go on"

    assert await _hook(monkeypatch, False, inner=inner)() == "go on"
    assert await _hook(monkeypatch, False)() is None


@pytest.mark.asyncio
async def test_a_failed_check_does_not_break_the_turn(monkeypatch):
    async def broken(*_args):
        raise RuntimeError("no record")

    monkeypatch.setattr(question_settle, "review_waits", broken)
    hook = question_settle.waiting_on_review(None, None, lambda: "go on")

    assert await hook() == "go on"


@pytest.mark.asyncio
async def test_spent_rounds_are_told_how_to_finish(monkeypatch):
    hook = _hook(monkeypatch, question_settle.ROUNDS_SPENT, inner=lambda: "go on")

    assert await hook() == question_settle.ROUNDS_SPENT
    assert "record_finding_recheck" in question_settle.ROUNDS_SPENT
    assert await hook() is None
