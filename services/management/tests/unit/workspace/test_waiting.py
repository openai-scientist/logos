"""Who the study waits for, read from the record by code."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from management.workspace import waiting

START = datetime(2026, 12, 24, 14, 0, tzinfo=UTC)


def _row(kind, minute=0.0, **payload):
    payload = {"turn_id": "t", "role": "assistant", **payload}
    return SimpleNamespace(
        kind=kind, payload=payload, workspace_id="w", created_at=START + timedelta(minutes=minute)
    )


def _session(status):
    return SimpleNamespace(id="s", turn_id="t", status=status)


SOON = "2026-12-24T15:00:00+00:00"


@pytest.mark.parametrize(("end", "goes_on", "on", "said"), [
    ({"resume_at": SOON}, True, "me", "The AI service stopped answering"),
    ({"resume_at": SOON, "provider": {"wait_s": 60}}, True, "me", "asked me to pause"),
    # the try did not start (the budget, a restart): only a word goes on, however early it is
    ({}, False, "you", "(The budget is spent): write “continue”"),
    ({"reason": "server_restarted", "resume_at": SOON}, True, "me",
     "The server restarted while I worked"),
    ({"status": "failed"}, False, "you", "My last turn stopped on an error"),
])  # fmt: skip
def test_a_turn_that_ended_early_says_whether_it_goes_on_by_itself(end, goes_on, on, said):
    rows = [_row("turn.finished", **{"status": "interrupted", **end})]
    found = waiting.on_cut(
        rows, [_session("idle")], None, goes_on=goes_on, why="The budget is spent."
    )
    assert found.on == on and said in found.what
    assert bool(found.answer) == (on == "you")  # whoever is waited for has something to answer
