"""Who the study waits for, read from the record by code."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from management.workspace import waiting
from management.workspace.design import service

START = datetime(2026, 12, 24, 14, 0, tzinfo=UTC)


def _row(kind, minute=0.0, **payload):
    payload = {"turn_id": "t", "role": "assistant", **payload}
    return SimpleNamespace(
        kind=kind, payload=payload, workspace_id="w", created_at=START + timedelta(minutes=minute)
    )


def _session(status):
    return SimpleNamespace(id="s", turn_id="t", status=status)


def test_a_step_that_takes_long_says_which_why_and_what_comes_next():
    rows = [_row("tool.started", call_id="1", title="Rehearse the plan", why="It shows the errors")]
    found = waiting.on_turn(rows, [_session("running")], "the plan is reviewed")
    early = found.item(START + timedelta(minutes=1))
    late = found.item(START + timedelta(minutes=5))
    assert early["line"] == (
        "Waiting for me: Rehearse the plan. Next: the plan is reviewed."
    ) and not early["long"]  # fmt: skip
    assert "5 minutes so far: It shows the errors. Next:" in late["line"] and late["long"]


def test_only_a_completed_run_is_called_done():
    assert "is done" in waiting.on_ended({"status": "completed", "reason": None}).what
    for status in ("stopped", "failed", "abandoned"):
        said = waiting.on_ended({"status": status, "reason": "I have enough."}).what
        assert "is done" not in said and status in said and "(I have enough)" in said
    assert "(no reason given)" in waiting.on_ended({"status": "stopped", "reason": None}).what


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


def test_a_draft_left_for_a_newer_package_of_its_question_is_not_the_plan():
    def design(name, package, text="Is it dearer?", status="draft"):
        return SimpleNamespace(
            object_id=name, status=status, committed=None, handoff={},
            question=SimpleNamespace(object_id=package, text=text),
        )  # fmt: skip

    old, twin, other, new = (
        design("old", "p1"), design("twin", "p2"), design("other", "p1", "Is it bigger?"),
        design("new", "p2"),
    )  # fmt: skip
    assert service.replaced([old, twin, other, new]) == {"old": "new"}


def test_the_name_of_a_phase_is_not_told_as_what_comes_next():
    met = [{"text": "x", "met": True}]
    walk = [
        {"current": True, "phase": 0, "exit": met, "state": "current", "name": "Intake"},
        {"current": False, "phase": 1, "exit": [], "state": "next", "name": "Understand"},
    ]
    assert waiting.after(walk) is None
