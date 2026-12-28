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
    return SimpleNamespace(id="s", turn_id="t", status=status, design_id=None)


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


@pytest.mark.parametrize(("end", "goes_on", "on", "said"), [
    ({}, True, "me", "The AI service stopped answering"),
    ({"provider": {"resume_at": "2026-12-24T15:00:00+00:00"}}, True, "me", "asked me to pause"),
    # the try did not start (the budget, a restart): only a word goes on, however early it is
    ({}, False, "you", "(The budget is spent): write “continue”"),
    ({"reason": "server_restarted"}, True, "me", "The server restarted while I worked"),
    ({"status": "failed"}, False, "you", "My last turn stopped on an error"),
])  # fmt: skip
def test_a_turn_that_ended_early_says_whether_it_goes_on_by_itself(end, goes_on, on, said):
    rows = [_row("turn.finished", **{"status": "interrupted", **end})]
    found = waiting.on_cut(
        rows, [_session("idle")], None, goes_on=goes_on, why="The budget is spent."
    )
    assert found.on == on and said in found.what
    assert bool(found.answer) == (on == "you")  # whoever is waited for has something to answer


def _answered(answer, *, chosen=False, read=None, known=True, call="1", stop="sesoi"):
    """An answer on the size, as the Question Workspace keeps it: the card, the answer, and the
    decision recorded from it with the size read from their own words (``read``)."""
    return [
        _row("approval.requested", call_id=call, arguments={"stop": stop}),
        _row("approval.decided", call_id=call, answer=answer,
             response="choose" if chosen else "answer"),
        _row("object.committed", data={
            "stop": stop, "subject": "Q1", "choice": answer, "known": known,
            **({"size": {"value": read, "metric": "USD"}} if read else {})}),
    ]  # fmt: skip


@pytest.mark.parametrize(("said", "size", "theirs"), [
    (dict(answer="250 dollars, what filming costs", read=250), 250.0, True),
    (dict(answer="Not 5, use 2", read=2), 5.0, False),
    (dict(answer="Not 5, use 2", read=2), 2.0, True),
    (dict(answer="0,5", read=0.5), 5.0, False),
    (dict(answer="0,5", read=0.5), 0.5, True),
    (dict(answer="không phải 5, lấy 2", read=2), 5.0, False),
    (dict(answer="5 percentage points", read=0.05), 0.05, True),
    # nothing says which number is the size, or the number is not theirs: the assistant's
    (dict(answer="250, or 300"), 250.0, False),
    (dict(answer="as much as a video costs", read=250), 250.0, False),
    (dict(answer="I do not know", read=250, known=False), 250.0, False),
    (dict(answer="250", read=250, stop="goal"), 250.0, False),
    # an option they chose is the answer itself
    (dict(answer="250 USD", chosen=True), 250.0, True),
    (dict(answer="0.05 (5 points)", chosen=True), 0.05, True),
    (dict(answer="2 rather than 5", chosen=True), 5.0, False),
    (dict(answer="500 USD", chosen=True), 5.0, False),
])  # fmt: skip
def test_the_size_is_the_persons_only_when_their_answer_gives_it(said, size, theirs):
    assert service.size_answered(_answered(**said), size) is theirs


def test_the_last_answer_on_the_size_is_the_one_that_counts():
    rows = [*_answered("5", chosen=True), *_answered("2", chosen=True, call="2")]
    assert service.size_answered(rows, 2.0) and not service.size_answered(rows, 5.0)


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
