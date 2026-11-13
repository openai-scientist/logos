"""A run that stops at an open question and starts again asks the same questions in the same order:
the open one once more, and none that was answered twice."""

from __future__ import annotations

import pytest
from logos_engine.testing.harness import keys

from tests.flow.test_dataset_engine import POLICY, _tick, create_inputs, start


async def _answered_headers(h, run, stop_at: int | None = None) -> tuple[list[str], str | None]:
    """The header of every question the run asks, each answered with its recommended option, until
    the run ends. With ``stop_at`` the walk ends at the open question of that position, unanswered:
    its header is the second value."""
    seen: list[str] = []
    for _ in range(900):
        state = await h.state(run)
        if state["phase"] in ("published", "failed", "cancelled"):
            assert state["phase"] == "published", state
            return seen, None
        if state["phase"] == "paused":  # the process came back: the run waits to be resumed
            resumed = await h.resume(run, keys())
            assert resumed.status_code == 200, resumed.text
        if state["phase"] == "awaiting_researcher":
            gate = state["open_gate"]
            if stop_at is not None and len(seen) == stop_at:
                return seen, gate["header"]
            seen.append(gate["header"])
            ids = [o["option_id"] for o in gate["options"]]
            chosen = "approve" if "approve" in ids else gate["default_option_id"]
            answered = await h.answer(run, gate["gate_id"], action="answer", option_id=chosen)
            assert answered.status_code == 200, answered.text
        await _tick()
    pytest.fail(f"the run did not end after {seen}: {state['phase']}")


async def test_a_run_started_again_at_each_open_question_asks_the_rest_in_the_same_order(tmp_path):
    h, _ = await start(tmp_path / "whole")
    async with h:
        run = await h.create("light", inputs=create_inputs(h), permission_policy=POLICY)
        questions, _ = await _answered_headers(h, run)
    assert len(questions) >= 3 and questions[:2] == ["Audience", "Outcome"]  # control: a real walk

    for position in range(len(questions)):
        h, _ = await start(tmp_path / f"stopped-at-{position}")
        async with h:
            run = await h.create("light", inputs=create_inputs(h), permission_policy=POLICY)
            before, open_one = await _answered_headers(h, run, stop_at=position)
            assert before == questions[:position], position
            assert open_one == questions[position], position
            h = await h.restart(killed=True)  # the process dies with the question open
            after, _ = await _answered_headers(h, run)
        # the open question comes back once, then the rest, and nothing answered is asked again
        assert after == questions[position:], position
