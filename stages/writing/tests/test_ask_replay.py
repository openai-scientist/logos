"""A step that runs again after a pause reads its finished model calls from their logs. A call that
ended at a limit gave no accepted answer; the step goes on with the best answer the model gave
(the one with the fewest problems), so the replay must find that same answer, not end the step."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from logos_engine import AgentResult, StepError, Trace
from pydantic import BaseModel

from logos_writing.steps import common


class Out(BaseModel):
    text: str


def _ctx():
    return SimpleNamespace(
        settings=SimpleNamespace(repairs=1, call_max_tokens=100), step_key="axis"
    )


def _stopped(rejected):
    return AgentResult(
        output=None,
        stopped="tokens",
        trace=Trace(),
        problems=["x"],
        reason="token limit 200000 reached",
        rejected=rejected,
    )


@pytest.fixture
def replayed(monkeypatch):
    calls: list[str] = []

    def answer(results):
        def run(ctx, name, **kwargs):
            calls.append(name)
            return results[len(calls) - 1]

        monkeypatch.setattr(common, "run_call_blocking", run)
        monkeypatch.setattr(common, "with_notes", lambda ctx, system, task: (system, task))
        monkeypatch.setattr(common, "progress", lambda *a, **k: None)
        return calls

    return answer


def test_a_replayed_call_that_stopped_at_its_limit_ends_on_the_best_answer_it_logged(replayed):
    calls = replayed(
        [
            _stopped([(Out(text="first"), ["p1", "p2", "p3"]), (Out(text="second"), ["p1"])]),
            _stopped([(Out(text="third"), ["p1", "p2"])]),
        ]
    )
    out, left = common.ask(
        _ctx(), "statements-0", role="stage", system="s", task={}, schema=Out, check=lambda o, f: []
    )
    assert calls == ["statements-0", "statements-0-again"]
    assert (out, left) == (Out(text="second"), ["p1"])


def test_a_replayed_call_with_nothing_logged_still_says_the_model_gave_no_answer(replayed):
    replayed([_stopped([]), _stopped([])])
    with pytest.raises(StepError, match="no usable answer"):
        common.ask(
            _ctx(),
            "statements-0",
            role="stage",
            system="s",
            task={},
            schema=Out,
            check=lambda o, f: [],
        )
