"""A plan whose design gave a hypothesis no program is refused when the stage reads it, naming
that hypothesis and how to give it one, rather than failing deep in the run once the tree has
spent its budget."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from logos_engine import StepError

from logos_execution import prelude

PROGRAM = {"experiment_id": "H2-main", "family": "logistic_regression"}


def _plan(*programs):
    return SimpleNamespace(
        hypotheses=[{"id": f"H{i + 1}", "program": p} for i, p in enumerate(programs)],
        row_mode="explore",
    )


def test_the_hypotheses_with_no_program_are_named_in_plan_order():
    assert prelude.without_program(_plan({}, PROGRAM, None)) == ["H1", "H3"]
    assert prelude.without_program(_plan(PROGRAM)) == []


def test_a_plan_with_a_hypothesis_without_a_program_is_refused_on_reading(monkeypatch):
    plan = _plan({}, PROGRAM)
    read = iter([SimpleNamespace(), plan])
    monkeypatch.setattr(prelude, "_read", lambda *a, **k: next(read))
    ctx = SimpleNamespace(input=lambda _schema: None)
    with pytest.raises(StepError) as raised:
        prelude.prelude_inputs(ctx, SimpleNamespace())
    assert "gives H1 no program" in str(raised.value)
    assert "design stage" in str(raised.value)
