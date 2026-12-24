"""The core catches each fault a plan can carry, and lets a sound design of every question type
through, its dry run included."""

from __future__ import annotations

import pytest

from logos_design import fill
from logos_design.runfn import source
from tests.seeded_designs import PROCESS, clean_plans, plan_faults, tables
from tests.test_dry_run import _run

TABLE = {"compare_groups": "gpa", "describe": "gpa", "cluster": "gpa", "forecast": "sales"}


@pytest.mark.parametrize("case", plan_faults(), ids=lambda c: c.name)
def test_a_plan_with_a_fault_is_blocked(case):
    assert set(case.build()) == {case.expect}


@pytest.mark.parametrize("design", clean_plans(), ids=lambda d: d[0])
def test_a_sound_design_of_every_question_type_goes_through(design, tmp_path):
    kind, question, data, decisions = design
    filled = fill(question, data, decisions)
    assert {p.code for p in filled.problems if p.blocking} <= PROCESS
    if kind == "explore":  # nothing to run
        return
    protocol = filled.protocol
    untuned = protocol.validation.model_copy(update={"tuning": "none"})
    protocol = protocol.model_copy(update={"validation": untuned})
    dry, _ = _run(tmp_path, protocol, tables()[TABLE.get(kind, "bank")], source(protocol))
    assert dry.status == "passed", [p.message for p in dry.problems]
    assert not [i.code for i in dry.leakage if i.status == "fail"]
