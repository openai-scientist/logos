"""The refinement reserve reads the stage's ``ctx.budget``."""

from types import SimpleNamespace

from logos_engine import TokenBudget

from logos_experiment_design.config import RunConfig
from logos_experiment_design.steps.common import can_refine, refine_reserve


def test_refine_reserve_reads_the_stage_remaining(tmp_path):
    reserve = refine_reserve("REVISE", 100)
    budget = TokenBudget(reserve + 10, name="stage")
    run = SimpleNamespace(
        store=SimpleNamespace(state=SimpleNamespace(refinements=0, profile=None)),
        cfg=RunConfig(task_max_tokens=100, budget=budget),
    )
    assert can_refine(run, "REVISE")
    budget.charge(11)
    assert not can_refine(run, "REVISE")
