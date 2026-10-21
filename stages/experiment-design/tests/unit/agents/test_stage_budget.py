"""Specialist tasks and the refinement reserve read the stage's ``ctx.budget``."""

from types import SimpleNamespace

from logos_engine import TokenBudget

from logos_experiment_design.agents import tools
from logos_experiment_design.agents.tools import run_specialist
from logos_experiment_design.config import RunConfig
from logos_experiment_design.steps.common import can_refine, refine_reserve
from tests.support.providers import Scripted
from tests.support.stores import store_for


def _spy(monkeypatch):
    seen = []
    real = tools.run_agent_blocking

    def spy(*args, **kwargs):
        seen.append(kwargs["budget"])
        return real(*args, **kwargs)

    monkeypatch.setattr(tools, "run_agent_blocking", spy)
    return seen


def test_task_budget_is_a_child_of_the_stage(tmp_path, monkeypatch):
    seen = _spy(monkeypatch)
    cfg = RunConfig(task_max_tokens=300, budget=TokenBudget(1000, name="stage"))
    run_specialist(
        "design", store_for(tmp_path), Scripted([[("submit", {"markdown": "P"})]]), cfg, {}, []
    )
    (child,) = seen
    assert child.parent is cfg.budget and child.limit == 300
    assert child.used == 5 and cfg.budget.used == 5


def test_a_resumed_task_starts_with_its_journal_tokens(tmp_path, monkeypatch):
    seen = _spy(monkeypatch)
    cfg = RunConfig(task_max_tokens=300, budget=TokenBudget(1000, name="stage"))
    store = store_for(tmp_path)
    task = f"design:{store.state.attempt}:{store.state.stage}:0"
    store.event("provider.response", {"task": task, "tokens": 40})
    run_specialist("design", store, Scripted([[("submit", {"markdown": "P"})]]), cfg, {}, [])
    (child,) = seen
    assert child.used == 45  # 40 from the journal, not charged to the stage again
    assert cfg.budget.used == 5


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
