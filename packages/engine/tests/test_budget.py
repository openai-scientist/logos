"""The token budget tree (logos_engine.budget) and its guard on model calls."""

import pytest
from logos_contract import ModelConfig, ModelRole

from logos_engine import UsageMeter
from logos_engine.budget import BudgetExhausted, StageCapReached, TokenBudget
from logos_engine.context import BudgetGuard
from logos_engine.testing import FakeLLMFactory


def test_charge_reaches_every_ancestor():
    root = TokenBudget(1000, name="stage")
    task = root.child("task", 500)
    agent = task.child("agent", 200)
    agent.charge(40)
    assert (agent.used, task.used, root.used) == (40, 40, 40)
    assert (agent.remaining, task.remaining, root.remaining) == (160, 460, 960)
    task.charge(10)
    assert (agent.used, task.used, root.used) == (40, 50, 50)


def test_resumed_child_counts_its_tokens_for_itself_only():
    root = TokenBudget(1000, name="stage")
    root.charge(300)  # the stage's persisted usage already holds the journal's tokens
    task = root.child("task", 500, used=200)
    assert (task.used, root.used) == (200, 300)
    assert task.remaining == 300


def test_a_last_token_call_runs_and_the_next_is_refused():
    root = TokenBudget.stage_root(100, 5000)
    root.ensure_open()
    root.charge(100)
    assert root.exhausted and not root.over
    with pytest.raises(StageCapReached):
        root.ensure_open()
    run = TokenBudget.stage_root(5000, 10)
    run.charge(11)
    assert run.over and run.remaining == 0
    with pytest.raises(BudgetExhausted):
        run.ensure_open()


def test_a_stage_cap_of_zero_leaves_the_run_budget_the_only_ceiling():
    root = TokenBudget.stage_root(0, 100)
    assert (root.limit, root.binding) == (100, "run")
    root.charge(100)
    with pytest.raises(BudgetExhausted):
        root.ensure_open()


def _client(root, tokens=(10, 5)):
    usage = UsageMeter(budget=root)
    config = ModelConfig(provider="openai_compatible", model="m")
    return FakeLLMFactory(tokens=tokens)(ModelRole.stage, config, usage), usage


def test_the_guard_refuses_a_call_once_the_root_is_exhausted():
    root = TokenBudget.stage_root(5000, 20)
    client, usage = _client(root)
    guarded = BudgetGuard(client, root)
    assert guarded.complete("one") == "ok"  # 20 tokens left: runs, spends 15
    assert guarded.complete("two") == "ok"  # 5 left: still runs, ends at 30
    assert usage.total == 30 and root.used == 30
    with pytest.raises(BudgetExhausted):
        guarded.complete("three")


def test_the_guard_raises_the_stage_cap_error_when_the_stage_limit_binds():
    root = TokenBudget.stage_root(10, 5000)
    client, _ = _client(root)
    guarded = BudgetGuard(client, root)
    guarded.complete("one")
    with pytest.raises(StageCapReached):
        guarded.complete("two")


def test_the_budget_is_charged_fresh_input_and_output_and_never_unmeasured_usage():
    root = TokenBudget(1000, name="stage")
    usage = UsageMeter(budget=root)
    usage.add("stage", 100, 20, 60)
    # the usage keeps what the provider billed; the budget takes only what was not cached
    assert usage.total == 120 and root.used == 60
    assert usage.snapshot()["stage"] == {
        "input_tokens": 100,
        "output_tokens": 20,
        "cached_tokens": 60,
    }
    usage.assume("stage", 500, "max_tokens")
    assert usage.total == 620 and usage.assumed == 500 and root.used == 60
