"""The token budget tree (logos_engine.budget) and its guard on model calls."""

import pytest
from logos_contract import ModelConfig, ModelRole

from logos_engine import UsageMeter
from logos_engine.budget import BudgetExhausted, StageCapReached, TokenBudget
from logos_engine.context import BudgetGuard
from logos_engine.structured import CallFailed, ask
from logos_engine.testing import FakeLLMFactory


def test_child_limit_is_min_of_cap_and_parent_remaining():
    root = TokenBudget(1000, name="stage")
    root.charge(700)
    assert root.child("big", 5000).limit == 300
    assert root.child("small", 100).limit == 100


def test_charge_reaches_every_ancestor():
    root = TokenBudget(1000, name="stage")
    task = root.child("task", 500)
    agent = task.child("agent", 200)
    agent.charge(40)
    assert (agent.used, task.used, root.used) == (40, 40, 40)
    assert (agent.remaining, task.remaining, root.remaining) == (160, 460, 960)
    task.charge(10)
    assert (agent.used, task.used, root.used) == (40, 50, 50)


def test_remaining_follows_the_parent_as_it_is_spent():
    root = TokenBudget(100, name="stage")
    task = root.child("task", 90)
    root.charge(80)
    assert task.remaining == 20  # the parent's room binds, though the task used nothing


def test_resumed_child_counts_its_tokens_for_itself_only():
    root = TokenBudget(1000, name="stage")
    root.charge(300)  # the stage's persisted usage already holds the journal's tokens
    task = root.child("task", 500, used=200)
    assert (task.used, root.used) == (200, 300)
    assert task.remaining == 300


def test_binding_is_the_smaller_limit():
    assert TokenBudget.stage_root(2_000_000, 500_000).binding == "run"
    assert TokenBudget.stage_root(2_000_000, 500_000).limit == 500_000
    assert TokenBudget.stage_root(1_000, 500_000).binding == "stage"
    assert TokenBudget.stage_root(1_000, 1_000).binding == "run"  # a tie goes to the run
    root = TokenBudget.stage_root(1_000, 5_000)
    assert root.child("task", 10).binding == "stage"  # a child answers for its root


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


def test_the_guard_keeps_the_signature_and_attributes_of_the_client():
    import inspect

    root = TokenBudget(100, name="stage")
    client, _ = _client(root)
    guarded = BudgetGuard(client, root)
    assert list(inspect.signature(guarded.complete).parameters) == ["prompt", "tools"]
    assert guarded.role is ModelRole.stage


def test_usage_meter_total_is_input_plus_output_and_cached_is_part_of_input():
    root = TokenBudget(1000, name="stage")
    usage = UsageMeter(budget=root)
    usage.add("stage", 100, 20, 60)
    assert usage.total == 120 and root.used == 120
    assert usage.snapshot()["stage"] == {
        "input_tokens": 100,
        "output_tokens": 20,
        "cached_tokens": 60,
    }


def test_ask_stops_on_an_exhausted_budget_before_calling():
    class Never:
        def complete(self, messages, tools):
            raise AssertionError("must not be called")

    root = TokenBudget(10, name="task")
    root.charge(10)
    with pytest.raises(CallFailed):
        ask(Never(), [], {"type": "object", "properties": {"a": {}}}, budget=root)


def test_ask_does_not_swallow_the_stage_budget_errors():
    class Refusing:
        def complete(self, messages, tools):
            raise BudgetExhausted("used up")

    with pytest.raises(BudgetExhausted):
        ask(Refusing(), [], {"type": "object", "properties": {"a": {}}})
