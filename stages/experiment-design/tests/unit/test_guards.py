import pytest
from logos_contract.actions import CATALOGUE, ActionGroup
from logos_engine.harness import bound_workspace

from logos_experiment_design.guards import GUARDS, LOCKED, PLAN_CHANGING
from logos_experiment_design.tools import ACTIONS
from tests.support import world


def refusal(ws, name):
    action = ACTIONS.get(name) or CATALOGUE[name]
    with bound_workspace(ws):
        return [reason for guard in GUARDS if (reason := guard(action, {}))]


@pytest.mark.parametrize("name", sorted(PLAN_CHANGING))
def test_after_the_lock_no_action_changes_the_plan(locked, name):
    _, ws = locked
    assert LOCKED in refusal(ws, name)
    assert "deviation for the execution stage" in LOCKED


def test_only_the_researcher_reopens_a_lock_and_then_the_plan_may_change():
    ctx, ws = world.filled("lock")
    assert world.lock(ctx, ws).get("ok")
    reopen = "experiment_design.reopen_lock"
    assert ACTIONS[reopen].group is ActionGroup.pinned  # S4: the call waits for the researcher
    assert refusal(ws, reopen) == []
    assert LOCKED in refusal(ws, "experiment_design.change_family")  # positive control
    result = world.call(ctx, ws, "reopen_lock", change="the population must leave out a site")
    assert result.get("ok") and ws.get("lock") is None
    assert LOCKED not in refusal(ws, "experiment_design.change_family")
    assert refusal(ws, reopen) == ["the plan is not locked: nothing to reopen"]


def test_the_lock_is_refused_while_an_item_is_open(fresh):
    _, ws = fresh
    (reason,) = refusal(ws, "experiment_design.lock_plan")
    assert reason.startswith("the lock needs an estimand of each hypothesis")


def test_the_lock_is_not_refused_when_every_item_is_met(planned):
    _, ws = planned
    assert refusal(ws, "experiment_design.lock_plan") == []
    assert refusal(ws, "experiment_design.change_family") == []


def test_a_locked_plan_cannot_be_locked_again(locked):
    ctx, ws = locked
    assert "error" in world.call(ctx, ws, "lock_plan")
