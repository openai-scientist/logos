import pytest
from logos_contract.actions import CATALOGUE
from logos_engine.harness import bound_workspace

from logos_experiment_design.guards import GUARDS, LOCKED, PLAN_CHANGING
from logos_experiment_design.tools import ACTIONS
from tests.support import world


def refusal(ws, name):
    action = ACTIONS.get(name) or CATALOGUE[name]
    with bound_workspace(ws):
        return [reason for guard in GUARDS if (reason := guard(action, {}))]


def test_every_action_of_the_engine_is_guarded_after_the_lock():
    assert set(ACTIONS) | {"experiment_design.define_estimand", "experiment_design.lock_plan"} == (
        PLAN_CHANGING
    )


@pytest.mark.parametrize("name", sorted(PLAN_CHANGING))
def test_after_the_lock_no_action_changes_the_plan(locked, name):
    _, ws = locked
    assert LOCKED in refusal(ws, name)
    assert "deviation for the execution stage" in LOCKED


def test_the_lock_is_refused_while_an_item_is_open(fresh):
    _, ws = fresh
    (reason,) = refusal(ws, "experiment_design.lock_plan")
    assert reason.startswith("these items are not met: estimands:")


def test_the_lock_is_not_refused_when_every_item_is_met(planned):
    _, ws = planned
    assert refusal(ws, "experiment_design.lock_plan") == []
    assert refusal(ws, "experiment_design.set_program") == []


def test_a_locked_plan_cannot_be_locked_again(locked):
    ctx, ws = locked
    assert "error" in world.call(ctx, ws, "lock_plan")
