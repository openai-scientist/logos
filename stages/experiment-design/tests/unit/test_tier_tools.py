"""lock_covariates, rehearse and choose_model_form as the agent calls them, and the way the lock
waits for them."""

import pytest
from logos_contract.actions import CATALOGUE
from logos_engine.harness import Actor, bound_workspace

from logos_experiment_design import items, tiered_lock
from logos_experiment_design.guards import GUARDS
from logos_experiment_design.tools import ACTIONS
from logos_experiment_design.tools.lock import lock_refusal
from logos_experiment_design.workspace import mapping, put
from tests.support import world
from tests.support.world import call


@pytest.fixture
def waiting(tmp_path):
    """Every item met, the researcher's two questions answered, no tier called."""
    ctx, ws = world.world(tmp_path)
    world.fill(ctx, ws, until="covariate_lock")
    return ctx, ws


def test_the_tools_are_declared_actions_of_the_stage():
    for name in ("lock_covariates", "rehearse", "choose_model_form"):
        assert f"experiment_design.{name}" in ACTIONS


def test_the_lock_names_the_first_tool_to_call_when_no_tier_was_called(waiting):
    ctx, ws = waiting
    assert "lock_covariates" in lock_refusal(ws)
    assert "lock_covariates" in items.check_lock(ws).reason
    result = call(ctx, ws, "lock_plan")
    assert "lock_covariates" in result["error"] and ws.get("lock") is None


def test_the_lock_waits_for_a_rehearsal_after_the_covariate_lock(waiting):
    ctx, ws = waiting
    assert call(ctx, ws, "lock_covariates")["ok"]
    assert "rehearse" in lock_refusal(ws)
    assert call(ctx, ws, "rehearse")["ok"]
    assert lock_refusal(ws) is None  # the model form is optional
    assert call(ctx, ws, "lock_plan")["ok"]


def test_the_scripted_order_locks_the_plan(waiting):
    ctx, ws = waiting
    locked = call(ctx, ws, "lock_covariates")
    assert locked["ok"] and set(locked["covariates"]) == {"H1", "H2", "H3"}
    rehearsed = call(ctx, ws, "rehearse")
    assert rehearsed["ok"] and set(rehearsed["rehearsed"]) == {"H1", "H2", "H3"}
    for shown in rehearsed["rehearsed"].values():
        assert shown["permutations"] == 20
        assert "estimate" not in shown and "p_value" not in shown
    for form in world.MODEL_FORMS:
        assert call(ctx, ws, "choose_model_form", **form)["ok"]
    assert call(ctx, ws, "lock_plan")["ok"] and ws.get("lock") is not None


def test_a_rehearsal_before_the_covariate_lock_is_refused(waiting):
    ctx, ws = waiting
    assert call(ctx, ws, "rehearse")["error"] == tiered_lock.TIER_ONE_FIRST
    assert mapping(ws, tiered_lock.REHEARSALS) == {}


def test_the_model_form_is_refused_before_the_covariate_lock(waiting):
    ctx, ws = waiting
    result = call(ctx, ws, "choose_model_form", **world.MODEL_FORMS[0])
    assert result["error"] == tiered_lock.TIER_ONE_FIRST
    assert mapping(ws, tiered_lock.MODEL_FORM) == {}


def test_a_family_off_the_menu_is_refused_and_a_family_on_it_is_taken(waiting):
    ctx, ws = waiting
    call(ctx, ws, "lock_covariates")
    call(ctx, ws, "rehearse")
    off = call(ctx, ws, "choose_model_form", hypothesis_id="H1", family="kruskal")
    assert "not on the menu" in off["error"]
    assert call(ctx, ws, "choose_model_form", **world.MODEL_FORMS[0])["ok"]


def test_a_covariate_change_after_the_covariate_lock_blocks_rehearsal_and_lock(waiting):
    ctx, ws = waiting
    call(ctx, ws, "lock_covariates")
    assert items.build_problems(ws) == []  # positive control: the pinned plan is clean
    programs = mapping(ws, "programs")
    changed = {**programs["H1"], "covariates": [*programs["H1"]["covariates"], "Extra"]}
    put(ws, "programs", {**programs, "H1": changed}, Actor.code)
    assert any("covariates changed" in p for p in items.build_problems(ws))
    assert "covariates changed" in call(ctx, ws, "rehearse")["error"]
    assert lock_refusal(ws) is not None
    put(ws, "programs", programs, Actor.code)
    assert call(ctx, ws, "lock_covariates")["ok"]
    assert items.build_problems(ws) == []


def test_the_guard_refuses_the_lock_with_the_reason_of_the_tier(waiting):
    _, ws = waiting
    with bound_workspace(ws):
        lock = CATALOGUE["experiment_design.lock_plan"]
        reasons = [r for guard in GUARDS if (r := guard(lock, {}))]
    assert reasons and "lock_covariates" in reasons[0]
