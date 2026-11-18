"""change_family, the guard of a workbench run and the teach-back the lock needs."""

from __future__ import annotations

from logos_contract.actions import ActionGroup, ActionType
from logos_engine.harness import bound_workspace

from logos_experiment_design.tools.lock import LOCK_PLAN, TEACH_BACK_MISSING
from logos_experiment_design.workbench import state
from tests.support import world
from tests.workbench.test_design import _built

LOCK_PLAN_ACTION = ActionType(name=LOCK_PLAN, group=ActionGroup.pinned)


REASON = "Country is fixed at birth, so it was recorded before the exposure."


def _open_country(tmp_path, word):
    """A workbench run in which the timeline no longer places Country and the researcher answered
    ``word`` for it ("" is unknown)."""
    from logos_experiment_design.tools.timing import ANSWER
    from tests.unit.test_confirm_timing import script

    ctx, ws, _ = _built(tmp_path)
    world.open_timeline(ws, "Country")
    words = {"Country": word} if word else {}
    script(ctx, ("researcher", ANSWER, "", words))
    world.call(ctx, ws, "confirm_timing")
    return ctx, ws, ["Country"]


def test_an_open_order_column_adjusts_on_the_agents_reason_and_stays_unconfirmed(tmp_path):
    from logos_contract.handoff_decisions import ADJUSTMENT_SET, COLUMN_TIME, in_force

    from logos_experiment_design.plan import assemble

    ctx, ws, columns = _open_country(tmp_path, "")
    send = {"hypothesis_id": "H1", "covariates": columns, "reason": "Country is a common cause."}
    assert "error" in world.call(ctx, ws, "set_adjustment", **send)
    assert ws.get(state.ADJUSTMENT) is None
    result = world.call(ctx, ws, "set_adjustment", **send, order_reasons={"Country": REASON})
    assert "error" not in result
    assert "Country" in ws.get("programs")["H1"]["covariates"]
    plan = assemble(ws)
    entry = plan.robustness["H1"]
    assert entry["timing_confirmed"] is False
    # the published plan carries the decisions: the agent's order of Country, standing on its
    # reason, and the set it chose; the wire field is filled from the order in force
    order = in_force(plan.decisions, COLUMN_TIME, "Country")
    assert order is not None
    assert (order.by, order.status, order.value, order.reason) == (
        "agent",
        "standing",
        "before",
        REASON,
    )
    chosen = in_force(plan.decisions, ADJUSTMENT_SET, "H1")
    assert chosen is not None
    assert (chosen.by, chosen.status, chosen.stage) == ("agent", "standing", "experiment_design")
    assert chosen.value == sorted(ws.get("programs")["H1"]["covariates"])
    assert entry["timing_agent_order"] == {"Country": order.reason}
    fork = next(f for f in entry["forks"] if f["name"] == "timing_Country")
    assert "Country" not in fork["program"]["covariates"]


def test_a_column_the_researcher_said_the_exposure_changed_is_refused_whatever_the_reason(tmp_path):
    ctx, ws, columns = _open_country(tmp_path, "changed")
    send = {"hypothesis_id": "H1", "covariates": columns, "reason": "Country is a common cause."}
    result = world.call(ctx, ws, "set_adjustment", **send, order_reasons={"Country": REASON})
    assert "error" in result
    assert ws.get(state.ADJUSTMENT) is None


def test_the_lock_tool_needs_the_researchers_sentence(tmp_path):
    ctx, ws, _ = _built(tmp_path)
    result = world.call(ctx, ws, "lock_plan")
    assert result["error"] == TEACH_BACK_MISSING
    assert ws.get("lock") is None


def test_a_lock_that_no_longer_matches_the_plan_can_be_asked_again(tmp_path):
    from logos_experiment_design import items
    from logos_experiment_design.guards import LOCKED, locked_guard
    from logos_experiment_design.plan import assemble, lock_for
    from logos_experiment_design.tools.family import CHANGE_FAMILY
    from logos_experiment_design.tools.lock import lock_refusal

    ctx, ws, _ = _built(tmp_path)
    with bound_workspace(ws):
        lock = lock_for(ws, assemble(ws), "researcher", "2026-01-01T00:00:00Z")
        ws.put("lock_renders", items.render_hashes(ws), state.Actor.code)
        ws.put("lock", lock.model_dump(mode="json"), state.Actor.agent)
        # positive control: a lock that matches its plan stays closed to every change
        assert items.check_lock(ws).ok
        assert locked_guard(LOCK_PLAN_ACTION, {}) == LOCKED
        assert lock_refusal(ws) == "the plan is locked already"
        # the plan moves under the lock: nothing is handed on, so the researcher is asked again
        state.add_gap(ws, "tiers_not_done", "tiers", "tiers: another text")
        assert not items.check_lock(ws).ok
        assert locked_guard(LOCK_PLAN_ACTION, {}) is None
        assert lock_refusal(ws) != "the plan is locked already"
        # and no other tool may change the plan meanwhile
        assert locked_guard(CHANGE_FAMILY, {}) == LOCKED
