"""change_family, the guard of a workbench run and the teach-back the lock needs."""

from __future__ import annotations

from logos_contract.actions import ActionGroup, ActionType
from logos_engine.harness import bound_workspace

from logos_experiment_design.guards import workbench_guard
from logos_experiment_design.tools.lock import LOCK_PLAN, TEACH_BACK_MISSING
from logos_experiment_design.workbench import state
from tests.support import world
from tests.workbench.test_design import _built


def _with_a_choice(ws) -> tuple[str, str]:
    """A hypothesis whose menu holds a family other than the one built, and that family."""
    for hid, menu in ws.get(state.MENU).items():
        built = ws.get("programs")[hid]["family"]
        for option in menu:
            if option["family"] != built:
                return hid, option["family"]
    raise AssertionError("no menu holds a second family")


def test_change_family_rebuilds_the_hypothesis_and_its_first_answer(tmp_path):
    ctx, ws, _ = _built(tmp_path)
    hid, family = _with_a_choice(ws)
    before = ws.get("programs")[hid]["family"]
    result = world.call(ctx, ws, "change_family", hypothesis_id=hid, family=family)
    assert result["ok"] and result["family"] == family, result
    assert result["second_path"] in ("covered", "computed_once")
    assert ws.get("programs")[hid]["family"] == family != before
    assert state.FAMILY_NOT_CHOSEN not in {
        g["kind"] for g in state.gaps_of(ws) if g["field"] == hid
    }
    assert ws.get(state.FIRST_ANSWERS)[hid]["label"] == "exploration"
    assert ws.get(state.KEY)["families"][hid] == family


def test_a_family_off_the_menu_is_refused_with_the_menu(tmp_path):
    ctx, ws, _ = _built(tmp_path)
    result = world.call(ctx, ws, "change_family", hypothesis_id="H1", family="kruskal")
    assert "not on the menu" in result["error"] and "second path" in result["error"]
    assert ws.get("programs")["H1"]["family"] == "linear_regression"


def test_change_family_is_refused_outside_a_workbench_run(tmp_path):
    ctx, ws = world.world(tmp_path)
    result = world.call(ctx, ws, "change_family", hypothesis_id="H1", family="linear_regression")
    assert "not a workbench run" in result["error"]


def test_the_guard_leaves_the_repair_tools_to_the_repair_mode(tmp_path):
    ctx, ws, _ = _built(tmp_path)
    set_program = ActionType(
        name="experiment_design.set_program", group=ActionGroup.object_drafting
    )
    with bound_workspace(ws):
        assert "change_family" in workbench_guard(set_program, {})
        # the first call names the questions nobody asked, once; the next one passes
        first = workbench_guard(LOCK_PLAN_ACTION, {"explanation": "plain words only"})
        assert "confirm_timing" in first and "ask_margin" in first
        assert workbench_guard(LOCK_PLAN_ACTION, {"explanation": "plain words only"}) is None
        assert "digit" in workbench_guard(LOCK_PLAN_ACTION, {"explanation": "it shows 0.5"})
    (tmp_path / "repair").mkdir()
    repair_ctx, repair_ws = world.world(tmp_path / "repair")
    with bound_workspace(repair_ws):
        assert workbench_guard(set_program, {}) is None


def test_every_tool_the_workbench_prompt_names_passes_the_guard_of_a_workbench_run(tmp_path):
    import re

    from logos_experiment_design.tools import ACTIONS, design_tools
    from logos_experiment_design.workbench.prompt import WORKBENCH_PROMPT

    _, ws, _ = _built(tmp_path)
    by_tool = {t.tool.name: t.action for t in design_tools()}
    named = {
        name for name in re.findall(r"[a-z]+(?:_[a-z]+)+", WORKBENCH_PROMPT) if name in by_tool
    }
    assert {"change_family", "set_adjustment", "set_comparison", "try_adjustment"} <= named
    with bound_workspace(ws):
        for name in sorted(named - {"lock_plan"}):
            action = ACTIONS[by_tool[name]]
            assert workbench_guard(action, {}) is None, f"the guard refuses {name}"
        # positive control: a tool of the repair mode the prompt does not name is refused
        assert "set_program" not in named
        assert workbench_guard(ACTIONS[by_tool["set_program"]], {}) is not None


LOCK_PLAN_ACTION = ActionType(name=LOCK_PLAN, group=ActionGroup.pinned)


def test_change_family_after_the_lock_is_refused_by_the_locked_guard(tmp_path):
    from logos_experiment_design.guards import LOCKED, locked_guard
    from logos_experiment_design.tools.family import CHANGE_FAMILY

    ctx, ws, _ = _built(tmp_path)
    with bound_workspace(ws):
        assert locked_guard(CHANGE_FAMILY, {}) is None
        ws.put("lock", {"locked_by": "researcher"}, state.Actor.code)
        assert locked_guard(CHANGE_FAMILY, {}) == LOCKED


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
