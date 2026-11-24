import pytest
from logos_contract.actions import CATALOGUE, ActionType, Level, PermissionPolicy

from logos_engine.harness import effective_level


def test_override_can_lower_to_the_floor_but_not_below():
    drafting = ActionType(name="hypothesis.draft_card", group="object_drafting")
    policy = PermissionPolicy(
        presets={"hypothesis": "co_work"}, overrides={"hypothesis.draft_card": "auto"}
    )
    assert effective_level(drafting, policy, "hypothesis") is Level.do_then_review


def test_pinned_override_to_auto_is_ignored():
    policy = PermissionPolicy(presets={}, overrides={"experiment_design.lock_plan": "auto"})
    lock = CATALOGUE["experiment_design.lock_plan"]
    assert effective_level(lock, policy, "experiment_design") is Level.must_ask


# The table of action groups by preset, written out from the design; "auto under cap" and
# "depends on verdict" are the levels before the cap and the verdict hint apply.
_A, _R, _Q = "auto", "do_then_review", "must_ask"
_TABLE = {
    "read_compute": (_A, _A, _A),
    "technical_fix": (_R, _A, _A),
    "content_judgment": (_Q, _R, _A),
    "object_drafting": (_Q, _R, _R),
    "spending": (_Q, _Q, _A),
    "acceptance": (_Q, _R, _R),
    "pinned": (_Q, _Q, _Q),
    "unseal": (_A, _A, _A),
}


@pytest.mark.parametrize("group", sorted(_TABLE))
def test_each_preset_gives_the_level_of_the_table(group):
    action = ActionType(name=f"x.{group}", group=group)
    levels = tuple(
        effective_level(action, PermissionPolicy(presets={"x": preset}), "x")
        for preset in ("co_work", "milestones", "autopilot")
    )
    assert levels == _TABLE[group]


def test_the_researcher_may_raise_unseal_to_must_ask():
    unseal = ActionType(name="x.unseal", group="unseal")
    policy = PermissionPolicy(overrides={"x.unseal": "must_ask"})
    assert effective_level(unseal, policy, "x") is Level.must_ask
