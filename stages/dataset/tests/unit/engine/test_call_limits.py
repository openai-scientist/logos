"""Every model call of the stage has a time limit of its own, so a gateway that hangs never holds
the stage for longer than that call may take."""

from __future__ import annotations

from logos_dataset import engine


def test_every_call_of_the_stage_that_is_not_the_proposal_has_a_limit_below_the_stage_budget():
    budgets = engine.BUDGETS
    limits = {c.name: c.timeout_s for c in engine.CALLS}
    assert all(limits[n] for n in limits if n != "propose"), limits
    assert all(t <= budgets.call_s for t in limits.values() if t), limits
    assert limits["describe"] < limits["draft_map"]


def test_a_description_that_hangs_is_cut_before_the_gateway_gives_up_in_120_seconds():
    assert {c.name: c.timeout_s for c in engine.CALLS}["describe"] <= 60
