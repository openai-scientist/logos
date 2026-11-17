"""An estimand the researcher did not approve turns its contract item red."""

import copy

from logos_engine.harness import Actor

from logos_experiment_design import items
from tests.support import world
from tests.support.world import call


def test_estimands_that_nobody_approved_are_red(fresh):
    ctx, ws = fresh
    ws.put("estimands", {h: {} for h in ("H1", "H2", "H3")}, Actor.agent)
    assert "estimand" in items.check_estimands(ws).reason
    call(ctx, ws, "show_levels", **world.LEVELS)
    call(ctx, ws, "define_estimands", **world.ESTIMANDS)
    assert items.check_estimands(ws).ok
    edited = copy.deepcopy(ws.get("estimands"))
    edited["H1"]["population"] = "someone else"
    ws.put("estimands", edited, Actor.agent)
    assert "has not approved" in items.check_estimands(ws).reason
