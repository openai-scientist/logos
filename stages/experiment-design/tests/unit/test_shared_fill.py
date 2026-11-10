"""A shared fill must be the state a fill that ran gives, and no caller may reach another's."""

import json

import pytest

from logos_experiment_design.workspace import mapping
from tests.support import world

CLOCK = {"seconds", "fit_seconds", "at"}  # differ between any two runs


def timeless(value):
    if isinstance(value, dict):
        return {k: timeless(v) for k, v in value.items() if k not in CLOCK}
    if isinstance(value, list):
        return [timeless(v) for v in value]
    return value


def state(ctx, ws):
    files = {name: timeless(json.loads(body)) for name, body in ctx.files.items()}
    versions = timeless(ws._versions)
    return versions, ws._user_puts, ws._put_log, ctx.asked, ctx.assumed, ctx.sealed, files


@pytest.mark.parametrize("until", ["external_validation", "timing", "lock"])
def test_a_shared_fill_equals_a_fill_that_ran(tmp_path, until):
    ctx, ws = world.world(tmp_path)
    world.fill(ctx, ws, until=until)
    assert state(*world.filled(until)) == state(ctx, ws)


def test_callers_of_a_shared_fill_do_not_reach_each_other():
    first_ctx, first_ws = world.filled("timing")
    second_ctx, second_ws = world.filled("timing")
    mapping(first_ws, "programs")["H1"]["covariates"].append("Planted")
    first_ctx.asked.append("planted")
    assert "Planted" not in mapping(second_ws, "programs")["H1"]["covariates"]
    assert "planted" not in second_ctx.asked
    assert first_ctx.run_id != second_ctx.run_id
    assert first_ws.ctx is first_ctx and second_ws.ctx is second_ctx
