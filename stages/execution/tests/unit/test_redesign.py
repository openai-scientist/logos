"""The redesign tool: one changed design of a main program, tested on the reserve rows only."""

import pytest
from logos_tables.split import RESERVE

from logos_execution.tools.common import SEALED
from logos_execution.workspace import held, mapping
from tests.support import world


@pytest.fixture
def unsealed_world(tmp_path):
    ctx, ws = world.prepared(world.build(tmp_path))
    world.call(ctx, ws, "request_unseal")
    return ctx, ws


def _redesign(ctx, ws, **args):
    return world.call(
        ctx, ws, "redesign", **{"hypothesis_id": "H1", "reason": "H1 without covariates"} | args
    )


def test_a_redesign_waits_for_the_unseal(tmp_path):
    ctx, ws = world.prepared(world.build(tmp_path))
    assert _redesign(ctx, ws, covariates=[]) == {"error": SEALED}


def test_a_redesign_runs_on_the_reserve_rows_only_and_is_a_candidate(unsealed_world):
    ctx, ws = unsealed_world
    done = _redesign(ctx, ws, covariates=[])
    assert done["ok"] and done["label"].startswith("redesign")
    assert done["confirmation"]["part"] == "reserve"
    reserve_rows = int((held(ctx, ws).labels == RESERVE).sum())
    assert 0 < done["confirmation"]["test"]["n"] <= reserve_rows
    assert done["tier"] in ("reserve", None)
    assert [e["id"] for e in mapping(ws, "candidates").get("cards", [])] == []
    assert [e["id"] for e in ws.get("redesigns")] == ["R1"]
