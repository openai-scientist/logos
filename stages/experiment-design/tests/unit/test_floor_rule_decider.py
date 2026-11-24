"""Who decided the rows a floor rule leaves out: the researcher only for the columns they typed;
a rule code drew from their data-step answer is code's until they approve the plan at the lock."""

import pytest
from logos_contract.handoff_decisions import ROWS_KEPT

from logos_experiment_design import ledger
from logos_experiment_design.workspace import put
from tests.support import world

FLOOR = {"column": "JobSat", "earlier": ["WorkExp"], "status": "exclude"}
TYPED = {"JobSat": {"earlier": ["WorkExp"], "words": "floor JobSat: WorkExp"}}


def floor_lines(ws):
    return [
        (r.by, r.status)
        for r in ledger.records(ws)
        if r.kind == ROWS_KEPT and r.subject == "H1:floor:JobSat"
    ]


@pytest.mark.parametrize(
    ("typed", "built", "locked"),
    [
        # the data-step answer: code drew the rule, the lock adds the researcher's own line
        ({}, [("code", "standing")], [("code", "standing"), ("researcher", "confirmed")]),
        # control: the columns they typed are their decision from the start, and only one line
        (TYPED, [("researcher", "confirmed")], [("researcher", "confirmed")]),
    ],
)
def test_a_floor_rule_is_the_researchers_only_where_they_decided_it(tmp_path, typed, built, locked):
    ctx, ws = world.world(tmp_path)
    put(ws, "outcome_floors", [FLOOR])
    if typed:
        put(ws, "floor_choices", typed)
    world.fill(ctx, ws, until="levels")
    assert floor_lines(ws) == built
    world.fill(ctx, ws, until="lock", resume="levels")
    assert "error" not in world.lock(ctx, ws)
    assert floor_lines(ws) == locked
