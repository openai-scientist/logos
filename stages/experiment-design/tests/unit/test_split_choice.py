"""The researcher's choice about the split: every row with no confirmation part is chosen only
before a confirmation row is read or the plan is locked (S2), and it makes every claim
exploratory."""

import pytest
from logos_engine.harness import Actor

from logos_experiment_design import items
from logos_experiment_design.plan import assemble
from logos_experiment_design.tools.split_choice import EVERY_ROW, MORE_DATA, _ask
from logos_experiment_design.workspace import reads_all_rows, split_kind
from tests.support import world
from tests.support.world import call

LOOKED = ("researcher", "other", "I looked at the average job satisfaction by group.")
READ_CONFIRMATION = {"args": {"rows": {"parts": ["confirmation"]}}}


def _looked_world():
    ctx, ws = world.filled("timing")
    ctx.reply = LOOKED
    assert call(ctx, ws, "record_prior_knowledge")["status"] == "recorded"
    return ctx, ws


def _quiet_world():
    """No prior look and no measured power: neither reason to ask holds."""
    ctx, ws = world.filled("timing")
    ws.put("diagnosis", {}, Actor.code)
    return ctx, ws


@pytest.mark.parametrize(
    ("state", "accepted"),
    [("fresh", True), ("locked", False), ("confirmation_read", False)],
)
def test_every_row_is_chosen_only_before_a_confirmation_row_is_read_or_the_plan_is_locked(
    state, accepted
):
    ctx, ws = _looked_world()
    if state == "locked":
        ws.put("lock", {"locked_by": "researcher"}, Actor.code)
    if state == "confirmation_read":
        ws.put("releases", [READ_CONFIRMATION], Actor.code)
    ctx.reply = ("researcher", EVERY_ROW, "")
    result = call(ctx, ws, "choose_split")
    assert ("error" not in result) is accepted
    assert (split_kind(ws) == "exploratory_all") is accepted
    assert reads_all_rows(ws) is accepted
    if accepted:
        # every program reads every row and no claim of the plan is a confirmatory one
        assert {p["rows"] for p in ws.get("programs").values()} == {"all"}
        plan = assemble(ws)
        assert {h["label"] for h in plan.hypotheses} == {"exploratory"}
        assert {h["split_choice"]["kind"] for h in plan.hypotheses} == {"exploratory_all"}
    else:
        assert ws.get("split_choice") is None


def test_the_question_is_due_when_the_researcher_looked_and_suggests_every_row_then():
    ctx, ws = _quiet_world()
    assert "error" in call(ctx, ws, "choose_split")  # control: neither reason holds
    ctx, ws = _looked_world()
    assert _ask(ws).recommended == EVERY_ROW
    assert [o.id for o in _ask(ws).options] == [EVERY_ROW, "split_anyway", MORE_DATA]


def test_the_split_item_is_red_until_the_question_is_answered_when_it_is_due():
    ctx, ws = _quiet_world()
    assert items.check_split(ws).ok  # control: no reason to ask, nothing is asked
    ctx, ws = _looked_world()
    assert not items.check_split(ws).ok
    assert not items.check_lock(ws).ok and "split" in items.check_lock(ws).reason
    ctx.reply = ("researcher", EVERY_ROW, "")
    assert "error" not in call(ctx, ws, "choose_split")
    assert items.check_split(ws).ok


def test_collecting_more_data_first_leaves_the_stage_waiting_and_locks_nothing():
    ctx, ws = _looked_world()
    ctx.reply = ("researcher", MORE_DATA, "")
    assert call(ctx, ws, "choose_split")["option"] == MORE_DATA
    assert not items.check_split(ws).ok
    assert not items.check_lock(ws).ok and "split" in items.check_lock(ws).reason
