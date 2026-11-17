"""The researcher says what they have already seen of the data; only their recorded reply counts."""

import pytest
from logos_contract.actions import CATALOGUE
from logos_engine import AskLimitReached
from logos_engine.harness import bound_workspace

from logos_experiment_design import items
from logos_experiment_design.checkpoints import CHECKPOINTS
from logos_experiment_design.guards import GUARDS, LOCKED
from logos_experiment_design.plan import assemble
from logos_experiment_design.report.render import render_preregistration, render_sap
from logos_experiment_design.tools import ACTIONS
from logos_experiment_design.tools.lock import lock_refusal
from logos_experiment_design.tools.prior import PriorArgs, prior_pending
from tests.support import world
from tests.support.world import call

NAME = "experiment_design.record_prior_knowledge"


def asked(ctx, ws, by, option, text=""):
    ctx.reply = (by, option, text)
    return call(ctx, ws, "record_prior_knowledge")


def prior_of(ws):
    return assemble(ws).hypotheses[0]["prior_knowledge"]


def test_the_action_has_words_of_its_own_and_the_tool_puts_the_question():
    assert ACTIONS[NAME].floor is None
    assert NAME in CHECKPOINTS and CHECKPOINTS[NAME].decides


def test_the_agent_passes_no_text():
    assert PriorArgs.model_json_schema().get("properties", {}) == {}


def test_a_typed_reply_is_recorded_in_the_researchers_words(fresh):
    ctx, ws = fresh
    result = asked(ctx, ws, "researcher", "other", "  I saw a chart of pay by country.  ")
    assert result == {"ok": True, "status": "recorded"}
    assert prior_of(ws) == {
        "status": "recorded",
        "text": "I saw a chart of pay by country.",
        "reason": "",
    }


def test_none_seen_is_a_reply(fresh):
    ctx, ws = fresh
    assert asked(ctx, ws, "researcher", "approve")["status"] == "none_seen"
    assert prior_of(ws)["status"] == "none_seen" and prior_pending(ws) is None


@pytest.mark.parametrize(
    ("by", "option", "text", "reason"),
    [
        ("researcher", "reject", "", "chose not to say"),
        ("researcher", "other", "   ", "empty reply"),
        ("agent", "reject", "", "no researcher answered"),
        ("agent", "other", "I saw everything", "no researcher answered"),
    ],
)
def test_no_reply_is_stated_as_not_recorded_and_the_agent_never_replies(
    fresh, by, option, text, reason
):
    ctx, ws = fresh
    assert asked(ctx, ws, by, option, text)["status"] == "not_recorded"
    prior = prior_of(ws)
    assert prior["status"] == "not_recorded" and prior["text"] == ""
    assert reason in prior["reason"]
    # the question is settled: the lock is no longer waiting for it
    assert prior_pending(ws) is None


def test_the_question_asks_once(fresh):
    ctx, ws = fresh
    asked(ctx, ws, "researcher", "approve")
    assert "already" in call(ctx, ws, "record_prior_knowledge")["error"]
    assert len(ctx.asked) == 1


def test_the_limit_on_an_agents_questions_cannot_block_the_lock(fresh):
    ctx, ws = fresh
    real, seen = ctx.ask, {}

    def limited(*args, counted=True, **kwargs):
        seen["counted"] = counted
        if counted:
            raise AskLimitReached("no more")
        return real(*args, counted=counted, **kwargs)

    ctx.ask = limited
    ctx.reply = ("researcher", "approve", "")
    assert call(ctx, ws, "record_prior_knowledge")["ok"] is True
    assert seen["counted"] is False and ws.get("prior_knowledge") is not None


def test_the_plan_says_not_recorded_until_the_researcher_replies(fresh):
    _, ws = fresh
    assert prior_pending(ws) is not None
    plan = assemble(ws)
    assert plan.hypotheses[0]["prior_knowledge"]["status"] == "not_recorded"
    for text in (render_preregistration(plan), render_sap(plan)):
        assert "Prior knowledge of the researcher is not recorded" in text


def test_a_recorded_reply_reaches_both_renders(fresh):
    ctx, ws = fresh
    world.fill(ctx, ws, until="prior_knowledge")
    asked(ctx, ws, "researcher", "other", "I read the survey report summary.")
    plan = assemble(ws)
    assert {h["prior_knowledge"]["text"] for h in plan.hypotheses} == {
        "I read the survey report summary."
    }
    for text in (render_preregistration(plan), render_sap(plan)):
        assert "what they have already seen of this data: I read the survey report summary." in text


def test_the_lock_waits_for_the_question(tmp_path):
    ctx, ws = world.world(tmp_path)
    world.fill(ctx, ws, until="prior_knowledge")
    assert items.unmet(ws) == []
    assert "record_prior_knowledge" in lock_refusal(ws)
    with bound_workspace(ws):
        reasons = [r for guard in GUARDS if (r := guard(LOCK, {}))]
    assert reasons and "record_prior_knowledge" in reasons[0]
    assert "record_prior_knowledge" in items.check_lock(ws).reason
    asked(ctx, ws, "researcher", "approve")
    assert "record_premortem" in lock_refusal(ws)  # the next question of the lock
    assert call(ctx, ws, "record_premortem")["ok"]
    assert "lock_covariates" in lock_refusal(ws)  # the tiers are the next open step
    world.lock_tiers(ctx, ws)
    assert lock_refusal(ws) is None
    assert call(ctx, ws, "lock_plan")["ok"]


LOCK = CATALOGUE["experiment_design.lock_plan"]


def test_after_the_lock_the_question_cannot_be_asked_again(locked):
    _, ws = locked
    with bound_workspace(ws):
        assert LOCKED in [r for guard in GUARDS if (r := guard(ACTIONS[NAME], {}))]


def test_a_reply_before_the_power_is_measured_is_recorded(tmp_path):
    """A workbench run measures the power once, before the lock question, so the reply can come
    while the diagnosis holds no power; the label is settled when the power is measured."""
    from tests.workbench.test_design import _built

    ctx, ws, _ = _built(tmp_path)
    light = ws.get("diagnosis")
    assert light and all(
        entry["light"] and "value" not in (entry.get("power") or {}) for entry in light.values()
    ), "no power yet"
    assert asked(ctx, ws, "researcher", "approve")["status"] == "none_seen"
    assert prior_pending(ws) is None
