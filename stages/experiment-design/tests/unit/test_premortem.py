"""The researcher says what could explain a result opposite to the prediction; the question never
blocks and only their recorded reply reaches the plan."""

import pytest
from logos_contract.actions import CATALOGUE
from logos_contract.base import InteractionMode
from logos_contract.handoff import AnalysisPlan, content_hash
from logos_engine import AskLimitReached
from logos_engine.harness import Actor

from logos_experiment_design.checkpoints import CHECKPOINTS
from logos_experiment_design.plan import assemble
from logos_experiment_design.tools import ACTIONS
from logos_experiment_design.tools.lock import lock_refusal
from logos_experiment_design.tools.premortem import PremortemArgs, premortem_pending, reasons_of
from tests.support import world
from tests.support.world import call

NAME = "experiment_design.record_premortem"


def asked(ctx, ws, by, option, text=""):
    ctx.reply = (by, option, text)
    return call(ctx, ws, "record_premortem")


def test_the_action_has_words_of_its_own_and_the_agent_passes_no_text():
    assert ACTIONS[NAME].floor is None and NAME in CHECKPOINTS and CHECKPOINTS[NAME].decides
    assert NAME not in CATALOGUE
    assert PremortemArgs.model_json_schema().get("properties", {}) == {}


def test_each_line_of_the_reply_is_a_reason_without_its_list_marker():
    text = "- a survey mode change\n\n2) people who left are missing\n* pay is reported late "
    assert reasons_of(text) == [
        "a survey mode change",
        "people who left are missing",
        "pay is reported late",
    ]


def test_the_replies_reach_the_plan_as_items(fresh):
    ctx, ws = fresh
    result = asked(ctx, ws, "researcher", "other", "- mode of the survey\n- late reporting")
    assert result == {"ok": True, "status": "recorded", "reasons": 2}
    plan = assemble(ws)
    assert plan.premortem == [
        {"id": "PM1", "text": "mode of the survey"},
        {"id": "PM2", "text": "late reporting"},
    ]
    # the plan survives its own JSON, so the execution stage reads the same items
    assert AnalysisPlan.model_validate(plan.model_dump(mode="json")).premortem == plan.premortem


@pytest.mark.parametrize(
    ("by", "option", "text", "status"),
    [
        ("researcher", "approve", "", "none_given"),
        ("researcher", "reject", "", "not_recorded"),
        ("researcher", "other", "  \n ", "not_recorded"),
        ("agent", "other", "the agent's own reason", "not_recorded"),
    ],
)
def test_no_reason_gives_an_empty_list_and_settles_the_question(fresh, by, option, text, status):
    ctx, ws = fresh
    assert premortem_pending(ws) is not None
    assert asked(ctx, ws, by, option, text)["status"] == status
    assert assemble(ws).premortem == []
    assert premortem_pending(ws) is None


def test_an_empty_list_leaves_the_plan_hash_as_it_was_and_a_reason_changes_it(fresh):
    ctx, ws = fresh
    before = content_hash(assemble(ws))
    asked(ctx, ws, "researcher", "reject")
    assert content_hash(assemble(ws)) == before
    # positive control: the same plan with one reason has another hash
    ws.put("premortem", {"status": "recorded", "items": [{"id": "PM1", "text": "x"}]}, Actor.user)
    assert content_hash(assemble(ws)) != before


def test_an_away_researcher_is_assumed_with_an_empty_list_and_never_asked(fresh):
    ctx, ws = fresh
    ctx.request.permission_policy = None
    ctx.request.interaction_mode = InteractionMode.auto
    result = call(ctx, ws, "record_premortem")
    assert result["status"] == "not_recorded"
    assert ctx.asked == []
    (question, options, default, reason) = ctx.assumed[0]
    assert "opposite of the prediction" in question and options == [] and default == ""
    assert "away" in reason
    assert assemble(ws).premortem == []


def test_the_question_asks_once_and_the_limit_on_an_agents_questions_cannot_block(fresh):
    ctx, ws = fresh
    real, seen = ctx.ask, {}

    def limited(*args, counted=True, **kwargs):
        seen["counted"] = counted
        if counted:
            raise AskLimitReached("no more")
        return real(*args, counted=counted, **kwargs)

    ctx.ask = limited
    ctx.reply = ("researcher", "approve", "")
    assert call(ctx, ws, "record_premortem")["ok"] is True
    assert seen["counted"] is False
    assert "already" in call(ctx, ws, "record_premortem")["error"]


def test_the_lock_waits_for_the_question_but_not_for_an_answer(fresh):
    ctx, ws = fresh
    world.fill(ctx, ws, until="premortem")
    assert "record_premortem" in lock_refusal(ws)  # positive control: the question is open
    asked(ctx, ws, "researcher", "reject")
    assert "record_premortem" not in (lock_refusal(ws) or "")  # a skip is an answer
    world.lock_tiers(ctx, ws)
    assert lock_refusal(ws) is None  # the lock goes on
