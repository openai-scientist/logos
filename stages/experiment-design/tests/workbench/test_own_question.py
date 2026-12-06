"""The workbench agent designs and asks: the lock states its own task, everything open is said at
once, the agent may put a question of its own to the researcher, and it may
record an alternative it weighed and kept."""

from __future__ import annotations

from logos_engine.harness import Actor, bound_workspace

from logos_experiment_design.tools.lock import workbench_question_words
from logos_experiment_design.tools.own_question import OWN_QUESTIONS
from tests.support import world
from tests.workbench.test_design import _built

WHO = "Which developers does the study speak for, and may the agent keep every row?"
WHY = "Who counts as the people of the question is the researcher's own definition."


def _options(**over):
    base = [
        {"id": "keep", "label": "Keep every row", "changes": "the result speaks for every row"},
        {"id": "remote", "label": "Remote workers only", "changes": "the rows become remote only"},
    ]
    return [{**o, **over} for o in base]


def _question(**over):
    return {
        "header": "Who counts",
        "decision": WHO,
        "why_researcher": WHY,
        "options": _options(),
        "recommended": "remote",
        "released": ["RemoteWork"],
        **over,
    }


def _ready(tmp_path):
    ctx, ws, _ = _built(tmp_path)
    assert world.call(ctx, ws, "show_levels", **world.LEVELS)
    ctx.asked.clear()
    return ctx, ws


def test_a_number_the_agent_typed_or_a_column_with_no_release_is_refused(tmp_path):
    ctx, ws = _ready(tmp_path)
    typed = world.call(ctx, ws, "ask_researcher", **_question(options=_options(label="Top 5")))
    assert typed["check"] != "accepted" and "digit" in str(typed)
    # a number inside the name of a column names it; it is not a result
    ws.put("variables", [*ws.get("variables"), {"column": "Q3"}], Actor.code)
    named = world.call(
        ctx,
        ws,
        "ask_researcher",
        **_question(options=_options(label="Top Q3"), released=["JobSat"]),
    )
    assert "digit" not in str(named) and "no release shows the levels of JobSat" in str(named)
    unseen = world.call(ctx, ws, "ask_researcher", **_question(released=["JobSat"]))
    assert "no release shows the levels of JobSat" in str(unseen)
    assert ctx.questions == [] and ws.get(OWN_QUESTIONS) is None
    # positive control: the same question in words over a released column is asked
    assert world.call(ctx, ws, "ask_researcher", **_question())["by"] == "researcher"


def test_an_answer_nobody_gave_is_not_recorded_as_the_researchers(tmp_path):
    ctx, ws = _ready(tmp_path)
    ctx.reply = ("agent", "remote", "")
    said = world.call(ctx, ws, "ask_researcher", **_question())
    assert said["by"] == "agent" and "not the researcher's answer" in said["note"]
    (entry,) = ws.get(OWN_QUESTIONS)
    assert entry["status"] == "not_answered"
    with bound_workspace(ws):
        words = workbench_question_words(ws, "")
    assert "Nobody answered; the run applied the agent's suggestion Remote workers only." in words


def test_the_plan_keeps_each_distinct_question_the_researcher_answers(tmp_path):
    ctx, ws = _ready(tmp_path)
    decisions = [
        WHO,
        "Which workers changed their setting over the observation period?",
        "Which teams were eligible under the recruitment rules?",
        "Which shifts were covered when participants were recruited?",
    ]
    for decision in decisions:
        world.call(ctx, ws, "ask_researcher", **_question(decision=decision))
    assert [(q["decision"], q["by"]) for q in ws.get(OWN_QUESTIONS)] == [
        (decision, "researcher") for decision in decisions
    ]
