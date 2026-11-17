"""The workbench agent designs and asks: the lock states its own task, everything open is said at
once, the agent may put a question of its own to the researcher within a small budget, and it may
record an alternative it weighed and kept."""

from __future__ import annotations

from logos_contract.actions import ActionGroup, ActionType
from logos_engine.harness import Actor, ItemState, ItemStatus, bound_workspace
from logos_engine.harness.loop import _task

from logos_experiment_design import guards
from logos_experiment_design.engine import harness_spec
from logos_experiment_design.items import CONTRACT
from logos_experiment_design.tools.lock import LOCK_PLAN, plan_words, workbench_question_words
from logos_experiment_design.tools.own_question import ASK_LIMIT, CONSIDERED, OWN_QUESTIONS
from logos_experiment_design.workbench import state
from logos_experiment_design.workbench.task import lock_task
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


def test_a_question_of_the_agents_own_goes_through_the_frame_and_the_answer_is_the_researchers(
    tmp_path,
):
    ctx, ws = _ready(tmp_path)
    ctx.reply = ("researcher", "keep", "")
    said = world.call(ctx, ws, "ask_researcher", **_question())
    assert said["answer"]["option_id"] == "keep" and said["by"] == "researcher"
    (asked,) = ctx.questions
    assert asked["header"] == "Who counts"
    # the suggestion comes first, and each option says what picking it changes
    assert [o.id for o in asked["options"]] == ["remote", "keep"]
    assert asked["options"][1].description == "the result speaks for every row"
    # the counts come from the release, under code's words; the agent typed no number
    assert "What the released rows show" in asked["text"] and "- RemoteWork: " in asked["text"]
    assert any(c.isdigit() for c in asked["text"].split("What the released rows show")[1])
    (entry,) = ws.get(OWN_QUESTIONS)
    assert entry["status"] == "answered" and entry["by"] == "researcher"
    with bound_workspace(ws):
        words = workbench_question_words(ws, "")
    assert "Questions the agent asked in its own words:" in words
    assert f"Who counts: {WHO} You answered: Keep every row." in words
    # positive control: a question that breaks the frame is never asked and records nothing
    refused = world.call(ctx, ws, "ask_researcher", **_question(header="Who counts as one"))
    assert "error" in refused and "topic label" in refused["error"]
    assert len(ctx.questions) == 1 and len(ws.get(OWN_QUESTIONS)) == 1


def test_a_number_the_agent_typed_or_a_column_with_no_release_is_refused(tmp_path):
    ctx, ws = _ready(tmp_path)
    typed = world.call(ctx, ws, "ask_researcher", **_question(options=_options(label="Top 5")))
    assert typed["check"] != "accepted" and "digit" in str(typed)
    unseen = world.call(ctx, ws, "ask_researcher", **_question(released=["JobSat"]))
    assert "no release shows the levels of JobSat" in str(unseen)
    assert ctx.questions == [] and ws.get(OWN_QUESTIONS) is None
    # positive control: the same question in words over a released column is asked
    assert world.call(ctx, ws, "ask_researcher", **_question())["by"] == "researcher"


def test_the_budget_of_questions_of_the_agents_own_holds(tmp_path):
    ctx, ws = _ready(tmp_path)
    # a run's settings merge the engine's ask_limit; the stub has the stage's only
    limit = getattr(ctx.settings, "ask_limit", ASK_LIMIT)
    for _ in range(limit):
        assert world.call(ctx, ws, "ask_researcher", **_question())["by"] == "researcher"
    spent = world.call(ctx, ws, "ask_researcher", **_question())
    assert "are spent" in str(spent) and len(ctx.questions) == limit
    assert len(ws.get(OWN_QUESTIONS)) == limit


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


def test_a_part_weighed_and_kept_is_shown_with_its_reason_and_changes_nothing(tmp_path):
    ctx, ws = _ready(tmp_path)
    with bound_workspace(ws):
        before = plan_words(ws)
    kept = {
        "hypothesis_id": "H1",
        "part": "exposure_form",
        "considered": "a separate effect for each level of the code",
        "reason": "the question asks for one trend, and the levels are ordered",
    }
    assert world.call(ctx, ws, "keep_design", **kept)["check"] == "accepted"
    again = {**kept, "reason": "the question asks for one trend across ordered levels"}
    world.call(ctx, ws, "keep_design", **again)
    assert len(ws.get(CONSIDERED)) == 1, "weighing a part again replaces the record"
    with bound_workspace(ws):
        assert plan_words(ws) == before
        words = workbench_question_words(ws, "")
    assert (
        "H1 exposure form: considered a separate effect for each level of the code; kept as code "
        "built it, because the question asks for one trend across ordered levels" in words
    )
    # positive control: a reason with a number is refused
    digit = world.call(ctx, ws, "keep_design", **{**kept, "reason": "the slope is below 0.5 here"})
    assert "digit" in str(digit) and len(ws.get(CONSIDERED)) == 1


def test_the_lock_of_a_workbench_run_states_its_own_task_with_everything_open(tmp_path):
    _, ws, _ = _built(tmp_path)
    lock = next(i for i in CONTRACT if i.key == "lock")
    status = ItemStatus(key="lock", state=ItemState.red, reason="the plan is ready")
    with bound_workspace(ws):
        task = _task(harness_spec(), lock, status, ws)
    assert task.startswith("Judge and improve the design of this plan with the researcher")
    assert "Repair contract item lock" not in task and "What is open now:" in task
    gaps = state.gaps_of(ws)
    assert gaps and f"- {gaps[0]['kind']} at {gaps[0]['field']}: " in task
    # positive control: outside a workbench run the lock states no task of its own, so the
    # harness gives it the repair words of every item (tests/harness/test_attempt_notes.py)
    ws.put(state.KEY, {**ws.get(state.KEY), "on": False}, Actor.code)
    assert lock_task(ws) == ""


def test_the_lock_reminder_says_what_lock_plan_waits_for_in_the_same_answer(tmp_path, monkeypatch):
    _, ws, _ = _built(tmp_path)
    lock = ActionType(name=LOCK_PLAN, group=ActionGroup.object_drafting)
    monkeypatch.setattr(guards, "_unasked", lambda _ws: {"timing": "nobody asked the timing"})
    monkeypatch.setattr(guards, "unmeasured_words", lambda _ws: "the power is not measured")
    with bound_workspace(ws):
        said = guards.workbench_guard(lock, {"explanation": "words"})
    assert said.startswith("these can still be put right") and "nobody asked the timing" in said
    assert said.endswith("Before lock_plan can ask the researcher, also: the power is not measured")
    # positive control: with nothing the lock waits for, the reminder names only what is open
    monkeypatch.setattr(guards, "unmeasured_words", lambda _ws: "")
    with bound_workspace(ws):
        assert "Before lock_plan" not in guards.workbench_guard(lock, {"explanation": "words"})
