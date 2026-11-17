"""The researcher's margin outlives the stage run it was given in: ask_margin keeps it for the
project, and a later stage run on the same file uses it for the same pair of columns and the same
question, names it in the lock question, and asks it again when the agent calls."""

from __future__ import annotations

from logos_contract.artifacts import ANSWER_KEPT, PROJECT_VIEWS, EarlierAnswer, ProjectViews
from logos_engine.context import OTHER_OPTION
from logos_engine.harness import bound_workspace

import logos_experiment_design.tools.margin as margin_tool
from logos_experiment_design.earlier import carried_lines, carried_of
from logos_experiment_design.plan import assemble
from logos_experiment_design.tools.lock import LOCK_PLAN, plan_words, workbench_question_words
from logos_experiment_design.tools.margin import carry_margins, pair_of
from logos_experiment_design.workbench import state
from tests.support import world
from tests.support.world import input_file
from tests.workbench.test_design import _built

KEPT = f"experiment_design.{ANSWER_KEPT}"


def _given(tmp_path) -> dict:
    """The answer a first stage run kept when the researcher typed 0.5 for H1."""
    ctx, ws, _ = _built(tmp_path / "first")
    ctx.reply = ("researcher", OTHER_OPTION.id, "0.5")
    assert world.call(ctx, ws, "ask_margin", hypothesis_id="H1")["stated"]
    (kept,) = [p for t, p in ctx.events if t == KEPT]
    assert kept["topic"] == "margin" and kept["column"] == pair_of(ws, "H1")
    assert kept["word"] == "0.5" and kept["question"].startswith("For H1: ")
    return kept


def _restarted(tmp_path, *answers: EarlierAnswer):
    ctx, ws, _ = _built(tmp_path / "again")
    views = ProjectViews(run_id="this-run", earlier_answers=list(answers))
    body = views.model_dump(mode="json", by_alias=True)
    ctx.inputs = [*ctx.inputs, input_file(tmp_path, PROJECT_VIEWS, "views.json", body)]
    return ctx, ws


def _carry(ctx, ws) -> list[str]:
    """The prelude's use of earlier margins, inside the workspace a prelude runs in."""
    with bound_workspace(ws):
        return carry_margins(ctx, ws)


def _earlier(kept: dict, **change) -> EarlierAnswer:
    fields = {**kept, "run_id": "this-run", "record_id": "rec-1", **change}
    return EarlierAnswer(**fields)


def test_a_margin_given_earlier_in_this_run_is_used_and_named(tmp_path):
    ctx, ws = _restarted(tmp_path, _earlier(_given(tmp_path)))
    assert _carry(ctx, ws) == ["H1"]
    statement = ws.get("sesoi_statements")["H1"]
    rule = ws.get("decision_rules")["H1"]
    assert rule["sesoi"] == 0.5 and rule["sesoi_source_kind"] == "researcher"
    assert "earlier in this run" in str(statement)
    assert rule["sesoi_carried"] == "earlier in this run"
    assert "used again without asking" in rule["sesoi_source"]
    gaps = {(g["kind"], g["field"]) for g in state.gaps_of(ws)}
    assert ("sesoi_not_set", "H1") not in gaps and ("sesoi_not_set", "H2") in gaps
    assert carried_of(ws, "margin")["H1"]["where"] == "earlier in this run"
    assert any("smallest effect that matters for H1: 0.5" in line for line in carried_lines(ws))
    assert not ctx.asked, "nothing is asked"


def test_positive_control_another_pair_or_another_question_is_not_used(tmp_path):
    kept = _given(tmp_path)
    other_pair = _earlier(kept, column="Nobody|Nothing")
    other_question = _earlier(kept, question="For H1: a question this run does not put")
    ctx, ws = _restarted(tmp_path, other_pair, other_question)
    assert _carry(ctx, ws) == []
    assert ws.get("decision_rules")["H1"]["sesoi"] is None
    assert ("sesoi_not_set", "H1") in {(g["kind"], g["field"]) for g in state.gaps_of(ws)}
    assert carried_lines(ws) == []


def test_a_used_margin_is_asked_again_and_a_new_value_replaces_it(tmp_path):
    ctx, ws = _restarted(tmp_path, _earlier(_given(tmp_path)))
    assert _carry(ctx, ws) == ["H1"]
    ctx.reply = ("researcher", "unknown", "")
    unasked = world.call(ctx, ws, "ask_margin", hypothesis_id="H1")
    assert not ctx.asked and unasked["stated"], "the agent alone puts no question answered before"
    assert "says to change it" in unasked["note"]
    # the researcher declines the lock and says so (this world keeps no decision log to hold it)
    said = {LOCK_PLAN: ["change the margin of H1"]}
    ws.researcher_words = lambda action=None: said.get(action, [])
    result = world.call(ctx, ws, "ask_margin", hypothesis_id="H1")
    assert len(ctx.asked) == 1, "the researcher who wants to change it is asked"
    assert result["stated"] and "earlier answer stays" in result["note"]
    assert ws.get("decision_rules")["H1"]["sesoi"] == 0.5
    ctx.reply = ("researcher", OTHER_OPTION.id, "0.7")
    assert world.call(ctx, ws, "ask_margin", hypothesis_id="H1")["stated"]
    assert ws.get("decision_rules")["H1"]["sesoi"] == 0.7
    assert "sesoi_carried" not in ws.get("decision_rules")["H1"], "the new answer is this run's"
    assert carried_of(ws, "margin") == {} and carried_lines(ws) == []
    # positive control: a margin answered in this stage run is not asked again
    asked = len(ctx.asked)
    assert world.call(ctx, ws, "ask_margin", hypothesis_id="H1")["note"] == "asked already"
    assert len(ctx.asked) == asked


def test_the_prelude_of_a_restarted_stage_run_uses_it_and_the_lock_question_names_it(
    tmp_path, monkeypatch
):
    kept = _given(tmp_path)
    views = ProjectViews(run_id="this-run", earlier_answers=[_earlier(kept)])
    body = views.model_dump(mode="json", by_alias=True)
    real = world.world

    def with_views(folder, **kwargs):
        ctx, ws = real(folder, **kwargs)
        ctx.inputs = [*ctx.inputs, input_file(folder, PROJECT_VIEWS, "views.json", body)]
        return ctx, ws

    monkeypatch.setattr(world, "world", with_views)
    ctx, ws, _ = _built(tmp_path / "again")
    assert set(carried_of(ws, "margin")) == {"H1"} and not ctx.asked
    assert ws.get("decision_rules")["H1"]["sesoi"] == 0.5
    words = workbench_question_words(ws, "my reading")
    assert "Your earlier answers this plan uses" in words
    assert "smallest effect that matters for H1: 0.5, your answer earlier in this run" in words
    # positive control: a run with no earlier answer names none
    monkeypatch.setattr(world, "world", real)
    _, fresh, _ = _built(tmp_path / "fresh")
    assert "Your earlier answers" not in workbench_question_words(fresh, "my reading")


def test_the_lock_question_puts_the_plan_first_and_names_the_agents_reading_as_its_own(tmp_path):
    from logos_experiment_design.tools.lock import AGENT_READING, plan_words

    _, ws, _ = _built(tmp_path)
    with bound_workspace(ws):
        words = workbench_question_words(ws, "It uses no covariate adjustment.")
        plan = plan_words(ws)
        assert words.startswith(plan)
        assert words.index(AGENT_READING) > words.index(plan)
        assert words.index("It uses no covariate adjustment.") > words.index(AGENT_READING)
        # positive control: with no reading the label is not shown
        assert AGENT_READING not in workbench_question_words(ws, "")


def test_other_words_for_the_unit_of_the_exposure_are_the_same_question():
    """A model writes the unit of a column in the dictionary, and writes it otherwise in the next
    run; the step of the stored numbers is the same on one file."""
    from logos_engine.harness.project import same_question

    from logos_experiment_design.tools.margin import _asked_about

    asked = "For H1: what is the smallest change in hours for each extra unit of edu{} worth it?"
    first, again = asked.format(" (one unit is level code)"), asked.format(" (one unit is code)")
    assert not same_question(first, again), "the words differ"
    assert same_question(_asked_about(first), _asked_about(again))
    assert same_question(_asked_about(first), _asked_about(again.replace("H1", "H2")))
    # positive control: another outcome is another question
    assert not same_question(_asked_about(first), _asked_about(again.replace("hours", "income")))


SHARE = 0.241


def _on_a_share(monkeypatch) -> None:
    """H1 reads an event, ``Yes`` on 24.1% of the rows: its margin is asked in percentage
    points and the test reads a log odds ratio."""
    monkeypatch.setattr(margin_tool, "event_share", lambda _ctx, _ws, hid: ("Yes", SHARE))


def _converted(points: float) -> str:
    value = float(f"{margin_tool.points_to_log_odds(SHARE, points):.4g}")
    return (
        f"{points:g} percentage points on the share of Yes, which is a log odds ratio of "
        f"{value:.4g} at a share of 24.1%"
    )


def test_a_converted_margin_is_shown_as_typed_and_as_what_code_made_of_it(tmp_path, monkeypatch):
    _on_a_share(monkeypatch)
    ctx, ws, _ = _built(tmp_path)
    ctx.reply = ("researcher", OTHER_OPTION.id, "5")
    assert world.call(ctx, ws, "ask_margin", hypothesis_id="H1")["stated"]
    rule = ws.get("decision_rules")["H1"]
    assert rule["sesoi"] != 5, "the test reads the converted value"
    with bound_workspace(ws):
        words = plan_words(ws)
    assert f"Smallest effect that matters: {_converted(5)} (researcher: the value you stated)" in (
        words
    )
    assert f"the researcher stated {_converted(5)}" == rule["sesoi_source"]
    # a margin nobody stated is not called the researcher's
    assert (
        "Smallest effect that matters: none (nobody stated one, so the result says a direction "
        "only)" in words
    )
    assert "None (researcher" not in words
    # positive control: a margin the test reads as typed is shown as typed
    monkeypatch.setattr(margin_tool, "event_share", lambda _ctx, _ws, hid: None)
    ctx.reply = ("researcher", OTHER_OPTION.id, "0.5")
    assert world.call(ctx, ws, "ask_margin", hypothesis_id="H2")["stated"]
    with bound_workspace(ws):
        assert "Smallest effect that matters: 0.5 (researcher: the value you stated)" in (
            plan_words(ws)
        )


def test_the_plan_keeps_a_converted_margin_on_the_scale_the_researcher_stated(
    tmp_path, monkeypatch
):
    _on_a_share(monkeypatch)
    ctx, ws, _ = _built(tmp_path)
    ctx.reply = ("researcher", OTHER_OPTION.id, "5")
    assert world.call(ctx, ws, "ask_margin", hypothesis_id="H1")["stated"]
    monkeypatch.setattr(margin_tool, "event_share", lambda _ctx, _ws, hid: None)
    ctx.reply = ("researcher", OTHER_OPTION.id, "0.5")
    assert world.call(ctx, ws, "ask_margin", hypothesis_id="H2")["stated"]
    with bound_workspace(ws):
        rules = {h["id"]: h["decision_rule"] for h in assemble(ws).hypotheses}
    assert rules["H1"]["sesoi_stated"] == {
        "value": 5.0, "unit": "percentage points", "event": "Yes", "share": SHARE,
    }  # fmt: skip
    assert rules["H1"]["sesoi"] == float(f"{margin_tool.points_to_log_odds(SHARE, 5):.4g}")
    # positive control: a margin the test reads as typed has no other scale to keep
    assert "sesoi_stated" not in rules["H2"] and rules["H2"]["sesoi"] == 0.5


def test_a_converted_margin_used_again_is_shown_as_typed_and_as_used_again(tmp_path, monkeypatch):
    _on_a_share(monkeypatch)
    ctx, ws, _ = _built(tmp_path / "first")
    ctx.reply = ("researcher", OTHER_OPTION.id, "5")
    assert world.call(ctx, ws, "ask_margin", hypothesis_id="H1")["stated"]
    (kept,) = [p for t, p in ctx.events if t == KEPT]
    assert kept["word"] == "5", "the project keeps what the researcher typed"
    ctx, ws = _restarted(tmp_path, _earlier(kept))
    assert _carry(ctx, ws) == ["H1"]
    with bound_workspace(ws):
        words = plan_words(ws)
    assert (
        f"Smallest effect that matters: {_converted(5)} (researcher: your answer earlier in this "
        "run, used again without asking)"
    ) in words
    assert any(
        f"smallest effect that matters for H1: {_converted(5)}, your answer earlier in this run"
        in line
        for line in carried_lines(ws)
    )
