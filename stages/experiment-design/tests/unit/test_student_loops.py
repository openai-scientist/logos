"""The preview of the plan on fake data, the student's own forecast kept in the lock, and the
literature range carried into the plan."""

import pytest
from logos_contract.handoff import Lock

from logos_experiment_design import items
from logos_experiment_design.plan import assemble
from logos_experiment_design.preview import preview_words
from logos_experiment_design.tools.lock import lock_question_words, lock_refusal
from logos_experiment_design.tools.student_forecast import probability_of
from logos_experiment_design.workspace import mapping, put
from tests.support import world
from tests.support.world import call


@pytest.fixture
def ready(tmp_path):
    ctx, ws = world.world(tmp_path)
    world.fill(ctx, ws, until="lock")
    return ctx, ws


# -- the preview -------------------------------------------------------------------------------


def test_the_preview_shows_two_results_and_the_no_effect_one_rejects_near_alpha(ready):
    _, ws = ready
    text = preview_words(ws)
    assert "reads none of your real outcomes" in text
    entry = mapping(ws, "diagnosis")["H1"]
    sesoi = world.RULES[0]["sesoi"]
    assert f"Effect equal to the margin ({sesoi:g})" in text
    assert "| No effect | about 0 |" in text
    rate = entry["null"]["false_positive_rate"]
    assert f"rejects no effect at level {entry['alpha']:g} in {rate:.1%}" in text
    # the permutations of the diagnosis reject a null twin at about the level of the test
    assert abs(entry["null"]["false_positive_rate"] - entry["alpha"]) <= 0.04
    assert text.count("| No effect |") == 3 and text.count("| Effect equal to the margin") == 3


def test_the_preview_is_empty_without_a_diagnosis(tmp_path):
    ctx, ws = world.world(tmp_path)
    world.fill(ctx, ws, until="design_diagnosis")
    assert preview_words(ws) == ""


def test_the_lock_question_carries_the_preview(ready):
    _, ws = ready
    assert preview_words(ws) in lock_question_words(ws)


# -- the student's forecast ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("0.9", 0.9),
        ("70%", 0.7),
        (" 0.25 ", 0.25),
        ("1", None),
        ("0", None),
        ("120%", None),
        ("maybe", None),
    ],
)
def test_a_reply_is_read_as_a_probability_inside_the_bounds(text, expected):
    assert probability_of(text) == expected


def student_ready(tmp_path):
    ctx, ws = world.world(tmp_path)
    world.fill(ctx, ws, until="lock")
    ctx.asked.clear()
    return ctx, ws


def test_a_typed_probability_is_kept_in_the_lock_next_to_the_model_forecast(tmp_path):
    ctx, ws = student_ready(tmp_path)
    ctx.reply = ("researcher", "other", "0.9")
    result = call(ctx, ws, "record_student_forecasts")
    assert result == {"ok": True, "recorded": ["H1", "H2", "H3"], "not_read": []}
    assert len(ctx.asked) == 3 and all("how likely" in q for q in ctx.asked)
    ctx.reply = ("researcher", "approve", "")
    assert call(ctx, ws, "lock_plan").get("ok")
    forecasts = Lock.model_validate(ws.get("lock")).forecasts
    assert [(f.probability, f.student_probability) for f in forecasts] == [
        (0.6, 0.9),
        (0.35, 0.9),
        (0.5, 0.9),
    ]
    assert items.check_lock(ws).ok


def test_the_even_option_records_one_half_and_skip_records_nothing(tmp_path):
    ctx, ws = student_ready(tmp_path)
    ctx.reply = ("researcher", "even", "")
    call(ctx, ws, "record_student_forecasts")
    assert mapping(ws, "student_forecasts") == {"H1": 0.5, "H2": 0.5, "H3": 0.5}
    (tmp_path / "skipped").mkdir()
    ctx2, ws2 = student_ready(tmp_path / "skipped")
    ctx2.reply = ("researcher", "skip", "")
    assert call(ctx2, ws2, "record_student_forecasts")["recorded"] == []
    assert mapping(ws2, "student_forecasts") == {}


def test_an_answer_that_is_not_the_researchers_stores_no_forecast(tmp_path):
    ctx, ws = student_ready(tmp_path)
    ctx.reply = ("agent", "skip", "")
    result = call(ctx, ws, "record_student_forecasts")
    assert result["recorded"] == [] and mapping(ws, "student_forecasts") == {}


def test_a_reply_that_is_no_probability_is_reported_and_not_stored(tmp_path):
    ctx, ws = student_ready(tmp_path)
    ctx.reply = ("researcher", "other", "very likely")
    result = call(ctx, ws, "record_student_forecasts")
    assert result["not_read"] == ["H1", "H2", "H3"] and mapping(ws, "student_forecasts") == {}


def test_the_student_forecasts_are_asked_once(tmp_path):
    ctx, ws = student_ready(tmp_path)
    call(ctx, ws, "record_student_forecasts")
    assert "recorded already" in call(ctx, ws, "record_student_forecasts")["error"]


def test_the_lock_does_not_wait_for_the_student_and_keeps_the_old_form_without_them(ready):
    ctx, ws = ready
    assert lock_refusal(ws) is None
    assert call(ctx, ws, "lock_plan").get("ok")
    stored = ws.get("lock")
    assert all("student_probability" not in f for f in stored["forecasts"])


# -- the literature range in the plan --------------------------------------------------------


def test_the_prior_effect_range_reaches_the_plan_and_is_left_out_when_empty(ready):
    _, ws = ready
    assert all("prior_effect_range" not in h for h in assemble(ws).hypotheses)
    found = {"measure": "correlation", "low": 0.06, "high": 0.2, "card_ids": ["card-7"]}
    held = [
        {**h, "prior_effect_range": found} if h["id"] == "H1" else h for h in ws.get("hypotheses")
    ]
    put(ws, "hypotheses", held)
    shown = {h["id"]: h for h in assemble(ws).hypotheses}
    assert shown["H1"]["prior_effect_range"] == found
    assert "prior_effect_range" not in shown["H2"]
