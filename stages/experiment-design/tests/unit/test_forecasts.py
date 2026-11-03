"""The forecast record: one model forecast per hypothesis, kept in the lock, deciding nothing."""

import pytest
from logos_contract.actions import Level, PermissionPolicy, Presence, Preset
from logos_contract.handoff import Forecast, Lock
from logos_engine.harness import effective_level

from logos_experiment_design import items
from logos_experiment_design.tools import ACTIONS
from logos_experiment_design.tools.forecast import forecast_problems
from logos_experiment_design.tools.lock import lock_refusal
from logos_experiment_design.workspace import mapping, put
from tests.support import world
from tests.support.world import call


def entry(probability=0.5, reason="the cards agree on the sign"):
    return {"probability": probability, "reason": reason}


@pytest.fixture
def ready(tmp_path):
    """Every item before the forecasts is met; the forecasts and the prior knowledge are not."""
    ctx, ws = world.world(tmp_path)
    world.fill(ctx, ws, until="forecasts")
    return ctx, ws


def forecast(hid, probability=0.5, reason="the cards agree on the sign"):
    return {"hypothesis_id": hid, "probability": probability, "reason": reason}


@pytest.mark.parametrize("probability", [0.01, 0.5, 0.99])
def test_a_probability_inside_the_bounds_passes(probability):
    assert forecast_problems("H1", entry(probability)) == []


@pytest.mark.parametrize("probability", [0.0, 0.009, 0.991, 1.0, -0.2, float("nan"), None, "0.5"])
def test_a_probability_outside_the_bounds_is_refused(probability):
    problems = forecast_problems("H1", entry(probability))
    assert len(problems) == 1 and "must be a number from 0.01 to 0.99" in problems[0]


@pytest.mark.parametrize("reason", ["", "   ", "two\nlines", "x" * 241])
def test_a_reason_that_is_empty_or_not_one_line_is_refused(reason):
    assert forecast_problems("H1", entry(reason=reason)) != []


def test_a_reason_of_one_line_at_the_limit_passes():
    assert forecast_problems("H1", entry(reason="x" * 240)) == []


def test_the_tool_refuses_a_probability_outside_the_bounds_and_stores_nothing(ready):
    ctx, ws = ready
    result = call(ctx, ws, "record_forecasts", forecasts=[forecast("H1", 1.0)])
    assert "H1" in result["error"] and "0.01 to 0.99" in result["error"]
    assert mapping(ws, "forecasts") == {}


def test_the_tool_refuses_an_unknown_and_a_repeated_hypothesis(ready):
    ctx, ws = ready
    assert "H9" in call(ctx, ws, "record_forecasts", forecasts=[forecast("H9")])["error"]
    twice = call(ctx, ws, "record_forecasts", forecasts=[forecast("H1"), forecast("H1", 0.4)])
    assert "two forecasts" in twice["error"]
    assert mapping(ws, "forecasts") == {}


def test_a_missing_forecast_turns_the_item_red_and_refuses_the_lock(ready):
    ctx, ws = ready
    assert items.check_forecasts(ws).reason == (
        "H1: it has no forecast; H2: it has no forecast; H3: it has no forecast"
    )
    call(ctx, ws, "record_forecasts", forecasts=[forecast("H1"), forecast("H2")])
    red = items.check_forecasts(ws)
    assert not red.ok and red.reason == "H3: it has no forecast"
    assert "forecasts: H3: it has no forecast" in lock_refusal(ws)


def test_with_every_forecast_recorded_the_item_is_met_and_the_lock_waits_for_nothing_else(ready):
    ctx, ws = ready
    result = call(ctx, ws, "record_forecasts", forecasts=world.FORECASTS["forecasts"])
    assert result == {"ok": True, "recorded": ["H1", "H2", "H3"]}
    assert items.check_forecasts(ws).ok
    assert items.unmet(ws) == []
    assert "record_prior_knowledge" in lock_refusal(ws)  # the one open step, as before


def test_a_later_call_replaces_the_forecast_of_a_hypothesis_only(ready):
    ctx, ws = ready
    call(ctx, ws, "record_forecasts", forecasts=world.FORECASTS["forecasts"])
    call(ctx, ws, "record_forecasts", forecasts=[forecast("H2", 0.8, "a new reason")])
    stored = mapping(ws, "forecasts")
    assert stored["H2"] == {"probability": 0.8, "reason": "a new reason"}
    assert stored["H1"]["probability"] == 0.6


def test_the_lock_keeps_each_forecast(locked):
    _, ws = locked
    stored = ws.get("lock")
    assert {f["hypothesis_id"]: f["probability"] for f in stored["forecasts"]} == {
        "H1": 0.6,
        "H2": 0.35,
        "H3": 0.5,
    }
    assert Lock.model_validate(stored).forecasts[0] == Forecast(
        hypothesis_id="H1", probability=0.6, reason="the literature reports this link"
    )
    assert items.check_lock(ws).ok


def test_a_forecast_changed_after_the_lock_no_longer_matches_it(tmp_path):
    ctx, ws = world.world(tmp_path)
    world.fill(ctx, ws, until="lock")
    assert call(ctx, ws, "lock_plan").get("ok")
    put(ws, "forecasts", {**mapping(ws, "forecasts"), "H1": entry(0.9)})
    assert items.check_lock(ws).reason == "the lock does not match the plan: forecasts differ"


@pytest.mark.parametrize("preset", list(Preset))
@pytest.mark.parametrize("presence", list(Presence))
def test_recording_a_forecast_opens_no_question_at_any_preset(preset, presence):
    policy = PermissionPolicy(presets={"experiment_design": preset}, presence=presence)
    action = ACTIONS["experiment_design.record_forecasts"]
    assert effective_level(action, policy, "experiment_design") is Level.auto


def test_a_lock_without_forecasts_still_parses_and_keeps_its_form(locked):
    _, ws = locked
    old = {k: v for k, v in ws.get("lock").items() if k != "forecasts"}
    parsed = Lock.model_validate(old)
    assert parsed.forecasts == []
    assert "forecasts" not in parsed.model_dump(mode="json")
