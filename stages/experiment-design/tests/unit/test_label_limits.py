"""The label a diagnosis allows: the limits it records, the SESOI sensitivity it shows, and the
rule that no estimate of the data is in the workspace before the unseal."""

import json
from collections.abc import Iterator
from typing import Any

from logos_engine.harness import Actor

from logos_experiment_design.plan import assemble
from logos_experiment_design.report.render import LABEL_SCOPE, render_sap
from logos_experiment_design.tools import diagnosis as tool
from logos_experiment_design.workspace import limits_of
from tests.support import world
from tests.support.world import call


def planned_world(tmp_path, **settings):
    ctx, ws = world.world(tmp_path, settings=settings)
    world.fill(ctx, ws, until="design_diagnosis")
    return ctx, ws


def test_a_twin_that_cuts_the_tails_makes_the_label_exploratory(tmp_path, monkeypatch):
    ctx, ws = planned_world(tmp_path)
    monkeypatch.setattr(
        tool.science_label,
        "spread_gap",
        lambda frame, answer, names: {"sd_max_rel_diff": 0.78, "sd_column": "JobSat"},
    )
    shown = call(ctx, ws, "run_diagnosis", hypothesis_ids=["H1"])["diagnosed"]["H1"]
    assert shown["label_must_be"] == "exploratory"
    assert "JobSat" in shown["label_limits"][0] and "78%" in shown["label_limits"][0]
    assert shown["power"] > ctx.settings.min_power  # the power alone would allow confirmatory
    refused = call(ctx, ws, "set_decision_rule", **world.RULES[0])
    assert "must be exploratory" in refused["error"] and "cuts the tails" in refused["error"]
    assert call(ctx, ws, "set_decision_rule", **{**world.RULES[0], "label": "exploratory"})["ok"]


def test_a_twin_within_the_setting_leaves_the_label_to_the_power(tmp_path):
    ctx, ws = planned_world(tmp_path)
    shown = call(ctx, ws, "run_diagnosis", hypothesis_ids=["H3"])["diagnosed"]["H3"]
    assert shown["label_limits"] == [] and shown["label_must_be"] == "confirmatory"
    assert shown["fidelity"]["sd_max_rel_diff"] < ctx.settings.twin_sd_max


def test_power_within_its_monte_carlo_error_of_min_power_makes_the_label_exploratory(tmp_path):
    ctx, ws = planned_world(tmp_path, min_power=0.5, power_mcse_factor=100.0)
    shown = call(ctx, ws, "run_diagnosis", hypothesis_ids=["H2"])["diagnosed"]["H2"]
    assert shown["power"] >= 0.5
    assert "Monte Carlo error" in shown["label_limits"][0]
    assert shown["label_must_be"] == "exploratory"


def test_the_summary_reports_the_time_and_the_sensitivity_of_the_sesoi(tmp_path):
    ctx, ws = planned_world(tmp_path)
    shown = call(ctx, ws, "run_diagnosis", hypothesis_ids=["H1"])["diagnosed"]["H1"]
    assert shown["seconds"] > 0
    points = shown["sesoi_sensitivity"]["points"]
    assert [p["sesoi"] for p in points] == [0.25, 0.5, 1.0]  # half, planned and double of 0.5
    assert [p["power"] for p in points] == sorted(p["power"] for p in points)


def test_the_label_line_says_that_it_speaks_of_power_only(planned):
    _, ws = planned
    text = render_sap(assemble(ws))
    assert LABEL_SCOPE in text and "says nothing about whether the claim is true" in text


def test_the_label_reason_states_the_limit_that_forced_an_exploratory_label(tmp_path, monkeypatch):
    ctx, ws = planned_world(tmp_path)
    monkeypatch.setattr(
        tool.science_label,
        "spread_gap",
        lambda frame, answer, names: {"sd_max_rel_diff": 0.78, "sd_column": "JobSat"},
    )
    call(ctx, ws, "run_diagnosis", hypothesis_ids=["H1"])
    call(ctx, ws, "set_decision_rule", **{**world.RULES[0], "label": "exploratory"})
    item = next(h for h in assemble(ws).hypotheses if h["id"] == "H1")
    assert item["label"] == "exploratory"
    assert "but a limit keeps the label exploratory" in item["label_reason"]
    assert "cuts the tails" in item["label_reason"]


def test_the_limitations_of_the_diagram_are_in_the_sap(planned):
    _, ws = planned
    dags = ws.get("dags")
    limit = {"kind": "residual_confounding", "text": "SocialStatus stays open and unmeasured."}
    ws.put("dags", {**dags, "H1": {**dags["H1"], "limitations": [limit]}}, Actor.code)
    assert "- Limitation: SocialStatus stays open and unmeasured." in render_sap(assemble(ws))


def test_a_recorded_tail_choice_reaches_the_plan_and_the_sap(planned):
    _, ws = planned
    ws.put("tail_choices", {"H1": {"JobSat": "the scale is bounded"}}, Actor.code)
    plan = assemble(ws)
    item = next(h for h in plan.hypotheses if h["id"] == "H1")
    assert item["tail_choices"] == {"JobSat": "the scale is bounded"}
    assert "- Tail choice: JobSat stays on its raw scale: the scale is bounded." in render_sap(plan)


def test_the_tail_limit_is_a_setting(tmp_path):
    ctx, ws = planned_world(tmp_path, tail_ratio_limit=1.0)
    assert limits_of(ws).tail_ratio_limit == 1.0
    assert ctx.settings.tail_ratio_limit == 1.0


def test_the_sensitivity_is_in_the_sap(planned):
    _, ws = planned
    text = render_sap(assemble(ws))
    assert "Sensitivity of the power to the SESOI" in text and "standard deviations" in text


def numbers(value: Any) -> Iterator[float]:
    if isinstance(value, bool):
        return
    if isinstance(value, int | float):
        yield float(value)
    elif isinstance(value, dict):
        for item in value.values():
            yield from numbers(item)
    elif isinstance(value, list):
        for item in value:
            yield from numbers(item)


def workspace_holds(ws, target: float) -> bool:
    """Whether any number of any object of the workspace equals ``target`` (or its negative) to
    six significant digits."""
    for name in ws.names():
        stored = json.loads(json.dumps(ws.get(name), default=str))
        if any(abs(abs(x) - abs(target)) <= 1e-6 * abs(target) for x in numbers(stored)):
            return True
    return False


def test_no_estimate_of_the_data_is_in_the_workspace_before_the_unseal(tmp_path):
    ctx, ws = planned_world(tmp_path)
    call(ctx, ws, "run_diagnosis", hypothesis_ids=["H1"])
    frame = world.make_frame()
    remote = frame["JobSat"][frame["RemoteWork"] == "Remote"].mean()
    in_person = frame["JobSat"][frame["RemoteWork"] == "In-person"].mean()
    estimate = float(remote - in_person)
    assert abs(estimate) > 0.1  # a real effect, so the check below has something to find
    assert not workspace_holds(ws, estimate)
    # positive control: the matcher finds the value once an agent writes it into the workspace
    ws.put("probe", {"mean_difference": estimate}, Actor.agent)
    assert workspace_holds(ws, estimate)
