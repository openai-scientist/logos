"""The origin of the SESOI is typed and checked: a card the hypothesis cites, the scale of the
instrument, a recorded reply of the researcher, or a convention that code computes."""

import pytest
from logos_engine.harness import Actor
from pydantic import ValidationError

from logos_experiment_design import releases
from logos_experiment_design.plan import _rule, assemble
from logos_experiment_design.report.render import _decision_lines
from logos_experiment_design.tools import decision
from logos_experiment_design.tools.decision import CONVENTION_NOTE, SMALL_BY_METRIC, rule_problems
from logos_experiment_design.workspace import mapping, put
from tests.support import world
from tests.support.world import call


def planned_to_rules(tmp_path, *, frame=None, hypothesis_set=None):
    """A workspace with the estimands and the programs of every hypothesis written."""
    ctx, ws = world.world(tmp_path, frame=frame, hypothesis_set=hypothesis_set)
    world.fill(ctx, ws, until="decision_rules")
    return ctx, ws


def rule(index, kind, **changes):
    base = {k: v for k, v in world.RULES[index].items() if k != "sesoi"}
    return {**base, "sesoi_source_kind": kind, **changes}


def test_the_tool_requires_a_source_kind(tmp_path):
    ctx, ws = planned_to_rules(tmp_path)
    without = {k: v for k, v in world.RULES[0].items() if k != "sesoi_source_kind"}
    with pytest.raises(ValidationError, match="sesoi_source_kind"):
        call(ctx, ws, "set_decision_rule", **without)
    with pytest.raises(ValidationError, match="sesoi_source_kind"):
        call(ctx, ws, "set_decision_rule", **{**without, "sesoi_source_kind": "a hunch"})


def test_literature_names_a_card_the_hypothesis_cites(tmp_path):
    hypothesis_set = world.set_dict()
    hypothesis_set["hypotheses"][0]["evidence_trail"] = [
        {"cell": {"exposure": "x", "outcome": "y"}, "card_ids": ["card-7"]}
    ]
    ctx, ws = planned_to_rules(tmp_path, hypothesis_set=hypothesis_set)
    asked = {**rule(0, "literature"), "sesoi": 0.5}
    unknown = call(ctx, ws, "set_decision_rule", **asked, sesoi_card_id="card-9")["error"]
    assert "card-9" in unknown and "card-7" in unknown
    missing = call(ctx, ws, "set_decision_rule", **asked)["error"]
    assert "sesoi_card_id None is not a card" in missing
    assert call(ctx, ws, "set_decision_rule", **asked, sesoi_card_id="card-7")["ok"]
    stored = ws.get("decision_rules")["H1"]
    assert stored["sesoi_source_kind"] == "literature" and stored["sesoi_card_id"] == "card-7"


def test_literature_is_refused_when_the_hypothesis_cites_no_card(tmp_path):
    ctx, ws = planned_to_rules(tmp_path)
    refused = call(ctx, ws, "set_decision_rule", **rule(0, "literature"), sesoi=0.5)["error"]
    assert "cites are none" in refused and "instrument, researcher or convention" in refused


def test_instrument_needs_a_numeric_ordered_outcome_in_outcome_units(tmp_path):
    ctx, ws = planned_to_rules(tmp_path)
    assert call(ctx, ws, "set_decision_rule", **world.RULES[0])["ok"]
    # eta_squared is a share of variance: no scale gives it a meaning
    unitless = call(
        ctx, ws, "set_decision_rule", **{**world.RULES[2], "sesoi_source_kind": "instrument"}
    )
    assert "needs a SESOI in outcome units" in unitless["error"]
    # the log of pay is no longer the units of the dictionary
    logged = call(
        ctx, ws, "set_decision_rule", **{**world.RULES[1], "sesoi_source_kind": "instrument"}
    )
    assert "outcome is transformed" in logged["error"]


def test_instrument_refuses_an_outcome_that_is_no_numeric_scale(tmp_path):
    ctx, ws = planned_to_rules(tmp_path)
    rows = [
        {**r, "measure": "nominal"} if r["column"] == "JobSat" else r for r in ws.get("variables")
    ]
    put(ws, "variables", rows)
    refused = call(ctx, ws, "set_decision_rule", **world.RULES[0])["error"]
    assert "ordered or bounded numeric scale" in refused and "JobSat" in refused


def test_researcher_needs_a_recorded_reply(tmp_path):
    ctx, ws = planned_to_rules(tmp_path)
    ctx.reply = ("agent", "approve", "")  # a run in auto mode applies the recommended option itself
    refused = call(ctx, ws, "set_decision_rule", **world.RULES[2])["error"]
    assert "no researcher answered" in refused and ws.get("decision_rules") is None
    ctx.reply = ("researcher", "reject", "0.2 on the eta scale")
    refused = call(ctx, ws, "set_decision_rule", **world.RULES[2])["error"]
    assert "did not accept 0.3" in refused and "0.2 on the eta scale" in refused
    ctx.reply = ("researcher", "approve", "")
    assert call(ctx, ws, "set_decision_rule", **world.RULES[2])["ok"]
    assert "H3" in ws.get("sesoi_statements") and "0.3" in ctx.asked[-1]


def test_a_researcher_rule_without_a_matching_reply_fails_the_check(tmp_path):
    ctx, ws = planned_to_rules(tmp_path)
    assert call(ctx, ws, "set_decision_rule", **world.RULES[2])["ok"]
    changed = {**ws.get("decision_rules")["H3"], "sesoi": 0.4}
    found = rule_problems(ws, "H3", changed)
    assert any("no recorded reply of the researcher states the SESOI 0.4" in p for p in found)
    assert not rule_problems(ws, "H3", ws.get("decision_rules")["H3"])


def test_convention_is_computed_from_the_released_spread(tmp_path):
    ctx, ws = planned_to_rules(tmp_path)
    asked = rule(0, "convention", sesoi_source="a small standardized effect")
    result = call(ctx, ws, "set_decision_rule", **asked)
    spread = releases.released_sd(ws, "JobSat")
    assert spread is not None and spread > 0
    assert result["ok"] and result["note"] == CONVENTION_NOTE
    assert result["sesoi"] == pytest.approx(0.2 * spread, rel=1e-3)
    stored = ws.get("decision_rules")["H1"]
    assert stored["sesoi"] == result["sesoi"] and stored["sesoi_source_kind"] == "convention"
    assert (
        "generic convention" in result["note"]
        and "not a judgment about the field" in result["note"]
    )


def test_convention_follows_the_released_spread(tmp_path):
    """Positive control: a table twice as spread out gives twice the SESOI."""
    narrow = world.make_frame()
    wide = narrow.assign(JobSat=(narrow["JobSat"] - narrow["JobSat"].mean()) * 2 + 20)
    values = []
    for name, frame in (("narrow", narrow), ("wide", wide)):
        folder = tmp_path / name
        folder.mkdir()
        ctx, ws = planned_to_rules(folder, frame=frame)
        asked = rule(0, "convention")
        values.append(call(ctx, ws, "set_decision_rule", **asked)["sesoi"])
    assert values[1] == pytest.approx(2 * values[0], rel=1e-2)
    assert values[0] != values[1]


def _slope_world(monkeypatch, spreads, *, measure="scale", transforms=()):
    program = {"exposure": ["pay"], "outcome": ["sat"], "transforms": list(transforms)}
    rows = {
        "pay": {"type": "numeric", "measure": measure},
        "sat": {"type": "numeric", "measure": "ordinal"},
    }
    monkeypatch.setattr(decision, "_metric", lambda _ws, _hid: "linear_coefficient")
    monkeypatch.setattr(
        decision, "hypothesis_of", lambda _ws, _hid: {"exposure": ["pay"], "outcome": ["sat"]}
    )
    monkeypatch.setattr(decision, "variables_of", lambda _ws: rows)
    monkeypatch.setattr(
        decision, "mapping", lambda _ws, key: {"H1": program} if key == "programs" else {}
    )
    monkeypatch.setattr(releases, "released_sd", lambda _ws, column: spreads.get(column))


def test_the_convention_of_a_slope_does_not_depend_on_the_unit_of_the_exposure(monkeypatch):
    _slope_world(monkeypatch, {"sat": 2.0, "pay": 50_000.0})
    dollars = decision.convention_value(None, "H1")[0]
    _slope_world(monkeypatch, {"sat": 2.0, "pay": 50.0})
    thousands = decision.convention_value(None, "H1")[0]
    assert dollars == pytest.approx(0.2 * 2.0 / 50_000.0)
    assert thousands == pytest.approx(dollars * 1000.0)


def test_the_convention_of_a_coded_exposure_stays_in_outcome_units(monkeypatch):
    _slope_world(monkeypatch, {"sat": 2.0, "pay": 50.0}, measure="ordinal")
    assert decision.convention_value(None, "H1")[0] == pytest.approx(0.4)


def test_the_convention_of_a_slope_refuses_a_transformed_or_unreleased_exposure(monkeypatch):
    _slope_world(monkeypatch, {"sat": 2.0, "pay": 50.0}, transforms=[{"variables": ["pay"]}])
    value, why = decision.convention_value(None, "H1")
    assert value is None and "pay is transformed" in why
    _slope_world(monkeypatch, {"sat": 2.0})
    value, why = decision.convention_value(None, "H1")
    assert value is None and "no spread of pay" in why


def test_convention_refuses_a_number_the_model_passes(tmp_path):
    ctx, ws = planned_to_rules(tmp_path)
    refused = call(ctx, ws, "set_decision_rule", **rule(0, "convention"), sesoi=0.5)["error"]
    assert "takes no sesoi" in refused and ws.get("decision_rules") is None


def test_convention_for_a_standardized_metric_is_its_conventional_small_effect(tmp_path):
    ctx, ws = planned_to_rules(tmp_path)
    result = call(ctx, ws, "set_decision_rule", **rule(2, "convention"))
    assert result["sesoi"] == SMALL_BY_METRIC["eta_squared"] == 0.01


def test_convention_refuses_a_metric_without_a_convention_and_names_the_others(tmp_path):
    ctx, ws = planned_to_rules(tmp_path)
    refused = call(ctx, ws, "set_decision_rule", **rule(1, "convention"))["error"]
    # H2 reads the log of pay: the spread of the raw column is not its unit
    assert (
        "transformed or not numeric" in refused
        and "literature, instrument or researcher" in refused
    )
    ws.put(
        "estimands",
        {
            **ws.get("estimands"),
            "H3": {**ws.get("estimands")["H3"], "effect_measure": "likelihood_ratio"},
        },
        Actor.agent,
    )
    refused = call(ctx, ws, "set_decision_rule", **rule(2, "convention"))["error"]
    assert "no generic convention fits likelihood_ratio" in refused


def test_a_typed_convention_value_fails_the_check(tmp_path):
    ctx, ws = planned_to_rules(tmp_path)
    call(ctx, ws, "set_decision_rule", **rule(0, "convention"))
    stored = ws.get("decision_rules")["H1"]
    found = rule_problems(ws, "H1", {**stored, "sesoi": 0.9})
    assert any("which code computes" in p for p in found)


def test_the_plan_states_the_kind_and_the_card(tmp_path):
    hypothesis_set = world.set_dict()
    hypothesis_set["hypotheses"][0]["evidence_trail"] = [
        {"cell": {"exposure": "x", "outcome": "y"}, "card_ids": ["card-7"]}
    ]
    ctx, ws = planned_to_rules(tmp_path, hypothesis_set=hypothesis_set)
    call(
        ctx,
        ws,
        "set_decision_rule",
        **{**rule(0, "literature"), "sesoi": 0.5},
        sesoi_card_id="card-7",
    )
    call(ctx, ws, "set_decision_rule", **world.RULES[1])
    shown = {h["id"]: h["decision_rule"] for h in assemble(ws).hypotheses}
    assert (
        shown["H1"]["sesoi_source_kind"] == "literature"
        and shown["H1"]["sesoi_card_id"] == "card-7"
    )
    assert shown["H2"]["sesoi_source_kind"] == "researcher" and "sesoi_card_id" not in shown["H2"]


def test_a_sesoi_changed_after_a_diagnosis_stays_visible_in_the_plan(tmp_path):
    ctx, ws = world.world(tmp_path)
    world.fill(ctx, ws, until="design_diagnosis")
    assert "error" not in call(ctx, ws, "run_diagnosis", hypothesis_ids=["H1"])
    before = world.RULES[0]
    assert "error" not in call(ctx, ws, "set_decision_rule", **before)
    assert "sesoi_revisions" not in mapping(ws, "decision_rules")["H1"]  # the same bar: no change
    power = mapping(ws, "diagnosis")["H1"]["power"]["value"]
    moved = {**before, "sesoi": before["sesoi"] * 1.5}
    assert "error" not in call(ctx, ws, "set_decision_rule", **moved)
    stated = {"from": before["sesoi"], "to": moved["sesoi"], "power_seen": power}
    assert mapping(ws, "decision_rules")["H1"]["sesoi_revisions"] == [stated]
    assert _rule(ws, "H1")["sesoi_revisions"] == [stated]
    line = _decision_lines({"decision_rule": _rule(ws, "H1")})[-1]
    assert "SESOI changed from" in line and "after a design diagnosis showed power" in line


def test_a_sesoi_changed_before_any_diagnosis_says_so(tmp_path):
    ctx, ws = world.world(tmp_path)
    world.fill(ctx, ws, until="design_diagnosis")
    first = world.RULES[0]
    moved = {**first, "sesoi": first["sesoi"] * 1.5}
    assert "error" not in call(ctx, ws, "set_decision_rule", **moved)
    line = _decision_lines({"decision_rule": _rule(ws, "H1")})[-1]
    assert "before any design diagnosis" in line
