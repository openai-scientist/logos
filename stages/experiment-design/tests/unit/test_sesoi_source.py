"""The origin of the SESOI is typed and checked: a card the hypothesis cites, the scale of the
instrument, a recorded reply of the researcher, or a convention that code computes."""

from types import SimpleNamespace

import numpy as np
import pytest
from logos_engine import AskLimitReached
from logos_engine.harness import Actor
from pydantic import ValidationError

from logos_experiment_design import releases
from logos_experiment_design.plan import _rule, assemble
from logos_experiment_design.report.render import _decision_lines
from logos_experiment_design.tools import decision
from logos_experiment_design.tools.decision import (
    CONVENTION_NOTE,
    SMALL_BY_METRIC,
    SMALL_STANDARDIZED,
    rule_problems,
)
from logos_experiment_design.workspace import mapping, put
from tests.support import world
from tests.support.world import call


def planned_to_rules(tmp_path, *, frame=None, hypothesis_set=None):
    """A workspace with the estimands and the programs of every hypothesis written."""
    ctx, ws = world.world(tmp_path, frame=frame, hypothesis_set=hypothesis_set)
    world.fill(ctx, ws, until="decision_rules")
    return ctx, ws


def declined_rules(tmp_path, *hids, frame=None):
    """The same workspace after the researcher declined the generic margin of ``hids``, which the
    kinds researcher and instrument need; the question that declined it is not counted."""
    ctx, ws = planned_to_rules(tmp_path, frame=frame)
    for hid in hids:
        world.decline_convention(ctx, ws, hid)
    ctx.asked.clear()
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
    # the card is cited, but no quote of it gives the number: a typed value is refused
    typed = call(ctx, ws, "set_decision_rule", **asked, sesoi_card_id="card-7")["error"]
    assert "is not in any quote" in typed and ws.get("decision_rules") is None


def test_literature_is_refused_when_the_hypothesis_cites_no_card(tmp_path):
    ctx, ws = planned_to_rules(tmp_path)
    refused = call(ctx, ws, "set_decision_rule", **rule(0, "literature"), sesoi=0.5)["error"]
    assert "cites are none" in refused and "instrument, researcher or convention" in refused


def test_instrument_needs_a_numeric_ordered_outcome_in_outcome_units(tmp_path):
    ctx, ws = declined_rules(tmp_path, "H1")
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


def test_instrument_takes_a_count_outcome_as_a_numeric_scale(tmp_path):
    _, ws = planned_to_rules(tmp_path)
    for measure, accepted in (("nominal", False), ("count", True), ("scale", True)):
        rows = [
            {**r, "measure": measure} if r["column"] == "JobSat" else r for r in ws.get("variables")
        ]
        put(ws, "variables", rows)
        assert (decision.instrument_problem(ws, "H1") is None) is accepted, measure


def test_researcher_needs_a_recorded_reply(tmp_path):
    ctx, ws = declined_rules(tmp_path, "H3")
    ctx.reply = ("agent", "approve", "")  # a run in auto mode applies the recommended option itself
    refused = call(ctx, ws, "set_decision_rule", **world.RULES[2])["error"]
    assert "no researcher answered" in refused and ws.get("decision_rules") is None
    ctx.reply = ("researcher", "reject", "0.2 on the eta scale")
    refused = call(ctx, ws, "set_decision_rule", **world.RULES[2])["error"]
    assert "did not accept 0.3" in refused and "0.2 on the eta scale" in refused
    ctx.reply = ("researcher", "approve", "")
    assert call(ctx, ws, "set_decision_rule", **world.RULES[2])["ok"]
    assert "H3" in ws.get("sesoi_statements") and "0.3" not in ctx.asked[-1]


def test_a_researcher_rule_without_a_matching_reply_fails_the_check(tmp_path):
    ctx, ws = declined_rules(tmp_path, "H3")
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
    monkeypatch.setattr(decision, "limits_of", lambda _ws: SimpleNamespace(tail_ratio_limit=6.0))
    monkeypatch.setattr(releases, "released_sd", lambda _ws, column: spreads.get(column))
    monkeypatch.setattr(releases, "released_tail_ratio", lambda _ws, _column: None)


def test_the_convention_of_a_slope_does_not_depend_on_the_unit_of_the_exposure(monkeypatch):
    _slope_world(monkeypatch, {"sat": 2.0, "pay": 50_000.0})
    dollars = decision.convention_value(None, "H1")[0]
    _slope_world(monkeypatch, {"sat": 2.0, "pay": 50.0})
    thousands = decision.convention_value(None, "H1")[0]
    assert dollars == pytest.approx(0.1 * 2.0 / 50_000.0)
    assert thousands == pytest.approx(dollars * 1000.0)


def test_the_same_relation_has_the_same_margin_as_a_slope_a_correlation_and_a_binary_contrast(
    monkeypatch,
):
    """Independent values: a sample with a correlation of exactly the small r has an OLS slope
    equal to the margin of the slope, and a binary contrast at the margin of the difference has
    a point-biserial correlation of about the same r."""
    rng = np.random.default_rng(3)
    x = rng.normal(0, 4.0, 5000)
    noise = rng.normal(0, 1.0, 5000)
    noise = noise - np.polyval(np.polyfit(x, noise, 1), x)  # exactly uncorrelated with x
    y = 0.1 * (x - x.mean()) / x.std() * noise.std() / np.sqrt(1 - 0.1**2) + noise
    assert np.corrcoef(x, y)[0, 1] == pytest.approx(0.1, abs=1e-9)
    slope = np.polyfit(x, y, 1)[0]
    _slope_world(monkeypatch, {"sat": float(y.std()), "pay": float(x.std())})
    assert decision.convention_value(None, "H1")[0] == pytest.approx(slope, rel=1e-3)
    monkeypatch.setattr(decision, "_metric", lambda _ws, _hid: "pearson_r")
    assert decision.convention_value(None, "H1")[0] == pytest.approx(
        np.corrcoef(x, y)[0, 1], abs=1e-9
    )
    d = SMALL_STANDARDIZED
    group = np.repeat([0.0, 1.0], 50_000)
    outcome = np.concatenate([np.zeros(50_000), np.full(50_000, d)])
    outcome = outcome + np.tile(np.linspace(-1.7320508, 1.7320508, 50_000), 2)  # sd 1 inside
    assert np.corrcoef(group, outcome)[0, 1] == pytest.approx(0.1, abs=0.002)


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


def test_the_plan_states_the_kind_and_the_card(tmp_path, monkeypatch):
    hypothesis_set = world.set_dict()
    hypothesis_set["hypotheses"][0]["evidence_trail"] = [
        {"cell": {"exposure": "x", "outcome": "y"}, "card_ids": ["card-7"]}
    ]
    hypothesis_set["hypotheses"][0]["prior_effect_range"] = {
        "measure": "correlation",
        "low": 0.06,
        "high": 0.2,
        "card_ids": ["card-7"],
    }
    ctx, ws = planned_to_rules(tmp_path, hypothesis_set=hypothesis_set)
    read = decision._metric
    monkeypatch.setattr(
        decision, "_metric", lambda w, hid: "pearson_r" if hid == "H1" else read(w, hid)
    )
    assert call(ctx, ws, "set_decision_rule", **rule(0, "literature"), sesoi_card_id="card-7")["ok"]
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


# -- the question about the margin ---------------------------------------------------------------


def test_the_question_for_a_margin_says_what_changes_and_how_big_it_is(tmp_path):
    ctx, ws = declined_rules(tmp_path, "H1")
    assert call(ctx, ws, "set_decision_rule", **world.RULES[0])["ok"]
    question = ctx.asked[-1]
    spread = releases.released_sd(ws, "JobSat")
    assert spread is not None
    # the question is sealed: it names the quantity and its scale, never the proposed value
    assert question.startswith(
        "Decision: For H1: what is the smallest difference in JobSat between Remote and "
        "In-person on RemoteWork worth acting on?"
    )
    assert f"JobSat has a standard deviation of {spread:.3g}." in question
    assert "0.5" not in question and "generic small effect" not in question


def test_a_larger_spread_grows_the_printed_scale(tmp_path):
    shares = []
    narrow = world.make_frame()
    wide = narrow.assign(JobSat=(narrow["JobSat"] - narrow["JobSat"].mean()) * 4 + 20)
    for name, frame in (("narrow", narrow), ("wide", wide)):
        folder = tmp_path / name
        folder.mkdir()
        ctx, ws = declined_rules(folder, "H1", frame=frame)
        call(ctx, ws, "set_decision_rule", **world.RULES[0])
        shares.append(ctx.asked[-1].split("JobSat has a standard deviation of ")[1].split(".\n")[0])
    assert float(shares[1]) > float(shares[0])


def test_a_transformed_outcome_has_no_scale_line(tmp_path):
    ctx, ws = planned_to_rules(tmp_path)
    assert call(ctx, ws, "set_decision_rule", **world.RULES[1])["ok"]
    question = ctx.asked[-1]
    assert question.startswith("Decision: For H2: what is the smallest difference in ")
    assert "For scale" not in question and "standard deviation" not in question


def test_a_failed_release_still_asks(tmp_path, monkeypatch):
    ctx, ws = planned_to_rules(tmp_path)
    monkeypatch.setattr(releases, "release_missing", lambda *_a: "the data host is down")
    monkeypatch.setattr(releases, "released_sd", lambda *_a: None)
    assert call(ctx, ws, "set_decision_rule", **world.RULES[0])["ok"]
    assert ctx.asked and "For H1: what is the smallest difference" in ctx.asked[-1]
    assert "standard deviation" not in ctx.asked[-1]


def test_a_slope_of_a_numeric_exposure_also_gives_the_change_per_standard_deviation(
    tmp_path, monkeypatch
):
    ctx, ws = planned_to_rules(tmp_path)
    estimand = mapping(ws, "estimands")["H1"]
    put(
        ws,
        "estimands",
        {
            **mapping(ws, "estimands"),
            "H1": {**estimand, "exposure": {"variable": "WorkExp", "contrast": "per unit"}},
        },
    )
    spreads = {"JobSat": 2.0, "WorkExp": 8.0}
    monkeypatch.setattr(decision, "_numeric_exposure", lambda _ws, _hid: "WorkExp")
    monkeypatch.setattr(decision, "_exposure_changed", lambda *_a: False)
    monkeypatch.setattr(releases, "release_missing", lambda *_a: None)
    monkeypatch.setattr(releases, "released_sd", lambda _ws, column: spreads[column])
    question = decision.margin_question(ctx, ws, "H1", 0.5)
    assert question.startswith(
        "Decision: For H1: a change of 0.5 in JobSat for each extra unit of WorkExp (one unit is "
        "years). "
        "Is this the smallest change worth acting on?"
    )
    assert "\nSuggested: " in question and "no knowledge of the field" in question
    assert "\nIf you choose otherwise: " in question and "\nWhy it matters: " in question
    assert "JobSat has a standard deviation of 2, so 0.5 is about 0.25 of one standard" in question
    assert "One standard deviation of WorkExp is 8, a change of 4 in JobSat" in question


def test_a_metric_without_units_is_asked_in_the_words_of_its_own_metric(tmp_path):
    ctx, ws = declined_rules(tmp_path, "H3")
    call(ctx, ws, "set_decision_rule", **world.RULES[2])
    question = ctx.asked[-1]
    assert question.startswith(
        "Decision: For H3: what is the smallest effect worth acting on, as a value of eta_squared ("
    )
    assert "generic small effect" not in question
    assert "standard deviation" not in question


def test_instrument_asks_once_for_one_value(tmp_path):
    ctx, ws = declined_rules(tmp_path, "H1")
    assert call(ctx, ws, "set_decision_rule", **world.RULES[0])["ok"]
    assert len(ctx.asked) == 1 and mapping(ws, "sesoi_statements")["H1"]["sesoi"] == 0.5
    assert call(ctx, ws, "set_decision_rule", **world.RULES[0])["ok"]
    assert len(ctx.asked) == 1


def test_changing_the_kind_at_the_same_value_does_not_ask_again_and_a_new_value_does(tmp_path):
    ctx, ws = declined_rules(tmp_path, "H1")
    asked = {**world.RULES[0], "sesoi_source_kind": "researcher"}
    assert call(ctx, ws, "set_decision_rule", **asked)["ok"]
    assert len(ctx.asked) == 1
    assert call(ctx, ws, "set_decision_rule", **world.RULES[0])["ok"]
    assert len(ctx.asked) == 1
    assert call(ctx, ws, "set_decision_rule", **{**world.RULES[0], "sesoi": 0.7})["ok"]
    assert len(ctx.asked) == 2 and "0.7" not in ctx.asked[-1]


def test_instrument_without_a_researcher_is_kept_with_a_limitation(tmp_path):
    ctx, ws = declined_rules(tmp_path, "H1")
    ctx.reply = ("agent", "approve", "")
    assert call(ctx, ws, "set_decision_rule", **world.RULES[0])["ok"]
    assert "H1" not in mapping(ws, "sesoi_statements")
    shown = _rule(ws, "H1")
    assert shown is not None and shown["sesoi_unconfirmed"] is True
    line = _decision_lines({"decision_rule": shown})
    assert any(
        l.startswith("- Limitation: nobody confirmed the SESOI 0.5")
        for l in line  # noqa: E741
    )


def test_a_confirmed_instrument_value_has_no_limitation(tmp_path):
    ctx, ws = declined_rules(tmp_path, "H1")
    assert call(ctx, ws, "set_decision_rule", **world.RULES[0])["ok"]
    shown = _rule(ws, "H1")
    assert shown is not None and "sesoi_unconfirmed" not in shown
    assert not any("Limitation" in line for line in _decision_lines({"decision_rule": shown}))


def test_instrument_refused_for_its_scale_does_not_ask(tmp_path):
    ctx, ws = planned_to_rules(tmp_path)
    refused = call(
        ctx, ws, "set_decision_rule", **{**world.RULES[2], "sesoi_source_kind": "instrument"}
    )
    assert "needs a SESOI in outcome units" in refused["error"] and not ctx.asked


# -- the convention is the first margin the researcher is asked about --------------------------


def test_a_convention_slope_releases_both_spreads_and_divides_by_the_exposure_spread(
    tmp_path, monkeypatch
):
    ctx, ws = planned_to_rules(tmp_path)
    monkeypatch.setattr(decision, "_numeric_exposure", lambda _ws, _hid: "WorkExp")
    monkeypatch.setattr(decision, "_exposure_changed", lambda *_a: False)
    assert (
        releases.released_sd(ws, "JobSat") is None and releases.released_sd(ws, "WorkExp") is None
    )
    first = call(ctx, ws, "set_decision_rule", **rule(0, "convention"))
    sd_y, sd_x = releases.released_sd(ws, "JobSat"), releases.released_sd(ws, "WorkExp")
    assert sd_y and sd_x and first["ok"]
    assert first["sesoi"] == float(f"{0.1 * sd_y / sd_x:.4g}")
    sent = len(ctx.sent)
    assert call(ctx, ws, "set_decision_rule", **rule(0, "convention"))["sesoi"] == first["sesoi"]
    assert len(ctx.sent) == sent  # the releases are reused


def test_researcher_and_instrument_are_refused_until_the_researcher_declines_the_convention(
    tmp_path,
):
    ctx, ws = planned_to_rules(tmp_path)
    for index, kind in ((0, "instrument"), (2, "researcher")):
        refused = call(ctx, ws, "set_decision_rule", **world.RULES[index])["error"]
        assert "kind convention first" in refused and f"The kind {kind} works" in refused
    assert not ctx.asked and ws.get("decision_rules") is None
    world.decline_convention(ctx, ws, "H1")
    assert call(ctx, ws, "set_decision_rule", **world.RULES[0])["ok"]
    # H3 was never declined: the decline of H1 does not open it
    assert "kind convention first" in call(ctx, ws, "set_decision_rule", **world.RULES[2])["error"]


def test_a_margin_code_cannot_compute_goes_straight_to_the_researcher(tmp_path):
    ctx, ws = planned_to_rules(tmp_path)  # H2 reads the log of pay
    assert call(ctx, ws, "set_decision_rule", **world.RULES[1])["ok"]
    assert len(ctx.asked) == 1 and "0.1" not in ctx.asked[0]


def test_a_yes_keeps_the_convention_and_is_not_asked_twice(tmp_path):
    ctx, ws = planned_to_rules(tmp_path)
    first = call(ctx, ws, "set_decision_rule", **rule(0, "convention"))
    assert first["ok"] and len(ctx.asked) == 1
    assert mapping(ws, "sesoi_statements")["H1"]["sesoi"] == first["sesoi"]
    assert "generic small effect" not in ctx.asked[0] and "what is the smallest" in ctx.asked[0]
    assert call(ctx, ws, "set_decision_rule", **rule(0, "convention"))["ok"]
    assert len(ctx.asked) == 1
    assert "sesoi_unconfirmed" not in _rule(ws, "H1")


def test_a_no_is_refused_and_the_researchers_own_value_is_then_accepted(tmp_path):
    ctx, ws = planned_to_rules(tmp_path)
    ctx.reply = ("researcher", "reject", "half a point")
    refused = call(ctx, ws, "set_decision_rule", **rule(0, "convention"))["error"]
    assert "did not accept the convention value" in refused and "half a point" in refused
    assert "kind researcher" in refused and ws.get("decision_rules") is None
    assert len(ctx.asked) == 1
    # the same value is not asked again; the kind researcher is open now and asks for its own value
    assert (
        "did not accept the convention"
        in call(ctx, ws, "set_decision_rule", **rule(0, "convention"))["error"]
    )
    assert len(ctx.asked) == 1
    ctx.reply = ("researcher", "approve", "")
    own = {**world.RULES[0], "sesoi_source_kind": "researcher"}
    assert call(ctx, ws, "set_decision_rule", **own)["ok"]
    assert len(ctx.asked) == 2 and "0.5" not in ctx.asked[-1]
    assert ws.get("decision_rules")["H1"]["sesoi"] == 0.5


def test_without_a_researcher_the_convention_is_kept_and_the_plan_says_nobody_confirmed_it(
    tmp_path,
):
    ctx, ws = planned_to_rules(tmp_path)
    ctx.reply = ("agent", "approve", "")
    result = call(ctx, ws, "set_decision_rule", **rule(0, "convention"))
    assert result["ok"] and "H1" not in mapping(ws, "sesoi_statements")
    shown = _rule(ws, "H1")
    assert shown["sesoi_unconfirmed"] is True and shown["sesoi"] == result["sesoi"]
    assert any(
        "Limitation: nobody confirmed" in line and "a generic small effect" in line
        for line in _decision_lines({"decision_rule": shown})
    )
    # a run never stops here, and the typed kinds stay closed: nobody declined the convention
    assert "kind convention first" in call(ctx, ws, "set_decision_rule", **world.RULES[0])["error"]


def test_margin_questions_of_a_wide_set_are_not_counted_against_the_limit(tmp_path):
    ctx, ws = planned_to_rules(tmp_path)
    answer = ctx.ask

    def ask(*args, counted=True, **kwargs):
        if counted:
            raise AskLimitReached("limit reached")
        return answer(*args, counted=counted, **kwargs)

    ctx.ask = ask
    ctx.reply = ("researcher", "reject", "mine")
    assert "did not accept" in call(ctx, ws, "set_decision_rule", **rule(0, "convention"))["error"]
    assert "did not accept" in call(ctx, ws, "set_decision_rule", **rule(2, "convention"))["error"]
    ctx.reply = ("researcher", "approve", "")
    assert call(ctx, ws, "set_decision_rule", **world.RULES[1])["ok"]
    assert call(
        ctx, ws, "set_decision_rule", **{**world.RULES[0], "sesoi_source_kind": "researcher"}
    )["ok"]
    assert len(ctx.asked) == 4


def _literature_world(monkeypatch, found, metric="pearson_r"):
    _slope_world(monkeypatch, {"sat": 2.0, "pay": 50.0})
    monkeypatch.setattr(decision, "_metric", lambda _ws, _hid: metric)
    monkeypatch.setattr(
        decision,
        "hypothesis_of",
        lambda _ws, _hid: {"exposure": ["pay"], "outcome": ["sat"], "prior_effect_range": found},
    )


PUBLISHED = {"measure": "correlation", "low": -0.3, "high": 0.06, "card_ids": ["c1", "c2"]}


def test_a_published_correlation_is_the_margin_on_the_scale_of_the_metric(monkeypatch):
    _literature_world(monkeypatch, PUBLISHED)
    assert decision.literature_value(None, "H1") == (0.06, "c1")
    _literature_world(monkeypatch, PUBLISHED, "linear_coefficient")
    assert decision.literature_value(None, "H1") == (pytest.approx(0.06 * 2.0 / 50.0), "c1")


def test_a_large_published_correlation_never_widens_the_conventional_margin(monkeypatch):
    _literature_world(monkeypatch, {**PUBLISHED, "low": 0.4, "high": 0.5})
    assert decision.literature_value(None, "H1") == (decision.SMALL_R, "c1")


def test_without_a_published_correlation_on_a_readable_scale_there_is_no_literature_margin(
    monkeypatch,
):
    _literature_world(monkeypatch, None)
    assert decision.literature_value(None, "H1") == (None, None)
    _literature_world(monkeypatch, {**PUBLISHED, "measure": "odds ratio"})
    assert decision.literature_value(None, "H1") == (None, None)
    _literature_world(monkeypatch, PUBLISHED, "eta_squared")
    assert decision.literature_value(None, "H1") == (None, None)
    _literature_world(monkeypatch, {**PUBLISHED, "low": 0.0, "high": 0.4})
    assert decision.literature_value(None, "H1") == (None, None)


def test_a_margin_per_unit_names_the_unit_the_dictionary_states(tmp_path, monkeypatch):
    ctx, ws = planned_to_rules(tmp_path)
    put(
        ws,
        "variables",
        [
            {**row, "unit": "thousand steps"} if row["column"] == "WorkExp" else row
            for row in ws.get("variables")
        ],
    )
    estimand = mapping(ws, "estimands")["H1"]
    exposure = {"variable": "WorkExp", "contrast": "per unit"}
    put(ws, "estimands", {**mapping(ws, "estimands"), "H1": {**estimand, "exposure": exposure}})
    monkeypatch.setattr(releases, "release_missing", lambda *_a: None)
    monkeypatch.setattr(releases, "released_sd", lambda *_a: None)
    question = decision.margin_question(ctx, ws, "H1", 0.5)
    assert "each extra unit of WorkExp (one unit is thousand steps)" in question
    put(ws, "variables", [{**row, "unit": ""} for row in ws.get("variables")])
    question = decision.margin_question(ctx, ws, "H1", 0.5)
    assert "(one unit is not stated in the dictionary, so check how the column is recorded)" in (
        question
    )
