"""The smallest effect that matters in a workbench run: the plan can always be judged, the design
invents no margin, and the researcher states one through ask_margin."""

from __future__ import annotations

from logos_analysis.verdict import verdict_at_alpha
from logos_engine.context import OTHER_OPTION
from logos_engine.harness import bound_workspace

from logos_experiment_design.plan import assemble
from logos_experiment_design.report.interpretation import interpretation_problems
from logos_experiment_design.workbench import state
from tests.support import world
from tests.workbench.test_design import _built


def _estimate(value: float, p_value: float) -> dict:
    return {
        "value": value,
        "ci_low": value - 0.1,
        "ci_high": value + 0.1,
        "ci90_low": value - 0.08,
        "ci90_high": value + 0.08,
        "se": 0.05,
        "df": 100.0,
        "p_value": p_value,
    }


def _plan(ws):
    with bound_workspace(ws):
        return assemble(ws)


def test_a_plan_with_no_stated_margin_can_still_be_judged_on_its_direction(tmp_path):
    _, ws, _ = _built(tmp_path)
    plan = _plan(ws)
    for h in plan.hypotheses:
        rule, table = h["decision_rule"], h["interpretation"]
        assert rule["alpha"] > 0 and rule["sesoi"] is None
        assert rule["sesoi_source_kind"] == "not_stated"
        assert interpretation_problems(table, h["id"]) == []
        sign = -1.0 if rule["direction"] == "< 0" else 1.0
        assert verdict_at_alpha(_estimate(sign * 0.5, 0.001), table, rule) == "supported"
        # positive control: a p value above the level supports nothing
        assert verdict_at_alpha(_estimate(sign * 0.5, 0.6), table, rule) == "inconclusive"
        # without a margin no difference is called small or equivalent
        assert verdict_at_alpha(_estimate(sign * 0.001, 0.6), table, rule) == "inconclusive"
        supported = next(r for r in table if r["verdict"] == "supported")
        assert "set no smallest effect that matters" in supported["statement"]
        # the label says why the planned test cannot confirm, not only that it is exploratory
        assert supported["statement"].startswith("This test was planned before")
        assert "nobody measured whether the design could detect one" in supported["statement"]
    assert {g["field"] for g in plan.open_gaps if g["kind"] == "sesoi_not_set"} == {
        "H1",
        "H2",
        "H3",
    }


def test_a_typed_margin_becomes_the_rule_of_the_researcher_and_the_gap_goes(tmp_path):
    ctx, ws, _ = _built(tmp_path)
    ctx.reply = ("researcher", OTHER_OPTION.id, "0.5")
    result = world.call(ctx, ws, "ask_margin", hypothesis_id="H1")
    assert result["ok"] and result["stated"], result
    assert ctx.sealed, "the question names no proposed value"
    rule = ws.get("decision_rules")["H1"]
    assert rule["sesoi"] == 0.5 and rule["sesoi_source_kind"] == "researcher"
    gaps = {(g["kind"], g["field"]) for g in state.gaps_of(ws)}
    assert ("sesoi_not_set", "H1") not in gaps and ("sesoi_not_set", "H2") in gaps
    # with a stated effect code measures what the design can do at it
    diagnosis = ws.get("diagnosis")
    assert "light" not in diagnosis["H1"] and 0 <= diagnosis["H1"]["power"]["value"] <= 1
    assert diagnosis["H1"]["golden"]["sha256"]
    assert diagnosis["H2"].get("light"), "positive control: no stated effect, no measured power"
    light = next(g for g in state.gaps_of(ws) if g["kind"] == "diagnosis_not_done")
    assert "H2" in light["text"] and "H1" not in light["text"]
    h1 = next(h for h in _plan(ws).hypotheses if h["id"] == "H1")
    assert h1["decision_rule"]["sesoi"] == 0.5
    assert h1["decision_rule"]["mde"] > 0, "the plan states the smallest effect it detects"
    assert h1["label"] in ("confirmatory", "exploratory") and "power" in h1["label_reason"]
    lead = next(r for r in h1["interpretation"] if r["verdict"] == "supported")["statement"]
    if h1["label"] == "exploratory":
        assert "below the plan's minimum" in lead and "nobody measured" not in lead
    else:
        # positive control: a confirmatory test opens with no exploratory sentence
        assert not lead.startswith(("This test was planned", "This result is exploratory"))
    # with a margin a small difference can be called equivalent
    verdicts = {r["verdict"] for r in h1["interpretation"] if "never" not in r["condition"]}
    assert "equivalent" in verdicts
    asked = len(ctx.asked)
    assert world.call(ctx, ws, "ask_margin", hypothesis_id="H1")["note"] == "asked already"
    assert len(ctx.asked) == asked


def test_a_researcher_who_does_not_know_keeps_the_gap_and_is_asked_once(tmp_path):
    ctx, ws, _ = _built(tmp_path)
    ctx.reply = ("researcher", "unknown", "")
    result = world.call(ctx, ws, "ask_margin", hypothesis_id="H1")
    assert result["ok"] and result["stated"] is False
    assert ws.get("decision_rules")["H1"]["sesoi"] is None
    assert ("sesoi_not_set", "H1") in {(g["kind"], g["field"]) for g in state.gaps_of(ws)}
    asked = len(ctx.asked)
    world.call(ctx, ws, "ask_margin", hypothesis_id="H1")
    assert len(ctx.asked) == asked


def test_percentage_points_convert_to_the_log_odds_ratio_at_the_share():
    import math

    from logos_experiment_design.tools.margin import points_to_log_odds

    # from 20% to 25%: the odds go from 0.25 to one third
    assert math.isclose(points_to_log_odds(0.20, 5), math.log((0.25 / 0.75) / (0.20 / 0.80)))
    # no room upward: the same step is read downward
    assert math.isclose(points_to_log_odds(0.97, 5), math.log((0.97 / 0.03) / (0.92 / 0.08)))
    # positive control: a step with room neither way, and a step of nothing, give no margin
    assert points_to_log_odds(0.5, 60) is None and points_to_log_odds(0.5, 0) is None


def test_a_design_measured_once_is_not_measured_again_and_a_changed_one_is(tmp_path, monkeypatch):
    from logos_experiment_design.workbench import build

    ctx, ws, _ = _built(tmp_path)
    ctx.reply = ("researcher", OTHER_OPTION.id, "0.5")
    assert world.call(ctx, ws, "ask_margin", hypothesis_id="H1")["stated"]
    said = [payload for kind, payload in ctx.events if kind == build.PROGRESS]
    started = [p for p in said if "part" not in p]
    assert [(p["phase"], p["hypothesis_id"]) for p in started] == [("power", "H1")]
    assert set(started[0]) == {"phase", "hypothesis_id", "seconds_cap"}, "no value of a result"
    # the parts of the diagnosis as it runs: which part and how many of its rounds, no value
    parts = [p for p in said if "part" in p]
    assert [p["part"] for p in parts][:2] == ["twin", "planted_strength"]
    assert parts[-1]["part"] == "golden_output"
    assert all(set(p) == {"phase", "hypothesis_id", "part", "done", "total"} for p in parts)
    assert all(p["hypothesis_id"] == "H1" for p in parts)
    first = ws.get("diagnosis")["H1"]
    calls: list[str] = []
    real = build._diagnose_one

    def counted(ctx, ws, hid, rows):
        calls.append(hid)
        return real(ctx, ws, hid, rows)

    monkeypatch.setattr(build, "_diagnose_one", counted)
    h1 = next(h for h in ws.get("hypotheses") if h["id"] == "H1")
    with bound_workspace(ws):
        build.rebuild(ctx, ws, h1)
        assert calls == [], "the same design, effect and level: the diagnosis made is kept"
        assert ws.get("diagnosis")["H1"] == first
        assert len([k for k, _ in ctx.events if k == build.PROGRESS]) == len(said)
        # positive control: another smallest effect is another question, so it is measured
        rules = ws.get("decision_rules")
        ws.put("decision_rules", {**rules, "H1": {**rules["H1"], "sesoi": 0.7}}, state.Actor.code)
        build._power_diagnosis(ctx, ws, "H1")
        assert calls == ["H1"] and ws.get("diagnosis")["H1"]["sesoi"] == 0.7
        assert len([k for k, _ in ctx.events if k == build.PROGRESS]) == 2 * len(said)


def test_the_workbench_lock_question_says_a_diagnosis_stopped_at_its_time_cap(tmp_path):
    from logos_experiment_design.tools.lock import workbench_question_words

    ctx, ws, _ = _built(tmp_path)
    ctx.reply = ("researcher", OTHER_OPTION.id, "0.5")
    assert world.call(ctx, ws, "ask_margin", hypothesis_id="H1")["stated"]
    said = "stopped at its time cap"
    # positive control: the diagnosis ran to its end, so no cap is named
    assert said not in workbench_question_words(ws, "")
    stored = ws.get("diagnosis")
    capped = {**stored["H1"], "stopped_by_time_cap": True}
    ws.put("diagnosis", {**stored, "H1": capped}, state.Actor.code)
    assert any(
        line.startswith("H1:") and said in line
        for line in workbench_question_words(ws, "").splitlines()
    )
