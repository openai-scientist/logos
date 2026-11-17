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
    # with a stated effect the power waits for the design that is locked, and says so
    assert ws.get("diagnosis")["H1"].get("light")
    assert "not measured yet" in ws.get("decision_rules")["H1"]["label_reason"]
    waiting = next(g for g in state.gaps_of(ws) if g["kind"] == "diagnosis_not_done")
    assert "for H1 the power at the stated effect is not measured yet" in waiting["text"]
    # measure_power measures what the design can do at it
    assert world.call(ctx, ws, "measure_power")["measured"] == ["H1"]
    diagnosis = ws.get("diagnosis")
    assert "light" not in diagnosis["H1"] and 0 <= diagnosis["H1"]["power"]["value"] <= 1
    assert "not measured" not in ws.get("decision_rules")["H1"]["label_reason"]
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
    assert not [k for k, _ in ctx.events if k == build.PROGRESS], "an answer measures nothing"
    assert world.call(ctx, ws, "measure_power")["measured"] == ["H1"]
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
    assert world.call(ctx, ws, "measure_power")["measured"] == ["H1"]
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


def test_a_stage_run_measures_the_power_of_each_design_once_and_for_the_design_it_locks(
    tmp_path, monkeypatch
):
    """The prelude uses an earlier margin of H2, the timing answer puts Age into H2, the
    researcher states the margin of H1, and the agent asks for the lock. Power is measured once
    for each design, at the lock, on the design the researcher locks."""
    from logos_contract.artifacts import ANSWER_KEPT, PROJECT_VIEWS, EarlierAnswer, ProjectViews

    from logos_experiment_design.tools.lock import lock_refusal, workbench_question_words
    from logos_experiment_design.workbench import build
    from tests.support.world import input_file
    from tests.workbench.test_design import _aged_rival

    first_ctx, first_ws, _ = _aged_rival(tmp_path / "first")
    first_ctx.reply = ("researcher", OTHER_OPTION.id, "0.1")
    assert world.call(first_ctx, first_ws, "ask_margin", hypothesis_id="H2")["stated"]
    (kept,) = [p for t, p in first_ctx.events if t == f"experiment_design.{ANSWER_KEPT}"]
    earlier = EarlierAnswer(**{**kept, "run_id": "this-run", "record_id": "rec-1"})
    views = ProjectViews(run_id="this-run", earlier_answers=[earlier])
    body = views.model_dump(mode="json", by_alias=True)
    real_world, real_diagnose = world.world, build._diagnose_one
    calls: list[str] = []

    def with_views(folder, **kwargs):
        ctx, ws = real_world(folder, **kwargs)
        ctx.inputs = [*ctx.inputs, input_file(folder, PROJECT_VIEWS, "views.json", body)]
        return ctx, ws

    def counted(ctx, ws, hid, rows):
        calls.append(hid)
        return real_diagnose(ctx, ws, hid, rows)

    monkeypatch.setattr(world, "world", with_views)
    monkeypatch.setattr(build, "_diagnose_one", counted)
    ctx, ws, _ = _aged_rival(tmp_path / "again")
    assert ws.get("decision_rules")["H2"]["sesoi"] == 0.1, "the prelude used the earlier margin"
    seen = {"prelude": list(calls)}
    ctx.reply = ("researcher", "answer", "", {"Age": "before"})
    assert world.call(ctx, ws, "confirm_timing")["ok"]
    assert "Age" in ws.get("programs")["H2"]["covariates"], "the timing answer changed H2"
    seen["timing"] = calls[len(seen["prelude"]) :]
    ctx.reply = ("researcher", OTHER_OPTION.id, "0.5")
    assert world.call(ctx, ws, "ask_margin", hypothesis_id="H1")["stated"]
    seen["margin"] = calls[len(seen["prelude"]) + len(seen["timing"]) :]
    assert seen == {"prelude": [], "timing": [], "margin": []}
    # until it is measured every view says so in words, and no label says confirmatory
    with bound_workspace(ws):
        hypotheses = {h["id"]: h for h in assemble(ws).hypotheses}
        for hid in ("H1", "H2"):
            rule = ws.get("decision_rules")[hid]
            assert rule["label"] == "exploratory" and "not measured" in rule["label_reason"]
            assert hypotheses[hid]["label"] == "exploratory"
        refused = lock_refusal(ws) or ""
        assert "measure_power" in refused and "H1" in refused and "H2" in refused
        assert "not measured" in workbench_question_words(ws, "")
    assert any("not measured" in g["text"] for g in state.gaps_of(ws))
    result = world.call(ctx, ws, "measure_power")
    assert sorted(result["measured"]) == ["H1", "H2"]
    assert sorted(calls) == ["H1", "H2"], "each design measured once, at the lock"
    with bound_workspace(ws):
        # the measured design is the one the timing answer made, the one locked
        locked = build.programs.sha(build.programs.current(ws, "H2"))
        assert ws.get("diagnosis")["H2"]["program_sha256"] == locked
        assert "measure_power" not in (lock_refusal(ws) or "")
        words = workbench_question_words(ws, "")
    for hid in ("H1", "H2"):
        entry, rule = ws.get("diagnosis")[hid], ws.get("decision_rules")[hid]
        assert "light" not in entry and result["power"][hid]["value"] == entry["power"]["value"]
        assert f"{hid}: power {entry['power']['value']:.2f}" in words
        assert f"labelled {rule['label']}" in words
    # the same designs are not measured again
    assert world.call(ctx, ws, "measure_power")["measured"] == []
    assert sorted(calls) == ["H1", "H2"]
    # positive control: a design changed after it was measured is not measured, and the lock
    # waits for it again
    hid, family = next(
        (h, option["family"])
        for h in ("H1", "H2")
        for option in ws.get(state.MENU)[h]
        if option["family"] != ws.get("programs")[h]["family"]
    )
    assert world.call(ctx, ws, "change_family", hypothesis_id=hid, family=family)["ok"]
    assert ws.get("diagnosis")[hid].get("light")
    with bound_workspace(ws):
        assert hid in (lock_refusal(ws) or "")
    assert world.call(ctx, ws, "measure_power")["measured"] == [hid]
    assert sorted(calls) == sorted(["H1", "H2", hid])
