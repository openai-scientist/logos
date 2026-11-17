"""The ten checks: what a fresh run returns, what turns each red, what a finished plan returns."""

import copy

import numpy as np
from logos_engine.harness import Actor
from scipy.stats import norm

from logos_experiment_design import covariates, items, releases
from logos_experiment_design.items import CONTRACT
from logos_experiment_design.plan import assemble
from logos_experiment_design.workspace import put
from tests.support import world
from tests.support.world import call


def states(ws):
    return {i.key: i.check(ws) for i in CONTRACT}


def test_a_fresh_run_is_red_except_the_items_that_wait_for_nothing(fresh):
    _, ws = fresh
    result = states(ws)
    assert [k for k, r in result.items() if r.ok and not r.not_applicable] == []
    assert "H1: it has no estimand" in result["estimands"].reason
    assert "H1: it has no protocol" in result["protocols"].reason
    assert "H1: it has no causal diagram" in result["adjustment"].reason
    assert "H2: it has no program" in result["programs"].reason
    assert "H3: it has no decision rule" in result["decision_rules"].reason
    assert "no robustness entry" in result["robustness"].reason
    assert "run run_diagnosis" in result["design_diagnosis"].reason or "set the program" in (
        result["design_diagnosis"].reason
    )
    assert "H3: it has no external validation" in result["external_validation"].reason
    assert result["lock"].reason.startswith("it waits for")


def test_the_items_wait_for_the_items_they_need():
    order = {i.key: i.requires for i in CONTRACT}
    assert order["programs"] == ("estimands",)
    assert set(order["design_diagnosis"]) == {"programs", "decision_rules", "robustness"}
    # an external validation that no tool of this stage can set must not hold the lock back
    assert set(order["lock"]) == {i.key for i in CONTRACT} - {"lock", "external_validation"}
    assert "forecasts" in order["lock"]


def test_adjustment_and_external_validation_do_not_apply_when_nothing_calls_for_them(tmp_path):
    body = world.set_dict()
    for h in body["hypotheses"]:
        h["claim_type"] = "association"
    for name in ("ordered", "unordered"):
        (tmp_path / name).mkdir()
    # positive control: on a timeline that orders the columns the same claims have a default
    snapshot = world.snapshot_dict(validation=False)
    _, placed = world.world(tmp_path / "ordered", hypothesis_set=body, snapshot=snapshot)
    assert placed.get("hypotheses")[0]["covariates"] == world.DEFAULT_H2
    snapshot = world.snapshot_dict(validation=False)
    snapshot["timeline"] = world.unordered_timeline()  # no column before the exposure: no default
    _, ws = world.world(tmp_path / "unordered", hypothesis_set=body, snapshot=snapshot)
    assert all(h["covariates"] == [] for h in ws.get("hypotheses"))
    assert items.check_adjustment(ws).not_applicable
    assert items.check_external_validation(ws).not_applicable


def test_a_validation_source_whose_harmonisation_answers_nothing_leaves_the_item_open(tmp_path):
    ctx, ws = world.world(tmp_path)
    world.fill(ctx, ws, until="prior_knowledge")
    assert items.check_external_validation(ws).ok  # positive control: pairs and absences recorded
    assert "H1" in assemble(ws).external_validation
    sources = copy.deepcopy(ws.get("validation_sources"))
    sources[0]["harmonisation"] = {"pairs": [], "absent": []}
    put(ws, "validation_sources", sources)
    result = items.check_external_validation(ws)
    assert not result.ok and not result.not_applicable
    assert "pairs no column of validation" in result.reason
    assert "the dataset stage must harmonise it first" in result.reason


def test_an_empty_harmonisation_does_not_hold_the_lock_but_a_missing_validation_does(tmp_path):
    ctx, ws = world.world(tmp_path)
    world.fill(ctx, ws, until="external_validation")
    ctx.reply = ("researcher", "approve", "")
    # positive control: pairs are recorded and the validation is not set, so the lock waits for it
    assert any(r.startswith("external_validation:") for r in items.unmet(ws))
    sources = copy.deepcopy(ws.get("validation_sources"))
    sources[0]["harmonisation"] = {"pairs": [], "absent": []}
    put(ws, "validation_sources", sources)
    assert not items.check_external_validation(ws).ok
    assert not any(r.startswith("external_validation:") for r in items.unmet(ws))
    assert call(ctx, ws, "record_forecasts", **world.FORECASTS)["ok"]
    assert call(ctx, ws, "confirm_timing")["ok"]
    assert call(ctx, ws, "record_prior_knowledge")["ok"]
    assert call(ctx, ws, "record_premortem")["ok"]
    world.lock_tiers(ctx, ws)
    assert call(ctx, ws, "lock_plan").get("ok")
    assert assemble(ws).external_validation is None
    assert not items.check_external_validation(ws).ok  # still open: published as a gap


def test_a_finished_plan_has_every_item_green_but_the_lock(planned):
    _, ws = planned
    result = states(ws)
    assert {k: r.ok for k, r in result.items() if k != "lock"} == {
        k: True for k in result if k != "lock"
    }
    assert not result["lock"].ok and "lock_plan" in result["lock"].reason
    assert items.build_problems(ws) == []


def test_the_main_figure_floor_asks_no_more_slots_than_code_builds(planned):
    _, ws = planned
    # three hypotheses: code builds one flow diagram and three estimate slots, and no tool adds one
    ws.put("limits", {**ws.get("limits"), "min_main_figures": 9}, Actor.code)
    assert items.build_problems(ws) == []


def test_estimands_that_nobody_approved_are_red(fresh):
    ctx, ws = fresh
    ws.put("estimands", {h: {} for h in ("H1", "H2", "H3")}, Actor.agent)
    assert "estimand" in items.check_estimands(ws).reason
    call(ctx, ws, "show_levels", **world.LEVELS)
    call(ctx, ws, "define_estimands", **world.ESTIMANDS)
    assert items.check_estimands(ws).ok
    edited = copy.deepcopy(ws.get("estimands"))
    edited["H1"]["population"] = "someone else"
    ws.put("estimands", edited, Actor.agent)
    assert "has not approved" in items.check_estimands(ws).reason


def test_the_program_covariates_must_equal_the_adjustment_set(fresh):
    ctx, ws = fresh
    call(ctx, ws, "show_levels", **world.LEVELS)
    call(ctx, ws, "define_estimands", **world.ESTIMANDS)
    call(ctx, ws, "set_dag", **world.DAG)
    call(ctx, ws, "set_program", **{**world.PROGRAMS[0], "covariates": ["WorkExp"]})
    reason = items.check_adjustment(ws).reason
    assert reason.startswith("H1: the program's covariates (WorkExp) must equal the adjustment set")


def _association_world(tmp_path):
    """A world whose H2, an association, has the default covariates code chose; H2 has no program
    yet."""
    ctx, ws = world.world(tmp_path)
    assert ws.get("hypotheses")[1]["covariates"] == world.DEFAULT_H2
    call(ctx, ws, "show_levels", **world.LEVELS)
    call(ctx, ws, "define_estimands", **world.ESTIMANDS)
    call(ctx, ws, "set_dag", **world.DAG)
    call(ctx, ws, "set_program", **world.PROGRAMS[0])
    return ws


def _h2_program(ws, **change):
    programs = {**ws.get("programs"), "H2": {**world.PROGRAMS[1], "family": "linear_regression"}}
    programs["H2"].update(change)
    ws.put("programs", programs, Actor.agent)


def test_an_association_program_without_the_named_covariates_is_red(tmp_path):
    ws = _association_world(tmp_path)
    _h2_program(ws, covariates=[])
    reason = items.check_adjustment(ws).reason
    assert reason.startswith("H2: the program's covariates () must equal the default covariates")
    assert "(Age, Country, EdLevel, OrgSize, WorkExp)" in reason and "call set_program" in reason


def test_an_association_program_with_the_named_covariates_is_green(tmp_path):
    ws = _association_world(tmp_path)
    _h2_program(ws, covariates=world.DEFAULT_H2)
    assert items.check_adjustment(ws).ok


def test_a_covariate_held_fixed_by_a_population_filter_is_not_required(tmp_path):
    ws = _association_world(tmp_path)
    _h2_program(
        ws,
        covariates=[c for c in world.DEFAULT_H2 if c != "Age"],
        population=[{"variable": "Age", "levels": ["25-34"]}],
    )
    assert items.check_adjustment(ws).ok


def test_an_association_that_names_covariates_needs_a_family_that_adjusts(tmp_path):
    ws = _association_world(tmp_path)
    _h2_program(ws, family="mean_difference", covariates=[])
    assert "H2: the plan has default covariates but family mean_difference ignores" in (
        items.check_adjustment(ws).reason
    )


def _h3_world(tmp_path, claim_type="association"):
    """A world whose H3 keeps its default covariates and has an anova program on AISelect, an
    exposure of three levels."""
    body = world.set_dict()
    body["hypotheses"][2]["claim_type"] = claim_type
    ctx, ws = world.world(tmp_path, hypothesis_set=body, keep_defaults=True)
    assert ws.get("hypotheses")[2]["covariates"] == world.COVARIATES
    call(ctx, ws, "show_levels", **world.LEVELS)
    program = {
        **world.PROGRAMS[2],
        "exposure": ["AISelect"],
        "outcome": ["JobSat"],
        "covariates": [],
        "population": [],
    }
    ws.put("programs", {"H3": program}, Actor.agent)
    return ctx, ws


def _h3_reason(ws):
    reason = items.check_adjustment(ws).reason or ""
    return next((part for part in reason.split("; ") if part.startswith("H3")), "")


def test_an_association_with_three_exposure_levels_goes_unadjusted_and_the_plan_says_so(tmp_path):
    _, ws = _h3_world(tmp_path)
    assert _h3_reason(ws) == ""
    texts = covariates.limitation_texts(ws, "H3")
    assert any(
        "not adjusted for Age, Country, EdLevel, OrgSize, WorkExp" in t
        and "unadjusted association" in t
        for t in texts
    )


def test_an_association_whose_rows_keep_two_exposure_levels_still_needs_a_family_that_adjusts(
    tmp_path,
):
    _, ws = _h3_world(tmp_path)
    population = [{"variable": "AISelect", "levels": ["No", "Daily"]}]
    ws.put("programs", {"H3": {**ws.get("programs")["H3"], "population": population}}, Actor.agent)
    assert "H3: the plan has default covariates but family anova ignores" in _h3_reason(ws)
    assert not any("unadjusted association" in t for t in covariates.limitation_texts(ws, "H3"))


def test_a_causal_claim_with_three_exposure_levels_still_needs_a_family_that_adjusts(tmp_path):
    ctx, ws = _h3_world(tmp_path, claim_type="causal")
    names = world.COVARIATES
    dag = {
        "hypothesis_id": "H3",
        "nodes": [{"name": n, "measured": True} for n in ["AISelect", "JobSat", *names]],
        "edges": [["AISelect", "JobSat"]] + [[c, t] for c in names for t in ("AISelect", "JobSat")],
        "adjustment_set": names,
    }
    call(ctx, ws, "set_dag", **dag)
    assert "H3: the adjustment set is not empty but family anova ignores" in _h3_reason(ws)
    assert not any("unadjusted association" in t for t in covariates.limitation_texts(ws, "H3"))


def test_a_program_reads_red_when_the_estimand_changes_under_it(fresh):
    ctx, ws = fresh
    call(ctx, ws, "show_levels", **world.LEVELS)
    call(ctx, ws, "define_estimands", **world.ESTIMANDS)
    call(ctx, ws, "set_program", **world.PROGRAMS[2])
    assert items.check_programs(ws).reason.startswith("H1: it has no program")
    body = copy.deepcopy(world.ESTIMANDS)
    body["estimands"][2]["outcome"] = {"variable": "JobSat", "transform": "log"}
    call(ctx, ws, "define_estimands", **body)
    assert "H3: the estimand takes the log of the outcome" in items.check_programs(ws).reason


def test_the_label_follows_the_diagnosed_power_and_a_new_sesoi_stales_the_diagnosis(tmp_path):
    ctx, ws = world.world(tmp_path)
    world.fill(ctx, ws, until="external_validation")
    assert items.check_decision_rules(ws).ok
    rules = copy.deepcopy(ws.get("decision_rules"))
    rules["H1"]["label"] = "exploratory"
    ws.put("decision_rules", rules, Actor.agent)
    reason = items.check_decision_rules(ws).reason
    assert (
        reason.startswith("H1: the label must be confirmatory") and "not below min_power" in reason
    )
    # a smaller SESOI needs a new diagnosis, and its low power makes the claim exploratory
    ws.put("decision_rules", {**rules, "H1": {**rules["H1"], "label": "confirmatory"}}, Actor.agent)
    ws.put("limits", {**ws.get("limits"), "min_power": 0.9}, Actor.code)
    small = {**world.RULES[0], "sesoi": 0.03}
    assert call(ctx, ws, "set_decision_rule", **small)["ok"]
    assert "H1: the design diagnosis was made for an earlier program or SESOI" in (
        items.check_design_diagnosis(ws).reason
    )
    result = call(ctx, ws, "run_diagnosis", hypothesis_ids=["H1"])
    assert result["diagnosed"]["H1"]["label_must_be"] == "exploratory"
    # the diagnosis settles the label of H1 by code; H2 was not diagnosed again, so it still reads
    # the old power and the check names it
    assert result["diagnosed"]["H1"]["label_set_by_code"] == "exploratory"
    assert ws.get("decision_rules")["H1"]["label"] == "exploratory"
    assert "H1" not in items.check_decision_rules(ws).reason
    assert "must be exploratory" in call(ctx, ws, "set_decision_rule", **small)["error"]
    assert call(ctx, ws, "set_decision_rule", **{**small, "label": "exploratory"})["ok"]
    assert "H1" not in items.check_decision_rules(ws).reason
    h1 = next(h for h in assemble(ws).hypotheses if h["id"] == "H1")
    assert h1["label_reason"].startswith("The diagnosed power at the SESOI is 0.")
    assert h1["label_reason"].endswith("below min_power 0.9.")


def test_the_diagnosis_counts_must_reach_the_limits_and_the_time_cap_is_named(tmp_path):
    ctx, ws = world.world(tmp_path, settings={"diagnosis_seconds": 0.01})
    world.fill(ctx, ws, until="external_validation")
    reason = items.check_design_diagnosis(ws).reason
    assert "repetitions ran" in reason or "no simulated table with no effect" in reason
    assert "time cap" in reason


def test_a_fidelity_beyond_the_tolerance_is_red(planned):
    _, ws = planned
    from logos_experiment_design.workspace import put

    diagnosis = copy.deepcopy(ws.get("diagnosis"))
    diagnosis["H3"]["twin"]["fidelity"]["marginal_max_tv"] = 0.9
    saved = ws.get("diagnosis")
    try:
        put(ws, "diagnosis", diagnosis)
        assert "twin marginals differ from the release" in items.check_design_diagnosis(ws).reason
    finally:
        put(ws, "diagnosis", saved)


def test_a_twin_naming_a_release_that_is_not_logged_is_red(planned):
    _, ws = planned
    from logos_experiment_design.workspace import put

    diagnosis = copy.deepcopy(ws.get("diagnosis"))
    diagnosis["H2"]["twin"]["releases"] = ["release-99"]
    saved = ws.get("diagnosis")
    try:
        put(ws, "diagnosis", diagnosis)
        assert "release log" in items.check_design_diagnosis(ws).reason
    finally:
        put(ws, "diagnosis", saved)


def test_the_robustness_item_wants_a_fork_that_computes(planned):
    _, ws = planned
    assert items.check_robustness(ws).ok
    status = ws.get("compile_status")
    assert all(s["main"] == "ok" for s in status.values())
    assert all(f["result"] == "ok" for s in status.values() for f in s["forks"].values())


def edited_diagnosis(ws, hid, change):
    """Run ``change(rule, entry)`` on copies of the rule and the diagnosis, store them, and return
    a function that puts the originals back."""
    from logos_experiment_design.workspace import put

    rules, diagnosis = ws.get("decision_rules"), ws.get("diagnosis")
    new_rules, new_diagnosis = copy.deepcopy(rules), copy.deepcopy(diagnosis)
    change(new_rules[hid], new_diagnosis[hid])
    put(ws, "decision_rules", new_rules)
    put(ws, "diagnosis", new_diagnosis)

    def restore():
        put(ws, "decision_rules", rules)
        put(ws, "diagnosis", diagnosis)

    return restore


def problems_of(ws, hid, text):
    return [p for p in items._diagnosis_problems(ws, hid) if text in p]


def test_a_negative_effect_planted_for_a_negative_direction_reaches_the_sesoi(planned):
    _, ws = planned

    def negative(rule, entry):
        rule["direction"] = entry["direction"] = "< 0"
        entry["planted"]["theta"] = -rule["sesoi"]

    restore = edited_diagnosis(ws, "H1", negative)
    try:
        assert problems_of(ws, "H1", "does not reach the SESOI") == []
        sesoi = ws.get("decision_rules")["H1"]["sesoi"]
        diagnosis = copy.deepcopy(ws.get("diagnosis"))
        diagnosis["H1"]["planted"]["theta"] = sesoi
        from logos_experiment_design.workspace import put

        put(ws, "diagnosis", diagnosis)
        assert problems_of(ws, "H1", "does not reach the SESOI")
    finally:
        restore()


def test_a_new_direction_or_level_stales_the_diagnosis(planned):
    from logos_experiment_design.plan import current_diagnosis

    _, ws = planned
    assert current_diagnosis(ws, "H1") is not None
    restore = edited_diagnosis(ws, "H1", lambda rule, entry: rule.update(direction="!= 0"))
    try:
        assert current_diagnosis(ws, "H1") is None
    finally:
        restore()
    restore = edited_diagnosis(ws, "H1", lambda rule, entry: entry.update(alpha=0.5))
    try:
        assert current_diagnosis(ws, "H1") is None
    finally:
        restore()


def test_new_words_for_the_sesoi_source_keep_the_diagnosis_and_change_the_lock_hash(planned):
    from logos_experiment_design.plan import current_diagnosis, program_hashes

    _, ws = planned
    before = program_hashes(ws)
    restore = edited_diagnosis(
        ws, "H1", lambda rule, entry: rule.update(sesoi_source="the same size, said in new words")
    )
    try:
        assert current_diagnosis(ws, "H1") is not None
        assert "H1" not in items.check_design_diagnosis(ws).reason
        assert program_hashes(ws) != before
    finally:
        restore()


def test_code_runs_the_diagnosis_only_for_a_plan_that_has_none_current(planned):
    _, ws = planned
    assert items.diagnosis_call(ws) is None  # every diagnosis matches the plan
    restore = edited_diagnosis(ws, "H1", lambda rule, entry: rule.update(direction="!= 0"))
    try:
        name, args = items.diagnosis_call(ws)  # a changed plan runs again
        assert name == "run_diagnosis" and args.hypothesis_ids == []
    finally:
        restore()
    assert items.diagnosis_call(ws) is None


def test_every_hypothesis_is_diagnosed_at_alpha_divided_by_the_family_size(planned):
    _, ws = planned
    hypotheses = ws.get("hypotheses")
    alphas = {h["id"]: ws.get("diagnosis")[h["id"]]["alpha"] for h in hypotheses}
    nominal = ws.get("limits")["alpha"]
    assert set(alphas.values()) == {nominal / len(hypotheses)}
    structure = items.assemble(ws).family_structure
    assert structure["secondary_power_alpha"] == nominal / len(hypotheses)


def test_the_diagnosis_of_a_family_of_four_uses_alpha_divided_by_four():
    from logos_experiment_design.workspace import diagnosis_alpha

    store = {
        "limits": {"alpha": 0.05},
        "hypotheses": [{"id": f"H{n}", "primary": n == 1} for n in range(1, 5)],
    }

    class Stub:
        def get(self, name):
            return store.get(name)

    assert [diagnosis_alpha(Stub(), f"H{n}") for n in range(1, 5)] == [0.05 / 4] * 4
    store["hypotheses"] = store["hypotheses"][:1]
    assert diagnosis_alpha(Stub(), "H1") == 0.05


def test_equivalence_checks_the_inside_share_and_asks_for_no_null_replicate(planned):
    _, ws = planned

    def equivalence(rule, entry):
        rule["direction"] = entry["direction"] = "≈ 0"
        entry["planted"]["theta"] = rule["sesoi"]
        entry["null"] = {
            "measured_on": "replicates_at_sesoi",
            "replicates": entry["planted"]["reps"],
            "false_positive_rate": 0.01,
            "mcse": 0.007,
        }

    restore = edited_diagnosis(ws, "H1", equivalence)
    limits = ws.get("limits")
    ws.put("limits", {**limits, "fpr_high": 0.08}, Actor.code)
    try:
        assert problems_of(ws, "H1", "no simulated table with no effect") == []
        assert problems_of(ws, "H1", "inside the SESOI band") == []
        diagnosis = copy.deepcopy(ws.get("diagnosis"))
        diagnosis["H1"]["null"]["false_positive_rate"] = 0.5
        from logos_experiment_design.workspace import put

        put(ws, "diagnosis", diagnosis)
        assert problems_of(ws, "H1", "inside the SESOI band")
    finally:
        ws.put("limits", limits, Actor.code)
        restore()


def test_an_estimate_without_an_interval_skips_the_theta_coverage_and_bias_checks(planned):
    _, ws = planned

    def no_interval(rule, entry):
        entry["planted"].update(interval=False, theta=99.0, coverage=0.0, bias=50.0)

    restore = edited_diagnosis(ws, "H1", no_interval)
    try:
        for text in ("does not reach the SESOI", "interval coverage", "the bias"):
            assert problems_of(ws, "H1", text) == []
    finally:
        restore()


def test_the_false_positive_window_of_a_secondary_allows_its_monte_carlo_error(planned):
    _, ws = planned
    from logos_experiment_design.workspace import put

    secondary = next(h["id"] for h in ws.get("hypotheses") if not h["primary"])
    saved, limits = ws.get("diagnosis"), ws.get("limits")
    # the default window, not the test world's wide one
    window = {"fpr_low": 0.02, "fpr_high": 0.08}
    put(ws, "limits", {**limits, **window})
    try:
        for rate, red in ((0.035, False), (0.09, True)):
            diagnosis = copy.deepcopy(saved)
            # tested at 0.05 / 3 over 200 null replicates: 0.035 is within three standard errors
            diagnosis[secondary]["null"] = {
                "measured_on": "null_replicates",
                "replicates": 200,
                "false_positive_rate": rate,
                "mcse": (rate * (1 - rate) / 200) ** 0.5,
            }
            put(ws, "diagnosis", diagnosis)
            reason = items.check_design_diagnosis(ws).reason
            assert ("false-positive rate" in reason) is red, (rate, reason)
            assert not red or "over 200 simulated tables with no effect" in reason
    finally:
        put(ws, "diagnosis", saved)
        put(ws, "limits", limits)


def test_a_program_turns_red_when_the_estimand_contrast_no_longer_fits_its_population(fresh):
    from logos_experiment_design.workspace import put

    ctx, ws = fresh
    assert "error" not in call(ctx, ws, "show_levels", **world.LEVELS)
    assert call(ctx, ws, "define_estimands", **world.ESTIMANDS)["ok"]
    stored = ws.get("estimands")
    put(ws, "estimands", {**stored, "H3": {**stored["H3"], "effect_measure": "linear_coefficient"}})
    kept = {
        **world.PROGRAMS[2],
        "family": "linear_regression",
        "reference_level": "No",
        "population": [{"variable": "AISelect", "levels": ["No", "Daily"]}],
    }
    assert call(ctx, ws, "set_program", **kept)["ok"]
    assert "H3" not in items.check_programs(ws).reason
    estimands = ws.get("estimands")
    contrast = {**estimands["H3"]["exposure"], "contrast": ["No", "Sometimes"]}
    put(ws, "estimands", {**estimands, "H3": {**estimands["H3"], "exposure": contrast}})
    red = items.check_programs(ws)
    assert not red.ok
    assert "H3: the population filter on AISelect drops Sometimes" in red.reason


def test_the_inside_share_window_of_a_secondary_equivalence_test_is_centred_on_0_025(planned):
    _, ws = planned
    from logos_experiment_design.workspace import put

    secondary = next(h["id"] for h in ws.get("hypotheses") if not h["primary"])
    limits = ws.get("limits")
    put(ws, "limits", {**limits, "fpr_high": 0.08})

    def equivalence(rate):
        def change(rule, entry):
            rule["direction"] = entry["direction"] = "≈ 0"
            entry["planted"].update(theta=rule["sesoi"], reps=1000)
            entry["null"] = {
                "measured_on": "replicates_at_sesoi",
                "replicates": 1000,
                "false_positive_rate": rate,
                "mcse": (rate * (1 - rate) / 1000) ** 0.5,
            }

        return change

    try:
        restore = edited_diagnosis(ws, secondary, equivalence(0.05))
        assert problems_of(ws, secondary, "inside the SESOI band") == []
        restore()
        restore = edited_diagnosis(ws, secondary, equivalence(0.09))
        assert problems_of(ws, secondary, "inside the SESOI band")
        restore()
    finally:
        put(ws, "limits", limits)


def test_the_label_reason_is_a_code_sentence_with_or_without_a_diagnosis(fresh):
    ctx, ws = fresh
    assert "error" not in call(ctx, ws, "show_levels", **world.LEVELS)
    assert call(ctx, ws, "define_estimands", **world.ESTIMANDS)["ok"]
    assert call(ctx, ws, "set_program", **world.PROGRAMS[0])["ok"]
    world.decline_convention(ctx, ws, "H1")
    rule = {**world.RULES[0], "label_reason": "the agent says whatever it likes"}
    assert call(ctx, ws, "set_decision_rule", **rule)["ok"]
    h1 = next(h for h in assemble(ws).hypotheses if h["id"] == "H1")
    assert h1["label_reason"] == (
        "The design diagnosis has not run for the current program and SESOI."
    )


def test_a_power_that_rounds_to_min_power_prints_more_digits_and_keeps_its_side(planned):
    from logos_experiment_design.workspace import put

    _, ws = planned
    limits = ws.get("limits")
    put(ws, "limits", {**limits, "min_power": 0.9})
    try:
        for power, side in ((0.8996, "below"), (0.9004, "at or above")):
            restore = edited_diagnosis(
                ws, "H1", lambda rule, entry, value=power: entry["power"].update(value=value)
            )
            reason = next(h for h in assemble(ws).hypotheses if h["id"] == "H1")["label_reason"]
            restore()
            assert reason == f"The diagnosed power at the SESOI is {power}, {side} min_power 0.9."
    finally:
        put(ws, "limits", limits)


def _released_numeric(ws, column, sigma):
    """A release of ``column`` whose quantiles are those of a lognormal with this sigma (a normal
    variable when sigma is None)."""
    levels = [round(i / 100, 2) for i in range(1, 100)]
    z = norm.ppf(levels)
    values = z if sigma is None else np.exp(sigma * z)
    answers = {"TAIL": {"columns": {column: {"kind": "numeric", "integer": False, "quantiles": {
        "levels": levels, "values": [float(v) for v in values]}}}}}  # fmt: skip
    ws.put("release_answers", {**ws.get("release_answers"), **answers}, Actor.code)
    return {"twin": {"releases": ["TAIL"]}}


def _tail_world(fresh, **program):
    ctx, ws = fresh
    call(ctx, ws, "show_levels", **world.LEVELS)
    call(ctx, ws, "define_estimands", **world.ESTIMANDS)
    return ctx, ws, {**world.PROGRAMS[0], **program}


def test_a_heavy_tailed_outcome_needs_a_recorded_choice_and_no_forced_transform(fresh):
    ctx, ws, program = _tail_world(fresh)
    assert call(ctx, ws, "set_program", **program)["ok"]
    current = items.programs.current(ws, "H1")
    entry = _released_numeric(ws, "JobSat", sigma=1.5)
    (problem,) = items.tail_problems(ws, "H1", entry, current)
    assert problem.startswith("H1: JobSat has heavy tails") and "tail_choices" in problem
    # a normal variable needs nothing: the matcher is silent when the tail is light
    quiet = _released_numeric(ws, "JobSat", sigma=None)
    assert items.tail_problems(ws, "H1", quiet, current) == []
    assert releases.tail_ratio({"kind": "categorical"}) is None
    # the choice to keep the raw scale is recorded with a reason, and nothing transforms it
    kept = {"variable": "JobSat", "reason": "the mean is the quantity the claim is about"}
    result = call(ctx, ws, "set_program", **program, tail_choices=[kept])
    assert result.get("ok"), result
    assert ws.get("tail_choices") == {"H1": {"JobSat": kept["reason"]}}
    entry = _released_numeric(ws, "JobSat", sigma=1.5)
    assert items.tail_problems(ws, "H1", entry, items.programs.current(ws, "H1")) == []
    assert items.programs.current(ws, "H1").transforms == []


def test_a_log_transform_of_a_heavy_tailed_variable_is_a_recorded_choice(fresh):
    ctx, ws, _ = _tail_world(fresh)
    assert call(ctx, ws, "set_program", **world.PROGRAMS[1])["ok"]
    current = items.programs.current(ws, "H2")
    entry = _released_numeric(ws, "ConvertedCompYearly", sigma=2.0)
    assert items.tail_problems(ws, "H2", entry, current) == []
    bare = current.model_copy(update={"transforms": []})
    (problem,) = items.tail_problems(ws, "H2", entry, bare)
    assert "ConvertedCompYearly has heavy tails" in problem and "log transform" in problem


def test_a_bias_counts_against_the_plan_only_beyond_its_monte_carlo_error(planned):
    _, ws = planned
    from logos_experiment_design.workspace import put

    saved_diagnosis, saved_limits = ws.get("diagnosis"), ws.get("limits")
    diagnosis = copy.deepcopy(saved_diagnosis)
    planted = diagnosis["H3"]["planted"]
    planted.update(theta=0.2, bias=-0.0227, mcse_bias=0.0107, interval=True, coverage=0.95)
    try:
        put(ws, "limits", {**saved_limits, "bias_tolerance": 0.1, "power_mcse_factor": 1.0})
        put(ws, "diagnosis", diagnosis)
        assert "the bias" not in items.check_design_diagnosis(ws).reason
        planted["bias"] = -0.05
        put(ws, "diagnosis", copy.deepcopy(diagnosis))
        reason = items.check_design_diagnosis(ws).reason
        assert "H3: the bias -0.05 exceeds 0.1" in reason and "Monte Carlo errors" in reason
    finally:
        put(ws, "diagnosis", saved_diagnosis)
        put(ws, "limits", saved_limits)


def test_the_lock_is_not_given_up_while_the_plan_is_ready_and_nobody_was_asked(tmp_path):
    """A gap that stays open is a limit of the plan, not a reason to end without the lock
    question: the agent may give the lock up only once the researcher was asked."""
    from types import SimpleNamespace

    from tests.support.world import call, fill, lock_tiers, world

    ctx, ws = world(tmp_path)
    fill(ctx, ws, until="prior_knowledge")
    # positive control: a plan that is not ready may be given up
    assert items.check_lock(ws).reason != items.READY
    assert items.lock_give_up_refusal(ws) == ""
    ctx.reply = ("researcher", "approve", "")
    call(ctx, ws, "record_prior_knowledge")
    assert call(ctx, ws, "record_premortem")["ok"]
    lock_tiers(ctx, ws)
    assert items.check_lock(ws).reason == items.READY
    assert "call lock_plan" in items.lock_give_up_refusal(ws)
    lock = next(i for i in items.CONTRACT if i.key == "lock")
    assert lock.give_up_refusal is items.lock_give_up_refusal
    # a question of the agent's own that nobody answered asked no one: still refused
    ws.put("own_questions", [{"status": "not_answered"}], Actor.code)
    assert "call lock_plan" in items.lock_give_up_refusal(ws)
    # the researcher answered the agent's own question (they may have said not to lock): lifted
    ws.put("own_questions", [{"status": "answered"}], Actor.user)
    assert items.lock_give_up_refusal(ws) == ""
    ws.put("own_questions", [], Actor.code)
    # once the researcher was asked, their answer stands and the agent may stop
    asked = [SimpleNamespace(action=items.LOCK_ACTION)]
    ws.decision_entries = lambda: asked  # type: ignore[method-assign]
    assert items.lock_give_up_refusal(ws) == ""
