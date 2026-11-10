"""Each tool refuses what a check would fail, with a reason that names the hypothesis and the
field, and writes its object when the call is sound."""

import copy

import pytest
from logos_contract import JobResult
from logos_engine.harness import Actor
from pydantic import ValidationError

from logos_experiment_design import items
from logos_experiment_design.plan import _hypothesis
from logos_experiment_design.tools.validation import validation_problems
from logos_experiment_design.workspace import put
from tests.support import world
from tests.support.world import call


def estimated(ctx, ws):
    """The levels of the exposure released, then the estimands defined."""
    assert "error" not in call(ctx, ws, "show_levels", **world.LEVELS)
    assert "error" not in call(ctx, ws, "define_estimands", **world.ESTIMANDS)


def measure_of(ws, hid, measure):
    """The estimand of ``hid`` as if it had been defined with another effect measure."""
    stored = ws.get("estimands")
    put(ws, "estimands", {**stored, hid: {**stored[hid], "effect_measure": measure}})


def test_define_estimands_needs_every_hypothesis(fresh):
    ctx, ws = fresh
    short = {"estimands": world.ESTIMANDS["estimands"][:2]}
    result = call(ctx, ws, "define_estimands", **short)
    assert "every hypothesis" in result["error"] and ws.get("estimands") is None


def test_define_estimands_refuses_a_variable_that_is_not_the_hypotheses(fresh):
    ctx, ws = fresh
    body = copy.deepcopy(world.ESTIMANDS)
    body["estimands"][0]["exposure"]["variable"] = "AISelect"
    result = call(ctx, ws, "define_estimands", **body)
    assert "H1: estimand.exposure.variable AISelect is not the exposure" in result["error"]


def test_define_estimands_needs_a_known_effect_measure(fresh):
    ctx, ws = fresh
    call(ctx, ws, "show_levels", **world.LEVELS)
    body = copy.deepcopy(world.ESTIMANDS)
    del body["estimands"][0]["effect_measure"]
    with pytest.raises(ValidationError, match="effect_measure"):
        call(ctx, ws, "define_estimands", **body)
    body["estimands"][0]["effect_measure"] = "points"
    refused = call(ctx, ws, "define_estimands", **body)["error"]
    assert "H1: estimand.effect_measure 'points' is not one of" in refused
    assert "log_odds_ratio" in refused and ws.get("estimands") is None


def test_define_estimands_refuses_an_empty_field(fresh):
    ctx, ws = fresh
    body = copy.deepcopy(world.ESTIMANDS)
    body["estimands"][2]["summary_measure"] = " "
    assert (
        "H3: estimand.summary_measure is empty"
        in call(ctx, ws, "define_estimands", **body)["error"]
    )


def test_define_estimands_stores_the_estimands_and_the_approval(fresh):
    ctx, ws = fresh
    estimated(ctx, ws)
    assert set(ws.get("estimands")) == {"H1", "H2", "H3"}
    assert ws.get("estimand_approval")


def test_set_protocol_refuses_a_missing_field_of_the_claim_type(fresh):
    ctx, ws = fresh
    fields = {k: v for k, v in world.TARGET_TRIAL.items() if k != "time_zero"}
    result = call(ctx, ws, "set_protocol", hypothesis_id="H1", fields=fields)
    assert "H1: protocol.time_zero is empty" in result["error"]
    result = call(ctx, ws, "set_protocol", hypothesis_id="H2", fields=world.TARGET_TRIAL)
    assert "not a field of a association protocol" in result["error"]


def test_set_protocol_refuses_a_covariate_measured_after_the_outcome(tmp_path):
    snapshot = world.snapshot_dict()
    snapshot["timeline"] = world.confirmed_timeline({"WorkExp": "after", "JobSat": "concurrent"})
    ctx, ws = world.world(tmp_path, snapshot=snapshot)
    assert "WorkExp" not in ws.get("hypotheses")[0]["covariates"]  # code never defaults to it
    # a covariate of the program that the timeline places after the outcome is still refused
    ws.put(
        "hypotheses",
        [{**h, "covariates": [*h["covariates"], "WorkExp"]} for h in ws.get("hypotheses")],
        Actor.code,
    )
    result = call(ctx, ws, "set_protocol", hypothesis_id="H1", fields=world.TARGET_TRIAL)
    assert "WorkExp is measured after the outcome" in result["error"]


def test_set_dag_is_only_for_causal_claims(fresh):
    ctx, ws = fresh
    result = call(ctx, ws, "set_dag", **{**world.DAG, "hypothesis_id": "H2"})
    assert "only causal claims have a diagram" in result["error"]


def test_set_dag_refuses_an_adjustment_set_that_leaves_a_backdoor_open(fresh):
    ctx, ws = fresh
    result = call(ctx, ws, "set_dag", **{**world.DAG, "adjustment_set": ["WorkExp"]})
    assert "backdoor path" in result["error"] and result["error"].startswith("H1:")


def test_set_dag_refuses_a_cycle(fresh):
    ctx, ws = fresh
    edges = [*world.DAG["edges"], ["JobSat", "RemoteWork"]]
    assert "cycle" in call(ctx, ws, "set_dag", **{**world.DAG, "edges": edges})["error"]


def test_set_dag_stores_a_sound_diagram(fresh):
    ctx, ws = fresh
    assert call(ctx, ws, "set_dag", **world.DAG)["ok"]
    assert ws.get("dags")["H1"]["adjustment_set"] == world.COVARIATES


def test_set_dag_refuses_a_diagram_that_drops_the_confounders_the_hypothesis_names(fresh):
    ctx, ws = fresh
    bare = {**world.DAG, "edges": [["RemoteWork", "JobSat"]], "adjustment_set": []}
    refused = call(ctx, ws, "set_dag", **bare)["error"]
    assert refused.startswith("H1: the hypothesis names") and "does not draw it as one" in refused
    assert ws.get("dags") is None
    unknown = {**bare, "nodes": bare["nodes"][:2]}
    assert "does not draw it" in call(ctx, ws, "set_dag", **unknown)["error"]


def test_set_dag_refuses_a_diagram_with_no_effect_to_estimate(fresh):
    ctx, ws = fresh
    no_effect = {**world.DAG, "edges": [], "adjustment_set": []}
    assert "does not descend from the exposure" in call(ctx, ws, "set_dag", **no_effect)["error"]


def _with_unmeasured_confounder(ws):
    """H1 names SocialStatus as a confounder; the dataset does not have it."""
    hypotheses = copy.deepcopy(ws.get("hypotheses"))
    hypotheses[0]["confounders"].append({"name": "SocialStatus", "card_ids": ["C1"]})
    ws.put("hypotheses", hypotheses, Actor.code)
    return {
        **world.DAG,
        "nodes": [*world.DAG["nodes"], {"name": "SocialStatus", "measured": False}],
        "edges": [*world.DAG["edges"], ["SocialStatus", "RemoteWork"], ["SocialStatus", "JobSat"]],
    }


def test_an_unmeasured_confounder_locks_as_a_stated_partial_adjustment(fresh):
    ctx, ws = fresh
    dag = _with_unmeasured_confounder(ws)
    refused = call(ctx, ws, "set_dag", **dag)["error"]
    assert "backdoor path" in refused and "residual_confounders" in refused
    result = call(ctx, ws, "set_dag", **dag, residual_confounders=["SocialStatus"])
    assert result["ok"] and result["residual_confounders"] == ["SocialStatus"]
    stored = ws.get("dags")["H1"]
    (residual,) = [i for i in stored["limitations"] if i["kind"] == "residual_confounding"]
    assert "SocialStatus" in residual["text"] and "not measured" in residual["text"]
    call(ctx, ws, "set_program", **world.PROGRAMS[0])
    assert items.check_adjustment(ws).ok


def test_a_declared_residual_that_does_not_cause_the_outcome_is_not_a_named_confounder(fresh):
    ctx, ws = fresh
    dag = _with_unmeasured_confounder(ws)
    dag["edges"] = [e for e in dag["edges"] if e != ["SocialStatus", "JobSat"]]
    dag["edges"].append(["SocialStatus", "RemoteWork"])
    refused = call(ctx, ws, "set_dag", **dag, residual_confounders=["SocialStatus"])["error"]
    assert "does not draw it as one" in refused


def test_set_dag_warns_of_an_instrument_in_the_adjustment_set(fresh):
    ctx, ws = fresh
    world.place_tier(ws, "AISelect", "before")
    dag = {
        **world.DAG,
        "nodes": [*world.DAG["nodes"], {"name": "AISelect", "measured": True}],
        "edges": [*world.DAG["edges"], ["AISelect", "RemoteWork"]],
        "adjustment_set": [*world.COVARIATES, "AISelect"],
    }
    result = call(ctx, ws, "set_dag", **dag)
    assert result["ok"]
    (warning,) = [t for t in result["limitations"] if "instrument" in t]
    assert "'AISelect'" in warning and "VanderWeele 2019" in warning
    assert call(ctx, ws, "set_dag", **world.DAG)["ok"]
    kinds = [i["kind"] for i in ws.get("dags")["H1"]["limitations"]]
    assert "instrument_adjusted" not in kinds


def test_the_plan_states_a_time_zero_the_data_cannot_show(fresh):
    ctx, ws = fresh
    assert call(ctx, ws, "set_dag", **world.DAG)["ok"]
    # the exposure is recorded before the outcome: time zero can be shown
    assert ws.get("dags")["H1"]["limitations"] == []
    world.place_tier(ws, "RemoteWork", "after")  # the tier of the outcome: neither comes first
    assert items.check_adjustment(ws).reason.endswith("call set_dag again")
    result = call(ctx, ws, "set_dag", **world.DAG)
    (zero,) = [i for i in ws.get("dags")["H1"]["limitations"] if i["kind"] == "time_zero_not_shown"]
    assert "the exposure RemoteWork has no known time order with the outcome JobSat" in zero["text"]
    assert "Time zero cannot be shown" in zero["text"] and zero["text"] in result["limitations"]


def test_set_dag_checks_the_estimands_exposure_not_the_first_variable_of_the_hypothesis(fresh):
    ctx, ws = fresh
    hypotheses = copy.deepcopy(ws.get("hypotheses"))
    hypotheses[0]["exposure"] = ["AISelect", "RemoteWork"]
    ws.put("hypotheses", hypotheses, Actor.code)
    estimated(ctx, ws)
    assert call(ctx, ws, "set_dag", **world.DAG)["ok"]


def test_set_program_needs_the_estimands(fresh):
    ctx, ws = fresh
    assert (
        "define the estimands first" in call(ctx, ws, "set_program", **world.PROGRAMS[0])["error"]
    )


def test_set_program_builds_the_registry_row(fresh):
    ctx, ws = fresh
    estimated(ctx, ws)
    assert call(ctx, ws, "set_program", **world.PROGRAMS[0])["ok"]
    row = ws.get("programs")["H1"]
    assert (row["experiment_id"], row["type"], row["datasets"]) == (
        "H1-main",
        "analysis",
        ["primary"],
    )
    assert (row["exposure"], row["outcome"], row["role"], row["rows"]) == (
        ["RemoteWork"],
        ["JobSat"],
        "primary",
        "confirmation",
    )


def test_set_program_rows_are_all_when_the_snapshot_keeps_no_split(tmp_path):
    ctx, ws = world.world(tmp_path, split_kind="none")
    estimated(ctx, ws)
    call(ctx, ws, "set_program", **world.PROGRAMS[2])
    assert ws.get("programs")["H3"]["rows"] == "all"


def test_set_program_refuses_a_family_that_does_not_fit(fresh):
    ctx, ws = fresh
    estimated(ctx, ws)
    result = call(ctx, ws, "set_program", hypothesis_id="H1", family="chi_square")
    assert "H1: family chi_square does not fit" in result["error"]


def test_set_program_tells_how_to_score_a_rated_column(tmp_path):
    ctx, ws = world.world(tmp_path, measures={"JobSat": "ordinal"})
    estimated(ctx, ws)
    result = call(ctx, ws, "set_program", hypothesis_id="H1", family="linear_regression")
    assert "scale_mean" in result["error"] and "JobSat_score" in result["error"]
    scored = {
        "hypothesis_id": "H1",
        "family": "linear_regression",
        "reference_level": "In-person",
        "outcome": "JobSat_score",
        "transforms": [{"kind": "scale_mean", "variables": ["JobSat"], "into": "JobSat_score"}],
    }
    assert call(ctx, ws, "set_program", **scored)["ok"]


def test_set_program_refuses_unknown_variables_and_filters(fresh):
    ctx, ws = fresh
    estimated(ctx, ws)
    result = call(
        ctx, ws, "set_program", hypothesis_id="H1", family="linear_regression", covariates=["Nope"]
    )
    assert "not in the dictionary: Nope" in result["error"]
    filtered = {**world.PROGRAMS[2], "population": [{"variable": "Nope", "levels": ["a"]}]}
    assert "not in the dictionary: Nope" in call(ctx, ws, "set_program", **filtered)["error"]


def test_set_program_makes_a_plan_requirement_a_filter(fresh):
    ctx, ws = fresh
    estimated(ctx, ws)
    ws.put(
        "plan_requirements",
        [{**world.REQUIREMENT, "column": "WorkExp", "what": "experience of at most 60 years"}],
        Actor.code,
    )
    result = call(ctx, ws, "set_program", **world.PROGRAMS[0])
    assert "experience of at most 60 years" in result["error"]
    filtered = {
        **world.PROGRAMS[0],
        "population": [{"variable": "WorkExp", "min": 0, "max": 60}],
    }
    assert call(ctx, ws, "set_program", **filtered)["ok"]


def test_set_program_makes_a_population_requirement_of_the_question_map_a_filter(tmp_path):
    snapshot = world.snapshot_dict()
    snapshot["question_map"] = [
        {
            "column": "Country",
            "kind": "population",
            "requirement": "Population: developers in US",
            "coverage_by": "researcher",
        }
    ]
    ctx, ws = world.world(tmp_path, snapshot=snapshot)
    assert ws.get("population_requirements") == [
        {"column": "Country", "requirement": "Population: developers in US"}
    ]
    estimated(ctx, ws)
    result = call(ctx, ws, "set_program", **world.PROGRAMS[0])
    assert "add a population filter on Country" in result["error"]
    call(ctx, ws, "show_levels", variables=["Country"])
    filtered = {
        **world.PROGRAMS[0],
        "population": [
            *world.PROGRAMS[0].get("population", []),
            {"variable": "Country", "levels": ["US"]},
        ],
    }
    # Country is now held at one value, so it adjusts for nothing and leaves the covariates
    refused = call(ctx, ws, "set_program", **filtered)["error"]
    assert "H1: covariate Country has one value after the population filter" in refused
    assert "Remove it from the covariates" in refused and ws.get("programs") is None
    covariates = [c for c in world.COVARIATES if c != "Country"]
    assert call(ctx, ws, "set_program", **{**filtered, "covariates": covariates})["ok"]
    # the adjustment set keeps Country: the restriction conditions on it
    assert call(ctx, ws, "set_dag", **world.DAG)["ok"]
    assert items.check_adjustment(ws).ok


def test_a_population_row_only_a_model_reported_is_a_limitation_and_no_filter(tmp_path):
    snapshot = world.snapshot_dict()
    row = {"column": "Country", "kind": "population", "requirement": "Developers in US"}
    snapshot["question_map"] = [{**row, "coverage_by": "agent"}]
    ctx, ws = world.world(tmp_path, snapshot=snapshot)
    assert ws.get("population_requirements") == []
    assert ws.get("population_limitations") == [
        {"column": "Country", "requirement": "Developers in US", "why": "unconfirmed"}
    ]
    estimated(ctx, ws)
    assert call(ctx, ws, "set_program", **world.PROGRAMS[0])["ok"]
    # positive control: the same row approved by the researcher still demands a filter
    snapshot["question_map"] = [{**row, "coverage_by": "researcher"}]
    (tmp_path / "approved").mkdir()
    ctx, ws = world.world(tmp_path / "approved", snapshot=snapshot)
    estimated(ctx, ws)
    assert (
        "add a population filter on Country"
        in call(ctx, ws, "set_program", **world.PROGRAMS[0])["error"]
    )


def test_a_population_requirement_on_a_column_with_no_levels_is_a_limitation(tmp_path):
    snapshot = world.snapshot_dict()
    identifier = {**snapshot["dictionary"][0], "column": "student_id", "measure": "scale"}
    snapshot["dictionary"] = [*snapshot["dictionary"], identifier]
    snapshot["question_map"] = [
        {"column": "student_id", "kind": "population", "requirement": "Population"},
        {
            "column": "Country",
            "kind": "population",
            "requirement": "Developers in US",
            "coverage_by": "researcher",
        },
    ]
    ctx, ws = world.world(tmp_path, snapshot=snapshot)
    wanted = {"column": "student_id", "requirement": "Population"}
    assert ws.get("population_limitations") == [wanted]
    # positive control: a column with levels stays a filter the program must carry
    assert ws.get("population_requirements") == [
        {"column": "Country", "requirement": "Developers in US"}
    ]
    estimated(ctx, ws)
    refused = call(ctx, ws, "set_program", **world.PROGRAMS[0])["error"]
    assert "add a population filter on Country" in refused and "student_id" not in refused
    stated = _hypothesis(ws, ws.get("hypotheses")[0])
    assert stated["population_limitations"] == [wanted]


def test_a_population_requirement_on_a_key_column_is_a_limitation_whatever_its_measure(tmp_path):
    snapshot = world.snapshot_dict()
    key = {**snapshot["dictionary"][0], "column": "farm_id", "measure": "nominal", "role": "key"}
    snapshot["dictionary"] = [*snapshot["dictionary"], key]
    snapshot["question_map"] = [
        {"column": "farm_id", "kind": "population", "requirement": "Farms in the dataset"},
        {
            "column": "Country",
            "kind": "population",
            "requirement": "Developers in US",
            "coverage_by": "researcher",
        },
    ]
    _, ws = world.world(tmp_path, snapshot=snapshot)
    assert ws.get("population_limitations") == [
        {"column": "farm_id", "requirement": "Farms in the dataset"}
    ]
    # positive control: a nominal column that is no key stays a filter the program must carry
    assert ws.get("population_requirements") == [
        {"column": "Country", "requirement": "Developers in US"}
    ]


def test_a_plan_requirement_on_an_outcome_is_not_a_filter_and_a_filter_on_it_is_refused(fresh):
    ctx, ws = fresh
    estimated(ctx, ws)
    assert call(ctx, ws, "set_program", **world.PROGRAMS[1])[
        "ok"
    ]  # the requirement is on its outcome
    filtered = {
        **world.PROGRAMS[1],
        "population": [{"variable": "ConvertedCompYearly", "min": 1000, "max": 1000000}],
    }
    result = call(ctx, ws, "set_program", **filtered)
    assert (
        "selects rows by the outcome" in result["error"]
        and "ConvertedCompYearly" in result["error"]
    )


def test_a_filter_on_the_source_of_the_outcome_score_is_refused(fresh):
    ctx, ws = fresh
    estimated(ctx, ws)
    scored = {
        **world.PROGRAMS[2],
        "family": "kruskal",
        "population": [{"variable": "JobSat", "min": 1, "max": 9}],
    }
    assert "selects rows by the outcome" in call(ctx, ws, "set_program", **scored)["error"]


def test_set_program_needs_the_log_transform_the_estimand_names(fresh):
    ctx, ws = fresh
    estimated(ctx, ws)
    plain = {k: v for k, v in world.PROGRAMS[1].items() if k != "transforms"}
    assert "add a log transform" in call(ctx, ws, "set_program", **plain)["error"]


def test_a_family_that_may_not_converge_declares_a_fallback(fresh):
    from logos_experiment_design import programs

    _, ws = fresh
    row = {"family": "logistic_regression", "outcome": ["JobSat"], "exposure": ["RemoteWork"]}
    found = programs.problems(ws, "H1", {**row, "fallbacks": []})
    assert any("not_converged fallback" in p for p in found)
    ok = {**row, "fallbacks": [{"when": "not_converged", "use": "chi_square"}]}
    assert not any("fallback" in p for p in programs.problems(ws, "H1", ok))


def test_repeated_units_refuse_a_family_and_a_fallback_that_do_not_cluster(fresh):
    from logos_experiment_design import programs

    _, ws = fresh
    row = {"family": "logistic_regression", "outcome": ["JobSat"], "exposure": ["RemoteWork"]}
    fallback = {"when": "not_converged", "use": "chi_square"}
    unclustered = {**row, "fallbacks": [fallback]}
    assert not any("repeat the units" in p for p in programs.problems(ws, "H1", unclustered))
    ws.put("split", {**ws.get("split"), "analysis_unit": "subject"}, Actor.code)
    found = [p for p in programs.problems(ws, "H1", unclustered) if "subject" in p]
    assert len(found) == 1 and "fallback chi_square" in found[0]
    assert "linear_regression, logistic_regression, mean_difference" in found[0]
    rank = {**unclustered, "family": "rank_difference"}
    assert sum("subject" in p for p in programs.problems(ws, "H1", rank)) == 2
    clustered = {**row, "fallbacks": [{"when": "not_converged", "use": "linear_regression"}]}
    assert not any("subject" in p for p in programs.problems(ws, "H1", clustered))


def test_the_diagnosis_asks_the_data_host_for_the_shares_between_units(fresh, monkeypatch):
    from types import SimpleNamespace

    from logos_engine import StepError

    from logos_experiment_design import releases
    from logos_experiment_design.tools import diagnosis as tool

    ctx, ws = fresh
    program = SimpleNamespace(exposure=["RemoteWork"], outcome=["JobSat"])
    assert tool.repeated_units(ctx, ws, program, 600) == (None, None)  # no analysis unit
    ws.put("split", {**ws.get("split"), "analysis_unit": "subject"}, Actor.code)
    asked = []

    def answer(_ctx, _ws, calls, op):
        asked.append((op, [c["column"]["name"] for c in calls], {c["unit"] for c in calls}))
        return "job", [
            {"unit_icc": {"n_units": 100, "n_rows": 300, "icc": 1.0}},
            {"unit_icc": {"n_units": 100, "n_rows": 300, "icc": 0.6}},
        ]

    monkeypatch.setattr(releases, "ask", answer)
    units, note = tool.repeated_units(ctx, ws, program, 600)
    assert asked == [("unit_icc", [program.exposure[0], program.outcome[0]], {"subject"})]
    assert (units.n_units, units.icc_exposure, units.icc_outcome, note) == (200, 1.0, 0.6, None)

    def refuse(*_args, **_kwargs):
        raise StepError("RUNNER_OFFLINE", "no runner")

    monkeypatch.setattr(releases, "ask", refuse)
    units, note = tool.repeated_units(ctx, ws, program, 600)
    assert units is None and "not adjusted" in note and "subject" in note


def test_set_decision_rule_refuses_a_direction_against_the_prediction(fresh):
    ctx, ws = fresh
    rule = {**world.RULES[0], "direction": "< 0"}
    assert (
        "does not agree with the prediction > 0"
        in call(ctx, ws, "set_decision_rule", **rule)["error"]
    )
    assert call(ctx, ws, "set_decision_rule", **world.RULES[2])["ok"]


def test_a_no_effect_prediction_takes_the_no_effect_direction_only(fresh):
    ctx, ws = fresh
    hypotheses = copy.deepcopy(ws.get("hypotheses"))
    hypotheses[2]["prediction"] = "≈ 0"
    ws.put("hypotheses", hypotheses, Actor.code)
    two_sided = {**world.RULES[2], "direction": "!= 0"}
    assert (
        "does not agree with the prediction ≈ 0"
        in (call(ctx, ws, "set_decision_rule", **two_sided)["error"])
    )
    assert call(ctx, ws, "set_decision_rule", **{**world.RULES[2], "direction": "≈ 0"})["ok"]


def test_set_decision_rule_refuses_an_empty_source(fresh):
    ctx, ws = fresh
    rule = {**world.RULES[0], "sesoi_source": " "}
    assert "sesoi_source is empty" in call(ctx, ws, "set_decision_rule", **rule)["error"]


def test_set_robustness_needs_the_program_and_a_real_change(fresh):
    ctx, ws = fresh
    assert (
        "set the program first" in call(ctx, ws, "set_robustness", **world.ROBUSTNESS[0])["error"]
    )
    estimated(ctx, ws)
    call(ctx, ws, "set_program", **world.PROGRAMS[0])
    same = {
        **world.ROBUSTNESS[0],
        "forks": [
            {
                "name": "same",
                "change": "nothing",
                "program": {"family": "linear_regression", "covariates": world.COVARIATES},
            }
        ],
    }
    assert "changes nothing" in call(ctx, ws, "set_robustness", **same)["error"]


def test_set_robustness_refuses_an_outcome_as_negative_control(fresh):
    ctx, ws = fresh
    estimated(ctx, ws)
    call(ctx, ws, "set_program", **world.PROGRAMS[0])
    body = {**world.ROBUSTNESS[0], "negative_control_variable": "ConvertedCompYearly"}
    assert "is an outcome of a hypothesis" in call(ctx, ws, "set_robustness", **body)["error"]


def test_set_robustness_asks_a_causal_claim_for_a_sensitivity_analysis(fresh):
    ctx, ws = fresh
    estimated(ctx, ws)
    call(ctx, ws, "set_program", **world.PROGRAMS[0])
    body = {k: v for k, v in world.ROBUSTNESS[0].items() if k != "sensitivity"}
    assert "needs a sensitivity analysis" in call(ctx, ws, "set_robustness", **body)["error"]


def test_set_robustness_stores_the_fork_as_a_registry_row(fresh):
    ctx, ws = fresh
    estimated(ctx, ws)
    call(ctx, ws, "set_program", **world.PROGRAMS[0])
    assert call(ctx, ws, "set_robustness", **world.ROBUSTNESS[0])["ok"]
    fork = ws.get("robustness")["H1"]["forks"][0]["program"]
    assert fork["experiment_id"] == "H1-fork-1" and fork["family"] == "mean_difference"
    assert fork["role"] == "exploratory" and fork["exposure"] == ["RemoteWork"]


def test_a_fork_may_not_take_a_name_code_keeps_for_its_own_forks(fresh):
    ctx, ws = fresh
    estimated(ctx, ws)
    call(ctx, ws, "set_program", **world.PROGRAMS[0])
    args = copy.deepcopy(world.ROBUSTNESS[0])
    args["forks"][0]["name"] = "wide_adjustment"
    result = call(ctx, ws, "set_robustness", **args)
    assert "code adds the forks named ['wide_adjustment']" in result["error"]


def test_a_fork_without_the_score_transform_analyses_the_estimand_outcome(fresh):
    ctx, ws = fresh
    estimated(ctx, ws)
    scored = {
        **world.PROGRAMS[0],
        "outcome": "JobSat_score",
        "transforms": [{"kind": "scale_mean", "variables": ["JobSat"], "into": "JobSat_score"}],
    }
    assert call(ctx, ws, "set_program", **scored)["ok"]
    fork = copy.deepcopy(world.ROBUSTNESS[0])
    fork["forks"][0]["program"]["transforms"] = []
    assert call(ctx, ws, "set_robustness", **fork)["ok"]
    assert ws.get("robustness")["H1"]["forks"][0]["program"]["outcome"] == ["JobSat"]


def test_set_external_validation_follows_the_harmonisation(fresh):
    ctx, ws = fresh
    wrong = {**world.VALIDATION[0], "column_map": {"RemoteWork": "Other", "JobSat": "JobSat_v2"}}
    assert (
        "RemoteWork is paired with RemoteWork_v2"
        in call(ctx, ws, "set_external_validation", **wrong)["error"]
    )
    absent = {
        **world.VALIDATION[0],
        "column_map": {**world.VALIDATION[0]["column_map"], "Country": "Country_v2"},
    }
    assert (
        "Country has no counterpart" in call(ctx, ws, "set_external_validation", **absent)["error"]
    )
    assert call(ctx, ws, "set_external_validation", **world.VALIDATION[1])["ok"]


def _unpair(ws, column):
    """The validation source as if its harmonisation had found no counterpart for ``column``."""
    sources = copy.deepcopy(ws.get("validation_sources"))
    pairs = sources[0]["harmonisation"]["pairs"]
    sources[0]["harmonisation"]["pairs"] = [p for p in pairs if p["primary_column"] != column]
    put(ws, "validation_sources", sources)


def test_a_covariate_without_a_counterpart_is_left_out_of_the_validation(fresh):
    ctx, ws = fresh
    estimated(ctx, ws)
    call(ctx, ws, "set_program", **world.PROGRAMS[0])
    _unpair(ws, "WorkExp")
    body = copy.deepcopy(world.VALIDATION[0])
    del body["column_map"]["WorkExp"]
    result = call(ctx, ws, "set_external_validation", **body)
    # the later survey also lacks EdLevel and Country
    left_out = {"WorkExp", "EdLevel", "Country"}
    assert result["ok"] and set(result["unadjusted_for"]) == left_out
    assert set(ws.get("external_validation")["H1"]["unadjusted_for"]) == left_out


def test_a_hypothesis_whose_exposure_has_no_counterpart_needs_no_validation(fresh):
    ctx, ws = fresh
    estimated(ctx, ws)
    call(ctx, ws, "set_program", **world.PROGRAMS[0])
    _unpair(ws, "RemoteWork")
    assert validation_problems(ws, "H1", None) == []
    result = call(ctx, ws, "set_external_validation", **world.VALIDATION[0])
    assert "RemoteWork has no counterpart" in result["error"]


def test_set_external_validation_needs_a_validation_source(tmp_path):
    ctx, ws = world.world(tmp_path, validation=False)
    assert (
        "no validation source"
        in call(ctx, ws, "set_external_validation", **world.VALIDATION[0])["error"]
    )


def test_run_diagnosis_needs_the_program_and_the_decision_rule(fresh):
    ctx, ws = fresh
    assert "set the program first" in call(ctx, ws, "run_diagnosis")["error"]
    estimated(ctx, ws)
    call(ctx, ws, "set_program", **world.PROGRAMS[0])
    assert (
        "set the decision rule first"
        in call(ctx, ws, "run_diagnosis", hypothesis_ids=["H1"])["error"]
    )


def small_world(tmp_path):
    ctx, ws = world.world(tmp_path)
    estimated(ctx, ws)
    call(ctx, ws, "set_program", **world.PROGRAMS[2])
    world.decline_convention(ctx, ws, "H3")
    call(ctx, ws, "set_decision_rule", **world.RULES[2])
    return ctx, ws


def test_run_diagnosis_asks_the_data_host_once_and_never_for_an_outcome_relation(tmp_path):
    ctx, ws = small_world(tmp_path)
    result = call(ctx, ws, "run_diagnosis", hypothesis_ids=["H3"])
    assert "error" not in result and set(result["diagnosed"]) == {"H3"}
    assert len(ctx.sent) == 2 and ctx.sent[1].kind == "table"  # the levels job, then this one
    (relations,) = [c.args for c in ctx.sent[1].table.calls]
    assert [c["name"] for c in relations["columns"]] == ["JobSat", "AISelect"]
    assert relations["related"] == ["AISelect"]  # the outcome relates to nothing
    log = ws.get("releases")
    assert [r["id"] for r in log] == ["release-1", "release-2", "release-3"]
    assert log[2]["op"] == "relations"
    entry = ws.get("diagnosis")["H3"]
    complete = ws.get("release_answers")["release-3"]["complete"]
    assert complete < 700  # the release read the reserve rows only
    assert entry["twin"]["releases"] == ["release-3"] and entry["twin"]["n"] == round(4 * complete)
    assert entry["split"]["agrees"] and entry["program_sha256"]


def test_run_diagnosis_reuses_a_release_with_identical_arguments(tmp_path):
    ctx, ws = small_world(tmp_path)
    call(ctx, ws, "run_diagnosis", hypothesis_ids=["H3"])
    call(ctx, ws, "run_diagnosis", hypothesis_ids=["H3"])
    assert len(ctx.sent) == 2 and len(ws.get("releases")) == 3  # the levels job and one diagnosis


def test_the_recorded_twin_size_redraws_the_golden_twin_when_units_repeat(tmp_path, monkeypatch):
    from logos_analysis import twin
    from logos_analysis.program import golden

    from logos_experiment_design import programs
    from logos_experiment_design.science.diagnosis import RepeatedUnits
    from logos_experiment_design.tools import diagnosis as tool
    from logos_experiment_design.workspace import limits_of

    ctx, ws = small_world(tmp_path)
    # every unit holds four rows, so the twin shrinks to a quarter of the rows of the analysis
    monkeypatch.setattr(
        tool,
        "repeated_units",
        lambda _ctx, _ws, _program, n: (RepeatedUnits(max(2, n // 4), 1.0, 1.0), None),
    )
    assert "error" not in call(ctx, ws, "run_diagnosis", hypothesis_ids=["H3"])
    entry = ws.get("diagnosis")["H3"]
    rows = entry["repeated_units"]["n_rows"]
    assert entry["twin"]["n"] == entry["repeated_units"]["n_effective"] < rows
    answer = ws.get("release_answers")[entry["twin"]["releases"][0]]
    card = twin.twin_card(answer, ws.get("variables"), limits_of(ws).min_cell)
    drawn = twin.draw_twin(answer, card, entry["twin"]["n"], entry["twin"]["seed"])
    again = golden(programs.current(ws, "H3"), card, drawn, entry["twin"]["seed"])
    assert again["sha256"] == entry["golden"]["sha256"]


def test_run_diagnosis_asks_for_nothing_on_the_outcome_of_another_hypothesis(planned):
    ctx, ws = planned
    for request in ctx.sent:
        for item in request.table.calls:
            related = set(item.args["related"])
            assert not related & {"JobSat", "ConvertedCompYearly"}
    # the first job released level labels, the second the spread of the outcome of the margin
    # question; the rest are the diagnosis, one job per outcome and exposure pair
    diagnosis = ctx.sent[2:]
    assert len(diagnosis) == 2
    assert sum(len(r.table.calls) for r in diagnosis) == len(ws.get("releases")) - 3


def test_a_failed_job_is_a_refusal_not_a_crash(tmp_path):
    ctx, ws = small_world(tmp_path)
    ctx.jobs = lambda request: JobResult(
        status="failed_technical", error="boom", runner_version="t"
    )
    result = call(ctx, ws, "run_diagnosis", hypothesis_ids=["H3"])
    assert "could not compute the release" in result["error"] and "diagnosis" not in ws.names()


def test_a_release_the_host_refuses_is_a_refusal(tmp_path):
    ctx, ws = small_world(tmp_path)
    ctx.jobs = lambda request: JobResult(
        status="done",
        table=[{"error": "the population has fewer than min_cell rows"}],
        runner_version="t",
    )
    result = call(ctx, ws, "run_diagnosis", hypothesis_ids=["H3"])
    assert "released nothing" in result["error"] and len(ws.get("releases")) == 2


def test_a_program_that_does_not_compute_on_the_twin_is_named(tmp_path):
    from logos_experiment_design import items

    ctx, ws = world.world(tmp_path)
    estimated(ctx, ws)
    # two groups are compared, but the exposure has three levels: set_program refuses it
    refused = call(ctx, ws, "set_program", hypothesis_id="H3", family="mean_difference")
    assert "compares two exposure levels" in refused["error"]
    # a stored program that slipped through still reads red once the twin refuses it
    assert call(ctx, ws, "set_program", **world.PROGRAMS[2])["ok"]
    row = {**ws.get("programs")["H3"], "family": "mean_difference", "reference_level": "No"}
    ws.put("programs", {**ws.get("programs"), "H3": row}, Actor.agent)
    same_measure = {**ws.get("estimands")["H3"], "effect_measure": "mean_difference"}
    ws.put("estimands", {**ws.get("estimands"), "H3": same_measure}, Actor.agent)
    world.decline_convention(ctx, ws, "H3")
    call(ctx, ws, "set_decision_rule", **world.RULES[2])
    result = call(ctx, ws, "run_diagnosis", hypothesis_ids=["H3"])
    assert result["error"].startswith("H3: the program does not compute on the twin")
    assert "diagnosis" not in ws.names()
    red = items.check_programs(ws)
    assert not red.ok and "H3: family mean_difference compares two exposure levels" in red.reason
    red = items.check_design_diagnosis(ws)
    assert not red.ok and "H3: the program does not compute on the twin" in red.reason


def _constant_country_program(ctx, ws):
    """H1 with a Country filter at one level and Country back among the covariates, as if a
    stored program slipped past set_program."""
    estimated(ctx, ws)
    call(ctx, ws, "show_levels", variables=["Country"])
    covariates = [c for c in world.COVARIATES if c != "Country"]
    program = {
        **world.PROGRAMS[0],
        "covariates": covariates,
        "population": [{"variable": "Country", "levels": ["US"]}],
    }
    assert call(ctx, ws, "set_program", **program)["ok"]
    row = ws.get("programs")["H1"]
    ws.put(
        "programs",
        {**ws.get("programs"), "H1": {**row, "covariates": world.COVARIATES}},
        Actor.agent,
    )
    world.decline_convention(ctx, ws, "H1")
    call(ctx, ws, "set_decision_rule", **world.RULES[0])


def test_a_constant_covariate_reads_red_and_the_twin_names_it(tmp_path):
    ctx, ws = world.world(tmp_path)
    _constant_country_program(ctx, ws)
    red = items.check_programs(ws)
    assert not red.ok and "H1: covariate Country has one value after the population filter" in (
        red.reason
    )
    result = call(ctx, ws, "run_diagnosis", hypothesis_ids=["H1"])
    assert result["error"].startswith("H1: the program does not compute on the twin")
    assert "(design_invalid)" in result["error"]
    assert "The covariates Country hold one value" in result["error"]
    assert "diagnosis" not in ws.names()


def test_lock_plan_is_refused_while_an_item_is_open(fresh):
    ctx, ws = fresh
    result = call(ctx, ws, "lock_plan")
    assert "these items are not met" in result["error"] and ws.get("lock") is None


def test_fidelity_is_measured_on_a_draw_of_the_big_twin_size(tmp_path, monkeypatch):
    from logos_experiment_design.tools import diagnosis as tool

    ctx, ws = small_world(tmp_path)
    seen = []
    measure = tool.twin.fidelity

    def counted(frame, answer):
        seen.append(len(frame))
        return measure(frame, answer)

    monkeypatch.setattr(tool.twin, "fidelity", counted)
    call(ctx, ws, "run_diagnosis", hypothesis_ids=["H3"])
    n = ws.get("diagnosis")["H3"]["twin"]["n"]
    assert seen == [min(ctx.settings.big_factor * n, ctx.settings.max_rows)]
    assert seen[0] > n


def test_every_release_of_a_hypothesis_covers_the_main_population(tmp_path):
    from logos_experiment_design.tools import diagnosis as tool

    ctx, ws = small_world(tmp_path)
    main = ws.get("programs")["H3"]
    fork = {
        **main,
        "covariates": ["WorkExp"],
        "population": [{"variable": "Country", "levels": ["Peru"], "min": None, "max": None}],
    }
    ws.put("robustness", {"H3": {"forks": [{"name": "country", "program": fork}]}}, Actor.agent)
    rows = tool._needed(ws, ["H3"])["H3"]
    assert [name for name, _, _ in rows] == ["main", "country"]
    assert rows[0][2]["population"] == rows[1][2]["population"] == main["population"]
    asked = {c["name"] for c in rows[1][2]["columns"]}
    assert {"Country", "WorkExp"} <= asked  # the fork's own filter is applied to the twin rows


def test_show_levels_releases_the_labels_once_and_logs_them(fresh):
    ctx, ws = fresh
    result = call(ctx, ws, "show_levels", variables=["RemoteWork", "AISelect"])
    shown = result["variables"]["RemoteWork"]["levels"]
    assert {level["label"] for level in shown} == {"In-person", "Remote"}
    assert all(level["count"] > 0 for level in shown)
    assert len(ctx.sent) == 1 and len(ctx.sent[0].table.calls) == 2
    for item in ctx.sent[0].table.calls:
        assert item.args["related"] == [] and item.args["population"] == []
    assert [r["columns"] for r in ws.get("releases")] == [["RemoteWork"], ["AISelect"]]
    call(ctx, ws, "show_levels", variables=["RemoteWork"])
    assert len(ctx.sent) == 1 and len(ws.get("releases")) == 2  # an identical release is reused


def test_show_levels_refuses_a_variable_outside_the_dictionary(fresh):
    ctx, ws = fresh
    assert (
        "not in the dictionary: Nope" in call(ctx, ws, "show_levels", variables=["Nope"])["error"]
    )
    assert ctx.sent == []


def test_a_level_nobody_released_is_refused_with_the_known_labels(fresh):
    ctx, ws = fresh
    estimated(ctx, ws)
    ws.put("releases", [], Actor.code)  # nothing is known about the levels now
    first = call(ctx, ws, "set_program", **world.PROGRAMS[0])
    assert "call show_levels" in first["error"] and "RemoteWork" in first["error"]
    call(ctx, ws, "show_levels", **world.LEVELS)
    guessed = {**world.PROGRAMS[0], "reference_level": "Fully in-person"}
    refused = call(ctx, ws, "set_program", **guessed)["error"]
    assert "'Fully in-person' is not a level of RemoteWork" in refused
    assert "In-person" in refused and "Remote" in refused
    assert call(ctx, ws, "set_program", **world.PROGRAMS[0])["ok"]


def test_a_population_level_and_a_fork_level_must_be_released_labels(fresh):
    ctx, ws = fresh
    estimated(ctx, ws)
    call(ctx, ws, "show_levels", variables=["Country"])
    guessed = {
        **world.PROGRAMS[0],
        "population": [{"variable": "Country", "levels": ["Narnia"]}],
    }
    assert (
        "population levels 'Narnia' is not a level of Country"
        in (call(ctx, ws, "set_program", **guessed)["error"])
    )
    call(ctx, ws, "set_program", **world.PROGRAMS[0])
    fork = {
        "name": "other",
        "change": "other reference",
        "program": {"family": "linear_regression", "reference_level": "Elsewhere"},
    }
    body = {**world.ROBUSTNESS[0], "forks": [fork]}
    assert "is not a level of RemoteWork" in call(ctx, ws, "set_robustness", **body)["error"]


def test_covariates_need_a_family_that_adjusts(fresh):
    ctx, ws = fresh
    estimated(ctx, ws)
    ranked = {**world.PROGRAMS[0], "family": "mean_difference"}
    result = call(ctx, ws, "set_program", **ranked)
    assert "ignores covariates" in result["error"] and "linear_regression" in result["error"]


def test_an_adjustment_set_needs_a_family_that_adjusts(fresh):
    from logos_experiment_design import items

    ctx, ws = fresh
    estimated(ctx, ws)
    call(ctx, ws, "set_dag", **world.DAG)
    call(ctx, ws, "set_program", **world.PROGRAMS[0])
    programs = {**ws.get("programs"), "H1": {**ws.get("programs")["H1"], "family": "kruskal"}}
    ws.put("programs", programs, Actor.agent)
    reason = items.check_adjustment(ws).reason
    assert "ignores covariates" in reason and "logistic_regression" in reason


def test_an_estimand_contrast_must_name_released_labels(fresh):
    ctx, ws = fresh
    unknown = call(ctx, ws, "define_estimands", **world.ESTIMANDS)
    assert "call show_levels with ['RemoteWork'] first" in unknown["error"]
    call(ctx, ws, "show_levels", **world.LEVELS)
    body = copy.deepcopy(world.ESTIMANDS)
    body["estimands"][0]["exposure"]["contrast"] = ["fully in-person", "Remote"]
    wrong = call(ctx, ws, "define_estimands", **body)["error"]
    assert "'fully in-person' is not a level of RemoteWork" in wrong and "In-person" in wrong
    assert call(ctx, ws, "define_estimands", **world.ESTIMANDS)["ok"]  # "per unit" is unaffected


def test_a_two_group_family_is_refused_on_an_exposure_with_more_levels(fresh):
    ctx, ws = fresh
    estimated(ctx, ws)
    measure_of(ws, "H3", "linear_coefficient")
    three = {
        **world.PROGRAMS[2],
        "family": "linear_regression",
        "reference_level": "No",
    }
    refused = call(ctx, ws, "set_program", **three)["error"]
    assert "compares two exposure levels, but AISelect keeps 3" in refused
    assert "population filter" in refused
    kept = {**three, "population": [{"variable": "AISelect", "levels": ["Daily", "No"]}]}
    assert call(ctx, ws, "set_program", **kept)["ok"]
    few = {**world.PROGRAMS[2], "population": [{"variable": "AISelect", "levels": ["Daily", "No"]}]}
    assert "three or more exposure levels" in call(ctx, ws, "set_program", **few)["error"]


def test_a_population_filter_may_not_drop_the_reference_level(fresh):
    ctx, ws = fresh
    estimated(ctx, ws)
    measure_of(ws, "H3", "linear_coefficient")
    two = {**world.PROGRAMS[2], "family": "linear_regression"}
    dropped = {
        **two,
        "reference_level": "No",
        "population": [{"variable": "AISelect", "levels": ["Daily", "Sometimes"]}],
    }
    refused = call(ctx, ws, "set_program", **dropped)["error"]
    assert "the population filter on AISelect drops No" in refused
    kept = {**dropped, "population": [{"variable": "AISelect", "levels": ["Daily", "No"]}]}
    assert call(ctx, ws, "set_program", **kept)["ok"]


def test_binarizing_the_exposure_of_a_two_level_contrast_is_refused(fresh):
    ctx, ws = fresh
    estimated(ctx, ws)
    binarized = {
        **world.PROGRAMS[0],
        "transforms": [
            *world.PROGRAMS[0].get("transforms", []),
            {"kind": "binarize", "variables": ["RemoteWork"], "levels": ["Remote"]},
        ],
    }
    refused = call(ctx, ws, "set_program", **binarized)["error"]
    assert "binarize transform rewrites the labels of RemoteWork" in refused
    assert "population filter on RemoteWork" in refused
    assert call(ctx, ws, "set_program", **world.PROGRAMS[0])["ok"]


def test_set_decision_rule_names_the_scale_of_the_sesoi(fresh):
    ctx, ws = fresh
    estimated(ctx, ws)
    call(ctx, ws, "set_program", **world.PROGRAMS[0])
    world.decline_convention(ctx, ws, "H1")
    result = call(ctx, ws, "set_decision_rule", **world.RULES[0])
    assert result["sesoi_scale"].startswith("the SESOI is read on linear_coefficient of linear")


def test_set_program_refuses_a_family_whose_metric_is_not_the_effect_measure(fresh):
    ctx, ws = fresh
    estimated(ctx, ws)
    other = {"hypothesis_id": "H1", "family": "mean_difference", "reference_level": "In-person"}
    refused = call(ctx, ws, "set_program", **other)["error"]
    assert (
        "estimates mean_difference" in refused and "effect_measure is linear_coefficient" in refused
    )
    assert "produce linear_coefficient are linear_regression" in refused
    assert ws.get("programs") is None
    assert call(ctx, ws, "set_program", **world.PROGRAMS[0])["ok"]
    ws.put(
        "programs", {"H1": {**ws.get("programs")["H1"], "family": "mean_difference"}}, Actor.agent
    )
    assert "effect_measure is linear_coefficient" in items.check_programs(ws).reason


def test_set_decision_rule_refuses_a_sesoi_beyond_the_bounds_of_the_metric(fresh):
    ctx, ws = fresh
    estimated(ctx, ws)
    world.decline_convention(ctx, ws, "H3")
    reached = {**world.RULES[2], "sesoi": 1.0}  # eta_squared lies in (0, 1)
    refused = call(ctx, ws, "set_decision_rule", **reached)["error"]
    assert "cannot be reached on eta_squared" in refused and "strictly between" in refused
    assert call(ctx, ws, "set_decision_rule", **world.RULES[2])["ok"]
    world.decline_convention(ctx, ws, "H1")
    unbounded = {**world.RULES[0], "sesoi": 5.0}  # linear_coefficient has no bounds
    assert call(ctx, ws, "set_decision_rule", **unbounded)["ok"]


def test_run_diagnosis_returns_a_matching_diagnosis_without_computing(tmp_path):
    ctx, ws = small_world(tmp_path)
    first = call(ctx, ws, "run_diagnosis", hypothesis_ids=["H3"])
    jobs, entry = len(ctx.sent), ws.get("diagnosis")["H3"]
    again = call(ctx, ws, "run_diagnosis", hypothesis_ids=["H3"])
    assert "nothing was computed" in again["stored"]
    assert again["diagnosed"] == first["diagnosed"]
    assert len(ctx.sent) == jobs and ws.get("diagnosis")["H3"] == entry
    ws.put("decision_rules", {"H3": {**ws.get("decision_rules")["H3"], "sesoi": 0.4}}, Actor.agent)
    third = call(ctx, ws, "run_diagnosis", hypothesis_ids=["H3"])
    assert "stored" not in third and ws.get("diagnosis")["H3"]["sesoi"] == 0.4


def test_the_researcher_approves_the_estimands_in_plain_words():
    from logos_experiment_design.tools.estimands import DefineArgs, describe_estimands

    text = describe_estimands(DefineArgs.model_validate(world.ESTIMANDS))
    lines = text.splitlines()
    assert lines[0].startswith("For every hypothesis: group employed professional developers")
    assert text.count("employed professional developers") == 1
    first = lines[1]
    assert first.startswith("H1: the effect of RemoteWork (Remote compared with In-person) on ")
    assert "Reported as the adjusted difference in outcome units" in first
    assert "linear_coefficient" not in text and "{" not in text
    assert "on this scale" not in text and ";" not in first
    assert len(lines) == len(world.ESTIMANDS["estimands"]) + 1


def test_four_estimands_with_long_texts_stay_near_fifteen_hundred_characters():
    from logos_experiment_design.tools.estimands import DefineArgs, describe_estimands

    body = copy.deepcopy(world.ESTIMANDS)
    body["estimands"].append({**body["estimands"][0], "hypothesis_id": "H4"})
    for e in body["estimands"]:
        e["population"] = "employed professional developers who answered the survey in full. " * 2
        e["summary_measure"] = "adjusted difference in mean job satisfaction. " * 12
    text = describe_estimands(DefineArgs.model_validate(body))
    assert len(text) <= 1500
    assert text.count("employed professional developers") == 2
    assert all(line.endswith(".") for line in text.splitlines())


def test_the_events_line_of_an_estimand_appears_only_when_an_event_is_recorded():
    from logos_experiment_design.tools.estimands import DefineArgs, describe_estimands

    def lines(strategy):
        body = copy.deepcopy(world.ESTIMANDS)
        for e in body["estimands"]:
            e["intercurrent"] = {"strategy": strategy, "note": "none recorded"}
        return describe_estimands(DefineArgs.model_validate(body)).splitlines()

    assert all("Events after the exposure" not in x for x in lines("no_event_recorded"))
    shown = lines("while_on_treatment")
    assert "Events after the exposure: while on treatment." in shown[0]
    assert all("Events after the exposure" not in x for x in shown[1:])


def test_a_causal_estimand_needs_a_measure_an_adjusting_family_estimates(tmp_path):
    ctx, ws = world.world(tmp_path, measures={"JobSat": "ordinal"})
    assert "error" not in call(ctx, ws, "show_levels", **world.LEVELS)
    body = copy.deepcopy(world.ESTIMANDS)
    body["estimands"][0]["effect_measure"] = "mean_difference"
    error = call(ctx, ws, "define_estimands", **body)["error"]
    assert "no family that adjusts for the covariates" in error
    assert "linear_coefficient (linear_regression after a scale_mean transform)" in error
    body["estimands"][0]["effect_measure"] = "linear_coefficient"
    assert "error" not in call(ctx, ws, "define_estimands", **body)


def test_a_refused_family_names_the_transform_that_reaches_the_effect_measure(tmp_path):
    ctx, ws = world.world(tmp_path, measures={"JobSat": "ordinal"})
    estimated(ctx, ws)
    program = {
        **world.PROGRAMS[0],
        "family": "ordinal_regression",
        "fallbacks": [{"when": "not_converged", "use": "kruskal"}],
    }
    error = call(ctx, ws, "set_program", **program)["error"]
    assert '{"kind": "scale_mean", "variables": ["JobSat"], "into": "JobSat_score"}' in error


def test_variable_rows_gives_the_dictionary_row_of_any_column(fresh):
    ctx, ws = fresh
    rows = call(ctx, ws, "variable_rows", variables=["Country", "Age"])["rows"]
    assert [r["column"] for r in rows] == ["Country", "Age"]
    assert "not in the dictionary" in call(ctx, ws, "variable_rows", variables=["Nope"])["error"]


def _plain_estimands(ws, **measures):
    """Store the estimands of the world without the researcher's approval step, with the effect
    measure of a hypothesis changed where ``measures`` names it."""
    stored = {
        e["hypothesis_id"]: {k: v for k, v in e.items() if k != "hypothesis_id"}
        for e in copy.deepcopy(world.ESTIMANDS["estimands"])
    }
    for hid, measure in measures.items():
        stored[hid]["effect_measure"] = measure
    put(ws, "estimands", stored)


def _release_labels(ws, name, labels, merged=None):
    """A release of one column whose labels are ``labels``, as show_levels would log it."""
    from logos_experiment_design import releases

    answer = {
        "columns": {
            name: {
                "kind": "categorical",
                "levels": [{"label": x, "count": 50} for x in labels],
                "merged": merged,
            }
        }
    }
    releases.log_release(ws, "job-test", releases.levels_args(ws, name), answer)


def test_an_entry_for_a_hypothesis_without_a_counterpart_is_ignored_and_left_out_of_the_plan(fresh):
    from logos_experiment_design.plan import assemble

    ctx, ws = fresh
    estimated(ctx, ws)
    call(ctx, ws, "set_program", **world.PROGRAMS[0])
    assert call(ctx, ws, "set_external_validation", **world.VALIDATION[0])["ok"]
    entry = ws.get("external_validation")["H1"]
    wrong = {**entry, "column_map": {"RemoteWork": "Other"}}
    assert validation_problems(ws, "H1", wrong)
    assert "H1" in assemble(ws).external_validation
    _unpair(ws, "RemoteWork")
    assert validation_problems(ws, "H1", wrong) == []
    assert validation_problems(ws, "H1", entry) == []
    assert "H1" not in (assemble(ws).external_validation or {})


def test_the_validation_source_of_the_entry_decides_what_cannot_be_paired(fresh):
    ctx, ws = fresh
    estimated(ctx, ws)
    call(ctx, ws, "set_program", **world.PROGRAMS[0])
    sources = copy.deepcopy(ws.get("validation_sources"))
    second = copy.deepcopy(sources[0])
    second["id"] = "validation_b"
    put(ws, "validation_sources", [sources[0], second])
    _unpair(ws, "RemoteWork")  # only the first source loses the exposure
    refused = call(ctx, ws, "set_external_validation", **world.VALIDATION[0])["error"]
    assert "RemoteWork has no counterpart in validation" in refused
    body = {**world.VALIDATION[0], "source_id": "validation_b"}
    assert call(ctx, ws, "set_external_validation", **body)["ok"]
    wrong = {**ws.get("external_validation")["H1"], "column_map": {"RemoteWork": "Other"}}
    assert any("paired with RemoteWork_v2" in p for p in validation_problems(ws, "H1", wrong))


def test_the_sources_of_a_transform_that_makes_a_covariate_are_covariates(fresh):
    from logos_experiment_design.pairing import unpaired

    ctx, ws = fresh
    estimated(ctx, ws)
    row = {
        "family": "linear_regression",
        "outcome": ["JobSat"],
        "exposure": ["RemoteWork"],
        "covariates": ["WorkExp_z"],
        "population": [],
        "transforms": [{"kind": "zscore", "variables": ["WorkExp"], "into": "WorkExp_z"}],
    }
    put(ws, "programs", {"H1": row})
    _unpair(ws, "WorkExp")
    assert unpaired(ws, "H1") == ([], ["WorkExp"])


def test_a_score_of_word_labels_is_refused_and_no_family_estimates_it(tmp_path):
    ctx, ws = world.world(tmp_path, measures={"JobSat": "ordinal"})
    assert "error" not in call(ctx, ws, "show_levels", **world.LEVELS)
    assert call(ctx, ws, "define_estimands", **world.ESTIMANDS)["ok"]  # the labels are unknown
    _release_labels(ws, "JobSat", ["Low", "Medium", "High"])
    refused = call(ctx, ws, "define_estimands", **world.ESTIMANDS)["error"]
    assert "no family that adjusts for the covariates that fits the outcome" in refused
    assert "linear_coefficient" in refused and "after a scale_mean transform" not in refused
    _plain_estimands(ws)
    scored = {
        "hypothesis_id": "H1",
        "family": "linear_regression",
        "reference_level": "In-person",
        "outcome": "JobSat_score",
        "transforms": [{"kind": "scale_mean", "variables": ["JobSat"], "into": "JobSat_score"}],
    }
    found = call(ctx, ws, "set_program", **scored)["error"]
    assert "JobSat has word labels (Low, Medium, High)" in found
    assert "ordinal_regression" in found and "log_odds_ratio" in found


def test_numeric_labels_and_a_merged_group_may_be_scored(tmp_path):
    ctx, ws = world.world(tmp_path, measures={"JobSat": "ordinal"})
    assert "error" not in call(ctx, ws, "show_levels", **world.LEVELS)
    _release_labels(ws, "JobSat", ["1", "2", "3"], merged={"levels": 2, "count": 9})
    _plain_estimands(ws)
    scored = {
        "hypothesis_id": "H1",
        "family": "linear_regression",
        "reference_level": "In-person",
        "outcome": "JobSat_score",
        "transforms": [{"kind": "scale_mean", "variables": ["JobSat"], "into": "JobSat_score"}],
    }
    assert call(ctx, ws, "set_program", **scored)["ok"]


def test_the_scoring_hint_is_given_only_for_an_ordinal_outcome(tmp_path):
    ctx, ws = world.world(tmp_path, measures={"JobSat": "nominal"})
    assert "error" not in call(ctx, ws, "show_levels", **world.LEVELS)
    _plain_estimands(ws)
    other = {"hypothesis_id": "H1", "family": "linear_regression", "reference_level": "In-person"}
    refused = call(ctx, ws, "set_program", **other)["error"]
    assert "does not fit the measurement level" in refused and "scale_mean" not in refused


def test_a_categorical_exposure_needs_the_reference_level_the_estimand_names(fresh):
    ctx, ws = fresh
    estimated(ctx, ws)
    body = {k: v for k, v in world.PROGRAMS[0].items() if k != "reference_level"}
    refused = call(ctx, ws, "set_program", **body)["error"]
    assert "needs reference_level" in refused and "'In-person'" in refused
    assert call(ctx, ws, "set_program", **world.PROGRAMS[0])["ok"]


def test_logistic_regression_and_fisher_exact_need_an_event_level(fresh):
    from logos_experiment_design import programs, releases

    ctx, ws = fresh
    estimated(ctx, ws)
    put(ws, "families", {**ws.get("families"), "H1": ["logistic_regression", "fisher_exact"]})
    _plain_estimands(ws, H1="log_odds_ratio")
    fallback = [{"when": "not_converged", "use": "fisher_exact"}]
    row = programs.build(
        ws,
        "H1",
        {"family": "logistic_regression", "reference_level": "In-person", "fallbacks": fallback},
    )
    found = " ".join(programs.problems(ws, "H1", row))
    assert "logistic_regression needs event_level" in found and "set event_level" in found
    row["family"], row["fallbacks"] = "fisher_exact", []  # a fallback names another family
    assert "fisher_exact needs event_level" in " ".join(programs.problems(ws, "H1", row))
    row["event_level"] = "Yes"
    assert not any("event_level" in p for p in programs.problems(ws, "H1", row))
    row["transforms"] = [{"kind": "binarize", "variables": ["JobSat"], "levels": ["9", "10"]}]
    said = " ".join(programs.problems(ws, "H1", row))
    assert "event_level must be \"1\", not 'Yes'" in said
    row["event_level"] = "1"
    assert programs.problems(ws, "H1", row) == []
    assert releases.level_problems(ws, "H1", row) == []  # "1" is no label of JobSat itself


def test_the_contrast_of_an_estimand_has_the_kind_its_exposure_needs(fresh):
    from logos_experiment_design.tools.estimands import estimand_problems

    ctx, ws = fresh
    assert "error" not in call(ctx, ws, "show_levels", **world.LEVELS)
    h3 = copy.deepcopy(world.ESTIMANDS["estimands"][2])
    del h3["hypothesis_id"]
    h3["exposure"]["contrast"] = "per unit"
    found = estimand_problems(ws, "H3", h3)
    assert any(
        "AISelect is categorical" in p and "pair of two different levels" in p for p in found
    )
    h3["exposure"] = {"variable": "WorkExp", "contrast": ["a", "b"]}
    found = estimand_problems(ws, "H3", h3)
    assert any("WorkExp is a numeric scale" in p and "'per unit'" in p for p in found)


def test_a_fork_may_not_keep_an_exposure_level_the_main_program_drops(fresh):
    ctx, ws = fresh
    estimated(ctx, ws)
    main = {
        **world.PROGRAMS[0],
        "population": [{"variable": "RemoteWork", "levels": ["In-person", "Remote"]}],
    }
    assert call(ctx, ws, "set_program", **main)["ok"]
    wider = {"family": "mean_difference", "covariates": [], "population": []}
    fork = {**world.ROBUSTNESS[0]["forks"][0], "program": wider}
    robustness = {**world.ROBUSTNESS[0], "forks": [fork]}
    refused = call(ctx, ws, "set_robustness", **robustness)["error"]
    assert "cannot widen" in refused and "main program's population" in refused
    same = {**fork, "program": {**wider, "population": main["population"]}}
    assert call(ctx, ws, "set_robustness", **{**robustness, "forks": [same]})["ok"]


def test_a_recoding_of_the_exposure_into_a_new_column_does_not_hide_its_level_count(fresh):
    from logos_experiment_design import releases

    ctx, ws = fresh
    estimated(ctx, ws)
    collapse = {"kind": "collapse", "variables": ["AISelect"], "levels": ["Daily", "Sometimes"]}
    program = {
        "family": "linear_regression",
        "exposure": ["AISelect"],
        "outcome": ["JobSat"],
        "population": [],
        "transforms": [{**collapse, "into": "AISelect_2"}],
    }
    assert "AISelect keeps 3" in " ".join(releases.exposure_level_problems(ws, "H3", program))
    in_place = {**program, "transforms": [collapse]}
    assert releases.exposure_level_problems(ws, "H3", in_place) == []


def test_only_a_numeric_scale_exposure_skips_the_level_count(tmp_path):
    from logos_experiment_design import releases

    program = {
        "family": "linear_regression",
        "exposure": ["WorkExp"],
        "outcome": ["JobSat"],
        "population": [],
        "transforms": [],
    }
    _, scale = world.world(tmp_path)
    assert releases.exposure_level_problems(scale, "H1", program) == []
    (tmp_path / "rated").mkdir()
    _, rated = world.world(tmp_path / "rated", measures={"WorkExp": "ordinal"})
    assert "call show_levels with ['WorkExp'] first" in " ".join(
        releases.exposure_level_problems(rated, "H1", program)
    )


def test_the_prompt_lists_the_families_by_the_number_of_exposure_levels_they_compare():
    from logos_experiment_design.engine import SYSTEM_PROMPT
    from logos_experiment_design.families import MANY_LEVEL_EXPOSURE, TWO_LEVEL_EXPOSURE

    text = " ".join(SYSTEM_PROMPT.split())
    two = "Mean difference, rank difference, linear, logistic and ordinal regression, two"
    assert two in text and "proportion and Fisher exact compare exactly two exposure levels" in text
    assert {f.value for f in TWO_LEVEL_EXPOSURE} == {
        "mean_difference",
        "rank_difference",
        "linear_regression",
        "logistic_regression",
        "ordinal_regression",
        "two_proportion",
        "fisher_exact",
    }
    assert {f.value for f in MANY_LEVEL_EXPOSURE} == {"anova", "kruskal"}
    assert "anova and kruskal need three or more" in text


def test_set_decision_rule_refuses_a_sign_on_a_metric_that_is_never_negative(fresh):
    ctx, ws = fresh
    estimated(ctx, ws)
    world.decline_convention(ctx, ws, "H3")
    for direction in ("> 0", "< 0"):
        refused = call(ctx, ws, "set_decision_rule", **{**world.RULES[2], "direction": direction})
        assert "never negative" in refused["error"] and "eta_squared" in refused["error"]
    assert call(ctx, ws, "set_decision_rule", **world.RULES[2])["ok"]  # != 0 stays allowed


def test_a_decision_rule_has_no_margin_on_a_likelihood_ratio(fresh, monkeypatch):
    from logos_experiment_design.tools import decision

    _, ws = fresh
    monkeypatch.setattr(decision, "_metric", lambda _ws, _hid: "likelihood_ratio")
    found = decision.rule_problems(ws, "H3", {**world.RULES[2], "sesoi": 3.0})
    assert any("likelihood_ratio" in p and "no interval" in p for p in found)
