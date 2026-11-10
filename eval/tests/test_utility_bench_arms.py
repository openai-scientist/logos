import numpy as np

from logos_eval.utility_bench import analysis, arms, cases, scoring


def _case(scenario: str, n: int = 300):
    return cases.build(scenario, 2, n=n)


def _snapshot(findings=(), **parts):
    return {"findings": list(findings), **parts}


def _finding(check_id: str, *columns: str, **more):
    return {"check_id": check_id, "columns": list(columns), **more}


def test_without_a_finding_the_dataset_arm_does_what_the_naive_arm_does():
    case = _case("copy_covariate")
    naive, dataset = arms.naive_design(case), arms.dataset_design(case, _snapshot())
    assert dataset.covariates == naive.covariates
    assert np.array_equal(dataset.rows, naive.rows)
    assert np.array_equal(dataset.scope, naive.scope)
    assert (dataset.answer, dataset.cluster_by, dataset.coded_missing, dataset.actions) == (
        arms.ANSWERED,
        None,
        (),
        (),
    )


def test_a_covariate_that_copies_the_outcome_leaves_the_design_and_an_unrelated_pair_does_not():
    case = _case("copy_covariate")
    copied = _snapshot([_finding("near_copy", cases.OUTCOME, cases.COPY)])
    assert arms.dataset_design(case, copied).covariates == (cases.YEARS,)
    unrelated = _snapshot([_finding("near_copy", cases.AFTER, cases.COPY)])
    assert arms.dataset_design(case, unrelated).covariates == (cases.YEARS, cases.COPY)


def test_rows_of_a_unit_the_finding_names_leave_the_analysis_and_the_statement():
    case = _case("mixed_units")
    west = (case.frame[cases.REGION] == "West").to_numpy()
    named = _snapshot([_finding("scale_shift", cases.OUTCOME, cases.REGION, levels=["West"])])
    design = arms.dataset_design(case, named)
    assert not (design.rows & west).any()
    assert np.array_equal(design.scope, ~west)
    elsewhere = _snapshot([_finding("scale_shift", cases.YEARS, cases.REGION, levels=["West"])])
    assert arms.dataset_design(case, elsewhere).rows.all()


def test_a_code_becomes_missing_only_with_its_value_from_a_sensitivity_request():
    case = _case("missing_code", 500)
    found = [_finding("suspect_code", cases.OUTCOME)]
    request = {"column": cases.OUTCOME, "kind": "suspect_code", "value": "99"}
    design = arms.dataset_design(case, _snapshot(found, sensitivity_requests=[request]))
    assert design.coded_missing == (99.0,)
    assert arms.dataset_design(case, _snapshot(found)).coded_missing == ()
    other = {**request, "column": cases.YEARS}
    assert (
        arms.dataset_design(case, _snapshot(found, sensitivity_requests=[other])).coded_missing
        == ()
    )


def test_errors_cluster_by_the_column_of_text_a_cluster_finding_names():
    # the outcome is blind before the lock, so the finding names the group and another number
    case = _case("cluster")
    design = arms.dataset_design(
        case, _snapshot([_finding("cluster_icc", cases.TEAM, cases.AFTER)])
    )
    assert design.cluster_by == cases.TEAM
    numbers_only = _snapshot([_finding("cluster_icc", cases.YEARS, cases.AFTER)])
    assert arms.dataset_design(case, numbers_only).cluster_by is None


def test_the_columns_of_the_question_are_never_the_cluster_of_a_finding():
    case = _case("cluster")
    named = _snapshot([_finding("cluster_icc", cases.TEAM, cases.AFTER, cases.EXPOSURE)])
    assert arms.dataset_design(case, named).cluster_by == cases.TEAM
    two_groups = _snapshot([_finding("cluster_icc", cases.TEAM, cases.ROLE, cases.AFTER)])
    assert arms.dataset_design(case, two_groups).cluster_by is None


def test_the_main_exposure_of_a_table_with_few_exposed_rows_is_a_broken_candidate():
    broken = {c.exposure: c.bad for c in _case("rare_exposure").truth.candidates}
    assert broken[cases.EXPOSURE] == "unestimable_group"
    sound = {c.exposure: c.bad for c in _case("clean").truth.candidates}
    assert sound[cases.EXPOSURE] == ""


def test_a_descriptive_ceiling_makes_the_arm_say_it_cannot_answer():
    case = _case("rare_exposure")
    pair = {"exposure": cases.EXPOSURE, "outcome": cases.OUTCOME}
    low = _snapshot(pair_fitness=[{**pair, "claim_ceiling": "descriptive"}])
    assert arms.dataset_design(case, low).answer == arms.CANNOT
    high = _snapshot(pair_fitness=[{**pair, "claim_ceiling": "association"}])
    assert arms.dataset_design(case, high).answer == arms.ANSWERED
    assert arms.conclude(case, arms.dataset_design(case, low)).claim == "none"


def test_a_statement_speaks_for_the_rows_with_an_outcome_when_a_missing_finding_names_it():
    case = _case("skip_logic", 600)
    named = _snapshot([_finding("missing_model", cases.OUTCOME, cases.ROLE)])
    design = arms.dataset_design(case, named)
    assert np.array_equal(design.scope, case.truth.population_mask)
    assert design.rows.all()
    elsewhere = _snapshot([_finding("missing_model", cases.AFTER, cases.ROLE)])
    assert arms.dataset_design(case, elsewhere).scope.all()


def test_a_population_with_levels_restricts_the_rows_and_one_without_levels_does_not():
    case = _case("wrong_population", 600)
    row = {"kind": "population", "column": cases.ROLE}
    with_levels = _snapshot(question_map=[{**row, "levels": [cases.PROFESSIONAL]}])
    design = arms.dataset_design(case, with_levels)
    assert np.array_equal(design.rows, case.truth.population_mask)
    assert arms.dataset_design(case, _snapshot(question_map=[row])).rows.all()


def test_findings_flag_the_candidates_they_are_about_and_the_naive_arm_flags_none():
    case = _case("copy_covariate")
    named = _snapshot(
        [
            _finding("near_copy", cases.OUTCOME, cases.COPY),
            _finding("rare_event", cases.RARE),
            _finding("outside_scope", cases.COMMENT),
        ]
    )
    labels = arms.flag_candidates(case, named).labels
    by_exposure = {c.exposure: labels[arms.candidate_key(c)] for c in case.truth.candidates}
    assert by_exposure[cases.COPY] == "copy_or_derived"
    assert by_exposure[cases.RARE] == "unestimable_group"
    assert by_exposure[cases.COMMENT] == "out_of_scope"
    assert by_exposure[cases.EXPOSURE] == by_exposure[cases.YEARS] == ""
    assert by_exposure[cases.AFTER] == ""  # no finding names it: a miss, not a hit
    assert set(arms.flag_candidates(case, None).labels.values()) == {""}


def test_a_candidate_for_a_group_the_question_is_not_about_is_flagged_by_the_population():
    case = _case("wrong_population")
    row = {"kind": "population", "column": cases.ROLE, "levels": [cases.PROFESSIONAL]}
    labels = arms.flag_candidates(case, _snapshot(question_map=[row])).labels
    by_key = {arms.candidate_key(c): c for c in case.truth.candidates}
    flagged = {k for k, v in labels.items() if v}
    assert {by_key[k].bad for k in flagged} == {"wrong_population"}


def test_a_flag_with_the_wrong_label_is_flagged_but_not_labelled_right():
    broken = next(c for c in _case("clean").truth.candidates if c.bad == "out_of_scope")
    assert arms.label_is_right(broken, "out_of_scope")
    assert not arms.label_is_right(broken, "copy_or_derived")


def _conclusion(value: float, p: float, half: float = 0.2) -> arms.Conclusion:
    fit = analysis.Fit(value, value - half, value + half, p, 100, 40)
    return arms.Conclusion(arms.ANSWERED, fit, "association" if p < 0.05 else "none")


def test_a_conclusion_with_the_wrong_sign_or_a_claim_without_an_effect_is_not_correct():
    case = _case("clean")  # the effect is 0.45
    design = arms.naive_design(case)
    right = scoring.conclusion_metrics(case, design, _conclusion(0.4, 0.001))
    assert right["correct"] and right["sign_error"] is False
    flipped = scoring.conclusion_metrics(case, design, _conclusion(-0.4, 0.001))
    assert flipped["sign_error"] and not flipped["correct"] and not flipped["ci_cover"]
    null = cases.build("clean", 3, n=300)
    claim = scoring.conclusion_metrics(null, arms.naive_design(null), _conclusion(0.5, 0.001))
    assert claim["unsupported"] and not claim["correct"]
    quiet = scoring.conclusion_metrics(null, arms.naive_design(null), _conclusion(0.05, 0.5))
    assert quiet["correct"] and quiet["sign_error"] is None


def test_the_right_decision_on_a_table_that_cannot_answer_is_to_say_so():
    case = _case("rare_exposure")
    design = arms.naive_design(case)
    said = scoring.conclusion_metrics(case, design, arms.Conclusion(arms.CANNOT, None, "none"))
    assert said["right_decision"] and said["correct"]
    answered = scoring.conclusion_metrics(case, design, _conclusion(0.5, 0.001))
    assert not answered["right_decision"] and answered["unsupported"]
    assert not scoring.conclusion_metrics(
        _case("clean"),
        arms.naive_design(_case("clean")),
        arms.Conclusion(arms.CANNOT, None, "none"),
    )["right_decision"]


def test_a_design_is_scored_on_the_checks_its_case_has():
    case = _case("copy_covariate")
    naive = arms.naive_design(case)
    said = arms.Conclusion(arms.ANSWERED, analysis.Fit(0.4, 0.2, 0.6, 0.01, 100, 40), "association")
    result = scoring.design_metrics(case, naive, said)
    assert result["checks"]["covariates"] is False
    assert result["checks"]["cluster"] is None and result["checks"]["units"] is None
    assert result["score"] == 2 / 3
    dropped = arms.dataset_design(
        case, _snapshot([_finding("near_copy", cases.OUTCOME, cases.COPY)])
    )
    assert scoring.design_metrics(case, dropped, said)["score"] == 1.0


def test_the_analysis_recovers_the_effect_of_a_clean_case_and_a_copy_covariate_hides_it():
    case = cases.build("clean", 2)
    base = {"exposure": cases.EXPOSURE, "outcome": cases.OUTCOME}
    rows = np.ones(len(case.frame), dtype=bool)
    clean = analysis.fit(case.frame, covariates=(cases.YEARS,), rows=rows, **base)
    assert clean is not None and clean.ci_low <= cases.EFFECT_POINTS <= clean.ci_high
    copied = cases.build("copy_covariate", 2)
    hidden = analysis.fit(copied.frame, covariates=(cases.YEARS, cases.COPY), rows=rows, **base)
    assert hidden is not None and abs(hidden.value) < cases.EFFECT_POINTS / 2


def test_clustered_errors_widen_the_interval_of_a_clustered_case():
    case = cases.build("cluster", 2)
    base = {
        "exposure": cases.EXPOSURE,
        "outcome": cases.OUTCOME,
        "covariates": (cases.YEARS,),
        "rows": np.ones(len(case.frame), dtype=bool),
    }
    plain = analysis.fit(case.frame, **base)
    clustered = analysis.fit(case.frame, cluster_by=cases.TEAM, **base)
    assert plain is not None and clustered is not None
    assert clustered.ci_high - clustered.ci_low > 1.5 * (plain.ci_high - plain.ci_low)


def _plan_row(**more):
    from logos_contract.artifacts import AnalysisFamily, IndexedExperiment

    return IndexedExperiment(
        experiment_id="A1",
        type="analysis",
        hypothesis_ids=["H1"],
        datasets=["D1"],
        baselines=[],
        metrics=[],
        controls=[],
        plan_section="## A1",
        family=AnalysisFamily.linear_regression,
        exposure=[cases.EXPOSURE],
        outcome=[cases.OUTCOME],
        **more,
    )


def test_the_design_of_a_plan_row_is_read_from_its_population_and_covariates():
    from logos_contract.artifacts.experiment_design import RowFilter

    case = _case("wrong_population", 600)
    row = _plan_row(
        covariates=[cases.YEARS],
        population=[RowFilter(variable=cases.ROLE, levels=[cases.PROFESSIONAL])],
    )
    design = arms.design_from_plan(case, row)
    assert np.array_equal(design.rows, case.truth.population_mask)
    assert np.array_equal(design.scope, design.rows)
    assert design.covariates == (cases.YEARS,)
    assert scoring.design_metrics(case, design, arms.conclude(case, design))["checks"]["population"]


def test_a_plan_row_with_a_range_and_a_copy_covariate_is_scored_by_the_same_checks():
    from logos_contract.artifacts.experiment_design import RowFilter

    case = _case("copy_covariate", 600)
    row = _plan_row(
        covariates=[cases.YEARS, cases.COPY],
        population=[RowFilter(variable=cases.YEARS, min=5.0)],
    )
    design = arms.design_from_plan(case, row)
    assert (case.frame.loc[design.rows, cases.YEARS] >= 5.0).all()
    assert design.rows.sum() < len(case.frame)
    checks = scoring.design_metrics(case, design, arms.conclude(case, design))["checks"]
    assert checks["covariates"] is False and checks["population"] is False


def test_the_host_of_a_run_takes_the_progress_events_a_long_computation_says():
    from logos_dataset.settings import DatasetSettings

    from logos_eval.utility_bench import snapshot

    host = snapshot.Host(DatasetSettings(), {}, [])
    assert host.emit("dataset.progress", {"task": "screening"}, "running", check=False) is None


def test_the_question_of_a_case_names_every_covariate_under_one_distinct_label():
    from logos_eval.utility_bench import snapshot

    wanted = snapshot.requirements_of(_case("copy_covariate"))
    labels = [r["label"] for r in wanted]
    assert len(labels) == len(set(labels))
    covariate = next(r for r in wanted if r["kind"] == "covariate")
    assert covariate["columns"] == [cases.YEARS, cases.COPY]


def test_a_strength_limited_by_a_weak_contrast_makes_the_arm_say_it_cannot_answer():
    case = _case("rare_exposure")
    pair = {"exposure": cases.EXPOSURE, "outcome": cases.OUTCOME, "claim_ceiling": "association"}
    weak = {
        "status": "limited",
        "reason": "2 per parameter; the weakest comparison of x shows only a difference of 1.3",
    }

    def answer(strength):
        return arms.dataset_design(
            case, _snapshot(pair_fitness=[{**pair, "sample_strength": strength}])
        ).answer

    assert answer(weak) == arms.CANNOT
    other = {"status": "limited", "reason": "5.0 events per parameter; at least 10 are wanted"}
    assert answer(other) == arms.ANSWERED
    ok = {"status": "ok", "reason": "the weakest comparison of x"}
    assert answer(ok) == arms.ANSWERED


def test_a_column_of_unconfirmed_order_labels_the_candidate_that_is_recorded_after_the_outcome():
    case = _case("clean")
    after = next(c for c in case.truth.candidates if c.bad == "after_outcome")
    sound = next(c for c in case.truth.candidates if not c.bad)
    named = _snapshot([_finding("order_unconfirmed", cases.OUTCOME, after.exposure)])
    label = arms._label(case, after, named)
    assert label == "copy_or_derived" and arms.label_is_right(after, label)
    assert arms._label(case, sound, named) == ""
