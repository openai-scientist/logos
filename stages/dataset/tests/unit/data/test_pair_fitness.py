"""The fitness of a pair: each dimension and each level of the ceiling, on hand-built facts."""

from __future__ import annotations

from dataclasses import replace

import pytest
from logos_contract.handoff_dataset import Finding

from logos_dataset.data.pair_fitness import PairFacts, pair_fitness, pairs_of
from logos_dataset.settings import DatasetSettings

LIMITS = DatasetSettings()


def _scale(n_valid: int = 1000, distinct: int = 50) -> dict:
    return {
        "type": "numeric",
        "measure": "scale",
        "summary": {"n_valid": n_valid, "n_distinct": distinct},
    }


def _levels(measure: str, **counts: int) -> dict:
    return {
        "type": "string",
        "measure": measure,
        "values": [{"value": k, "count": v or None} for k, v in counts.items()],
        "summary": {"n_valid": sum(counts.values()), "n_distinct": len(counts)},
    }


def _map(*extra: tuple[str, str, str]) -> list[dict]:
    rows = [("exposure", "x", "exact"), ("outcome", "y", "exact"), ("covariate", "z", "exact")]
    return [
        {"kind": k, "column": c, "coverage": v, "coverage_by": "researcher"}
        for k, c, v in [*rows, *extra]
    ]


def _map_with(column: str, coverage: str, by: str | None) -> list[dict]:
    """The map of the pair with ``column`` covered as ``coverage`` on the word of ``by``."""
    changed = {"coverage": coverage, "coverage_by": by}
    return [{**r, **changed} if r["column"] == column else r for r in _map()]


def _finding(check_id: str, *columns: str) -> Finding:
    return Finding(
        id=f"{check_id}:{'+'.join(columns)}",
        check_id=check_id,
        category="plausibility",
        columns=list(columns),
    )


def _counted(variables: dict) -> dict:
    """The rows per level a table operation answers for the columns that list levels."""
    return {
        name: [entry["count"] for entry in variable["values"]]
        for name, variable in variables.items()
        if variable.get("values")
    }


def _facts(**changes) -> PairFacts:
    """A pair with nothing wrong: the base every test changes in one place."""
    changes.setdefault("variables", {"x": _scale(), "y": _scale(), "z": _scale()})
    changes.setdefault("level_counts", _counted(changes["variables"]))
    base = PairFacts(
        question_map=_map(),
        variables=changes["variables"],
        complete={("x", "y"): 1000},
        level_counts=changes["level_counts"],
        n_rows=1000,
        confirmation_share=1.0,
        findings=[],
        attributes={
            "design": "cross_section",
            "sampling": "census",
            "represents": "yes",
            "confirmed": True,
        },
        repeated=[],
        time_columns=[],
        analysis_unit=None,
        skipped_checks=[],
    )
    return replace(base, **changes)


@pytest.mark.parametrize(
    ("check_id", "dimension", "columns"),
    [
        ("positivity", "positivity", ["x", "z"]),
        ("positivity", "positivity", []),
        ("cluster_icc", "cluster", ["x"]),
        ("cluster_icc", "cluster", []),
    ],
    ids=["positivity_on_pair", "positivity_whole", "icc_on_exposure", "icc_whole"],
)
def test_a_skipped_check_leaves_its_dimension_unknown_on_the_same_data(
    check_id, dimension, columns
):
    ran = _one(_facts())
    assert getattr(ran, dimension).status == "ok" and ran.claim_ceiling == "association"
    skipped = [{"check_id": check_id, "columns": columns, "reason": "too_few_rows"}]
    pair = _one(_facts(skipped_checks=skipped))
    assert getattr(pair, dimension).status == "unknown"
    assert "too_few_rows" in getattr(pair, dimension).reason
    assert pair.claim_ceiling == "association"


@pytest.mark.parametrize("dimension", ["positivity", "cluster"])
def test_a_screening_that_has_not_run_gives_no_ok(dimension):
    pair = _one(_facts(skipped_checks=None))
    assert getattr(pair, dimension).status == "unknown"
    assert "has not run" in getattr(pair, dimension).reason
    assert pair.claim_ceiling == "association"


@pytest.mark.parametrize(
    ("check_id", "dimension", "columns", "reason"),
    [
        ("floor_ceiling", "measurement", ["y"], "check_failed"),
        ("floor_ceiling", "measurement", [], "check_failed"),
        ("shapes", "measurement", [], "check_failed"),
        ("leakage", "measurement", ["y", "x"], "many_levels"),
        ("value_completeness", "missing", ["x"], "check_failed"),
        ("missing_model", "missing", ["x", "z"], "too_few_rows"),
        ("little_mcar", "missing", ["x", "y"], "not_estimable"),
        ("little_mcar", "missing", [], "check_failed"),
    ],
    ids=lambda v: v if isinstance(v, str) else "-".join(v) or "whole",
)
def test_a_skipped_check_leaves_every_dimension_that_reads_it_unknown(
    check_id, dimension, columns, reason
):
    ran = _one(_facts())
    assert getattr(ran, dimension).status == "ok" and ran.claim_ceiling == "association"
    skipped = [{"check_id": check_id, "columns": columns, "reason": reason}]
    pair = _one(_facts(skipped_checks=skipped))
    assert getattr(pair, dimension).status == "unknown"
    assert reason in getattr(pair, dimension).reason and check_id in getattr(pair, dimension).reason
    assert pair.claim_ceiling == "association"


def test_a_column_the_leakage_check_could_not_read_leaves_other_pairs_of_its_outcome_judged():
    other = [{"check_id": "leakage", "columns": ["y", "comments"], "reason": "many_levels"}]
    assert _one(_facts(skipped_checks=other)).measurement.status == "ok"
    near = [{"check_id": "near_copy", "columns": ["x"], "reason": "too_few_rows"}]
    assert _one(_facts(skipped_checks=near)).measurement.status == "unknown"  # one column is enough


def test_a_predictor_past_the_limit_of_the_missing_model_leaves_the_column_judged():
    past = [{"check_id": "missing_model", "columns": ["x"], "reason": "too_many_columns"}]
    assert _one(_facts(skipped_checks=past)).missing.status == "ok"
    thin = [{"check_id": "missing_model", "columns": ["x"], "reason": "too_few_rows"}]
    assert _one(_facts(skipped_checks=thin)).missing.status == "unknown"  # positive control


def test_a_column_little_cannot_read_is_still_judged_by_the_model_of_its_empty_cells():
    unread = [{"check_id": "little_mcar", "columns": ["x"], "reason": "not_read"}]
    assert _one(_facts(skipped_checks=unread)).missing.status == "ok"
    both = [*unread, {"check_id": "missing_model", "columns": ["x"], "reason": "too_few_rows"}]
    assert _one(_facts(skipped_checks=both)).missing.status == "unknown"  # positive control


@pytest.mark.parametrize("anomaly", ["near_copy", "scale_shift", "unit_break"])
def test_a_measurement_anomaly_nobody_could_check_leaves_measurement_unknown(anomaly):
    assert _one(_facts()).measurement.status == "ok"  # positive control: without the entry
    skipped = [{"check_id": anomaly, "columns": [], "reason": "withheld by the firewall"}]
    measurement = _one(_facts(skipped_checks=skipped)).measurement
    assert measurement.status == "unknown"
    assert anomaly in measurement.reason and "withheld by the firewall" in measurement.reason


@pytest.mark.parametrize("dimension", ["measurement", "missing"])
def test_a_screening_that_has_not_run_leaves_measurement_and_missing_unknown(dimension):
    pair = _one(_facts(skipped_checks=None))
    assert getattr(pair, dimension).status == "unknown"
    assert "has not run" in getattr(pair, dimension).reason
    assert pair.claim_ceiling == "association"


@pytest.mark.parametrize(
    "dimension", ["measurement", "missing", "positivity", "cluster"], ids=lambda d: d
)
def test_an_entry_of_the_whole_screening_leaves_every_dimension_that_reads_it_unknown(dimension):
    repeated = {"repeated": [{"column": "id", "n_units": 400}], "analysis_unit": "id"}
    assert getattr(_one(_facts(**repeated)), dimension).status == "ok"  # positive control
    skipped = [{"check_id": "screening", "columns": [], "reason": "check_failed"}]
    pair = _one(_facts(**repeated, skipped_checks=skipped))
    assert getattr(pair, dimension).status == "unknown"
    assert "screening" in getattr(pair, dimension).reason
    assert pair.claim_ceiling == "association"
    # the dimensions that read no screening check keep their status
    for other in ("sample_strength", "generalisation"):
        assert getattr(pair, other).status == "ok", other


def test_a_skipped_measurement_or_missing_check_does_not_hide_what_was_measured():
    found = [_finding("floor_ceiling", "y"), _finding("missing_model", "y", "z")]
    skipped = [
        {"check_id": "floor_ceiling", "columns": ["x"], "reason": "check_failed"},
        {"check_id": "missing_model", "columns": ["y"], "reason": "too_few_rows"},
    ]
    pair = _one(_facts(skipped_checks=skipped, findings=found))
    assert pair.measurement.status == "limited" and pair.missing.status == "limited"


def test_a_check_with_nothing_to_judge_leaves_missing_ok():
    for reason in ("no_missing_pattern",):
        skipped = [{"check_id": "little_mcar", "columns": ["x", "y"], "reason": reason}]
        assert _one(_facts(skipped_checks=skipped)).missing.status == "ok"


def test_a_check_skipped_on_other_columns_or_another_check_skipped_leaves_the_pair_ok():
    skipped = [
        {"check_id": "positivity", "columns": ["other"], "reason": "too_few_rows"},
        {"check_id": "floor_ceiling", "columns": ["other"], "reason": "check_failed"},
        {"check_id": "missing_model", "columns": ["other"], "reason": "too_few_rows"},
        {"check_id": "drift", "columns": ["x"], "reason": "check_failed"},
    ]
    pair = _one(_facts(skipped_checks=skipped))
    assert pair.positivity.status == "ok" and pair.claim_ceiling == "association"
    assert pair.measurement.status == "ok" and pair.missing.status == "ok"


def test_a_positivity_skip_on_the_outcome_of_the_pair_leaves_its_exposure_judged():
    skipped = [{"check_id": "positivity", "columns": ["y"], "reason": "not_measured"}]
    assert _one(_facts(skipped_checks=skipped)).positivity.status == "ok"
    on_exposure = [{"check_id": "positivity", "columns": ["x"], "reason": "not_measured"}]
    assert _one(_facts(skipped_checks=on_exposure)).positivity.status == "unknown"


def test_a_skipped_check_does_not_hide_what_was_measured():
    skipped = [{"check_id": "positivity", "columns": ["x"], "reason": "too_few_rows"}]
    found = [_finding("positivity", "x", "z")]
    assert _one(_facts(skipped_checks=skipped, findings=found)).positivity.status == "limited"


def test_a_clustered_analysis_is_not_ok_when_the_cluster_check_did_not_run():
    repeated = {"repeated": [{"column": "id", "n_units": 400}], "analysis_unit": "id"}
    assert _one(_facts(**repeated)).cluster.status == "ok"
    pair = _one(_facts(**repeated, skipped_checks=None))
    assert pair.cluster.status == "unknown" and pair.claim_ceiling == "association"


def _one(facts: PairFacts, limits: DatasetSettings = LIMITS):
    found = pair_fitness(facts, limits)
    assert len(found) == 1
    return found[0]


def test_a_pair_with_nothing_wrong_is_an_association_and_its_time_order_stays_unknown():
    pair = _one(_facts())
    assert pair.claim_ceiling == "association"
    assert pair.timing.status == "unknown" and "after there are hypotheses" in pair.timing.reason
    for dimension in ("measurement", "sample_strength", "missing", "positivity"):
        assert getattr(pair, dimension).status == "ok", dimension
    assert pair.cluster.status == "ok" and pair.generalisation.status == "ok"


@pytest.mark.parametrize(
    ("changes", "dimension"),
    [
        ({"findings": [_finding("floor_ceiling", "y")]}, "measurement"),
        ({"question_map": _map(("exposure", "x", "proxy"))}, "measurement"),
        ({"findings": [_finding("leakage", "y", "x")]}, "measurement"),
        ({"complete": {("x", "y"): 790}}, "missing"),
        ({"findings": [_finding("missing_model", "x", "z")]}, "missing"),
        ({"findings": [_finding("positivity", "x", "z")]}, "positivity"),
        ({"findings": [_finding("cluster_icc", "site", "x")]}, "cluster"),
        ({"repeated": [{"column": "id", "n_units": 400}]}, "cluster"),
    ],
    ids=[
        "floor_ceiling",
        "proxy",
        "leakage",
        "lost_rows",
        "predicted_missing",
        "positivity",
        "icc",
        "repeat_too_few_units",
    ],
)
def test_one_limited_dimension_is_stated_and_the_pair_stays_an_association(changes, dimension):
    assert getattr(_one(_facts()), dimension).status == "ok"  # positive control
    pair = _one(_facts(**changes))
    assert getattr(pair, dimension).status == "limited", getattr(pair, dimension)
    assert pair.claim_ceiling == "association"


def test_a_finding_of_a_rule_only_a_model_wrote_moves_no_dimension():
    pair = _one(_facts(findings=[_finding("range:y", "y"), _finding("levels:x", "x")]))
    assert pair.measurement.status == "ok" and pair.claim_ceiling == "association"


def test_a_finding_about_another_column_or_about_one_side_of_a_relation_does_not_touch_the_pair():
    findings = [_finding("floor_ceiling", "z"), _finding("near_copy", "x", "z")]
    assert _one(_facts(findings=findings)).measurement.status == "ok"
    assert _one(_facts(findings=[_finding("near_copy", "x", "y")])).measurement.status == "limited"


def test_rows_per_parameter_in_the_confirming_part_decide_the_strength_of_a_number():
    # 1000 complete rows, 2 parameters: 500 per parameter on the whole table
    assert _one(_facts()).sample_strength.status == "ok"
    thin = _facts(complete={("x", "y"): 30}, n_rows=30, variables=_vars(y=_scale(30)))
    assert _one(thin).sample_strength.status == "ok"  # 15 per parameter
    half = replace(thin, confirmation_share=0.5)  # 7.5 per parameter
    pair = _one(half)
    assert pair.sample_strength.status == "limited" and pair.claim_ceiling == "association"


def _vars(**changes) -> dict:
    return {"x": _scale(), "y": _scale(), "z": _scale(), **changes}


def test_a_two_level_outcome_counts_the_rarer_class_as_its_events():
    enough = _facts(variables=_vars(y=_levels("nominal", no=900, yes=100)))
    assert _one(enough).sample_strength.status == "ok"  # 100 events, 2 parameters
    few = _facts(variables=_vars(y=_levels("nominal", no=985, yes=15)))
    pair = _one(few)  # 15 events, 2 parameters: 7.5 per parameter
    assert pair.sample_strength.status == "limited" and "7.5 events" in pair.sample_strength.reason
    assert pair.claim_ceiling == "association"


def test_a_number_with_two_values_is_counted_as_events_whatever_measure_it_was_given():
    two_values = {
        "measure": "scale",
        "values": [{"value": "0", "count": 985}, {"value": "1", "count": 15}],
        "summary": {"n_valid": 1000, "n_distinct": 2},
    }
    assert _one(_facts(variables=_vars(y=two_values))).sample_strength.status == "limited"


def test_an_ordinal_outcome_uses_its_most_balanced_cut_and_a_nominal_one_its_rarest_level():
    counts = {"a": 15, "b": 485, "c": 485, "d": 15}
    ordinal = _one(_facts(variables=_vars(y=_levels("ordinal", **counts))))
    assert ordinal.sample_strength.status == "ok"  # the middle cut leaves 500 on each side
    nominal = _one(_facts(variables=_vars(y=_levels("nominal", **counts))))
    assert nominal.sample_strength.status == "limited"  # 15 in the rarest level


def test_a_nominal_covariate_costs_one_parameter_less_than_its_levels():
    levels = {f"l{i}": 100 for i in range(10)}
    variables = _vars(
        y=_levels("nominal", no=950, yes=50), z=_levels("nominal", **levels)
    )  # 50 events over 1 + 9 parameters
    pair = _one(_facts(variables=variables))
    assert (
        pair.sample_strength.status == "limited" and "10 parameters" in pair.sample_strength.reason
    )


def test_events_shrink_with_the_rows_lost_to_incomplete_cases():
    variables = _vars(y=_levels("nominal", no=960, yes=40))
    assert _one(_facts(variables=variables)).sample_strength.status == "ok"  # 20 per parameter
    pair = _one(_facts(variables=variables, complete={("x", "y"): 400}))  # about 16 events
    assert pair.sample_strength.status == "limited"


@pytest.mark.parametrize(
    "changes",
    [
        {"variables": _vars(y=_levels("nominal", no=992, yes=8))},  # 4 events per parameter
        {"variables": _vars(y=_scale(8)), "complete": {("x", "y"): 8}, "n_rows": 8},
        {"variables": _vars(y=_scale(distinct=1))},
        {"variables": _vars(x=_scale(distinct=1))},
        {"variables": _vars(x=_levels("nominal", only=995, other=0))},
    ],
    ids=["rare_events", "few_rows", "constant_outcome", "constant_exposure", "one_level_with_rows"],
)
def test_a_pair_that_cannot_show_an_association_stays_descriptive(changes):
    assert _one(_facts(**changes)).claim_ceiling == "descriptive"


def _rare(measure: str, *counts: int | None) -> dict:
    """A column whose card merged its rare levels: only the table operation counts them."""
    return {
        "type": "string",
        "measure": measure,
        "values": [{"value": "<rare levels>", "count": None}],
        "summary": {"n_valid": sum(c or 0 for c in counts), "n_distinct": len(counts)},
    }


def test_a_rare_level_of_the_outcome_counts_as_no_event_though_the_card_merged_it():
    variables = _vars(y=_rare("nominal", 5000, None))
    pair = _one(_facts(variables=variables, level_counts={"y": [5000, None]}))
    assert pair.sample_strength.status == "limited" and pair.claim_ceiling == "descriptive"


def test_the_rarest_of_many_outcome_levels_decides_though_the_card_lists_the_large_ones():
    variables = _vars(y=_levels("nominal", a=5000, b=4000, c=3000))
    pair = _one(_facts(variables=variables, level_counts={"y": [5000, 4000, 3000, None]}))
    assert pair.sample_strength.status == "limited" and pair.claim_ceiling == "descriptive"
    # positive control: the same card with every level large
    full = _one(_facts(variables=variables, level_counts={"y": [5000, 4000, 3000, 2000]}))
    assert full.sample_strength.status == "ok" and full.claim_ceiling != "descriptive"


def test_an_exposure_with_one_level_that_has_rows_has_no_contrast():
    variables = _vars(x=_rare("nominal", 5000, None))
    pair = _one(_facts(variables=variables, level_counts={"x": [5000, None]}))
    assert pair.positivity.status == "limited" and pair.claim_ceiling == "descriptive"


def test_an_exposure_with_two_large_levels_and_a_rare_one_has_a_contrast():
    variables = _vars(x=_levels("nominal", a=5000, b=5000))
    pair = _one(_facts(variables=variables, level_counts={"x": [5000, 5000, None]}))
    assert pair.positivity.status == "ok" and pair.claim_ceiling != "descriptive"


def test_an_outcome_whose_levels_were_not_counted_has_no_known_strength():
    pair = _one(_facts(variables=_vars(y=_levels("nominal", no=900, yes=100)), level_counts={}))
    assert pair.sample_strength.status == "unknown"


def test_a_pair_with_no_split_recorded_has_no_known_strength():
    pair = _one(_facts(confirmation_share=None))
    assert pair.sample_strength.status == "unknown" and pair.claim_ceiling == "descriptive"


def test_a_text_exposure_is_not_read_by_the_cluster_check_so_its_cluster_is_not_ok():
    pair = _one(_facts(variables=_vars(x=_levels("nominal", a=500, b=500))))
    assert pair.cluster.status == "unknown" and "did not look at x" in pair.cluster.reason
    assert _one(_facts()).cluster.status == "ok"  # positive control: a number it reads


def test_an_exposure_that_is_also_an_outcome_is_not_read_by_the_cluster_check():
    pair = _one(_facts(question_map=_map(("outcome", "x", "exact"))))
    assert pair.cluster.status == "unknown" and "did not look at x" in pair.cluster.reason


def test_a_cluster_skip_that_names_only_the_outcome_says_nothing_new():
    skipped = [{"check_id": "cluster_icc", "columns": ["y"], "reason": "not_measured"}]
    assert _one(_facts(skipped_checks=skipped)).cluster.status == "ok"


def test_a_cluster_finding_on_a_coarser_named_id_is_kept():
    repeated = [{"column": "site", "n_units": 12}, {"column": "id", "n_units": 500}]
    found = [_finding("cluster_icc", "site", "x")]
    pair = _one(_facts(repeated=repeated, analysis_unit="id", findings=found))
    assert pair.cluster.status == "limited" and "site" in pair.cluster.reason


def test_a_cluster_finding_on_a_finer_id_is_covered_by_the_unit_the_analysis_clusters_by():
    repeated = [{"column": "site", "n_units": 40}, {"column": "id", "n_units": 500}]
    found = [_finding("cluster_icc", "id", "x")]
    assert _one(_facts(repeated=repeated, analysis_unit="site", findings=found)).cluster.status == (
        "ok"
    )


def _set_by_model(variable: dict) -> dict:
    return {**variable, "measure": "ordinal", "measure_source": "llm"}


def test_a_measure_a_model_set_does_not_lower_the_parameters_of_an_exposure():
    levels = {f"l{i}": 60 for i in range(8)}
    facts = _facts(
        variables=_vars(
            x=_set_by_model(_levels("nominal", **levels)), y=_levels("nominal", no=460, yes=40)
        ),
        complete={("x", "y"): 500},
        n_rows=500,
        confirmation_share=0.85,
    )
    pair = _one(facts)  # 34 events over 8 parameters, as if the exposure were still nominal
    assert "about 8 parameters" in pair.sample_strength.reason
    assert pair.claim_ceiling == "descriptive"


def test_a_measure_a_model_set_does_not_raise_the_events_of_an_outcome():
    variables = _vars(y=_set_by_model(_levels("nominal", low=500, mid=500, high=8)))
    pair = _one(_facts(variables=variables))  # the rarest level, not the most balanced cut
    assert pair.sample_strength.status == "limited" and pair.claim_ceiling == "descriptive"


def test_a_measure_from_the_file_or_code_still_counts_as_ordinal():
    variables = _vars(y={**_levels("ordinal", low=500, mid=500, high=8), "measure_source": "file"})
    assert _one(_facts(variables=variables)).sample_strength.status == "ok"


def test_an_unconfirmed_statement_about_the_sample_gives_no_ok():
    stated = {"design": "cross_section", "sampling": "census", "represents": "yes"}
    pair = _one(_facts(attributes=stated))
    assert pair.generalisation.status == "unknown" and "confirmed" in pair.generalisation.reason
    assert _one(_facts()).generalisation.status == "ok"  # positive control: the researcher did


def test_a_covariate_whose_empty_cells_other_columns_predict_limits_the_pair():
    pair = _one(_facts(findings=[_finding("missing_model", "z", "x")]))
    assert pair.missing.status == "limited" and "z" in pair.missing.reason


def test_little_rejecting_random_missingness_on_a_column_of_the_pair_limits_it():
    pair = _one(_facts(findings=[_finding("little_mcar", "x", "other")]))
    assert pair.missing.status == "limited" and "Little" in pair.missing.reason
    assert _one(_facts(findings=[_finding("little_mcar", "other")])).missing.status == "ok"


def test_a_missing_check_skipped_on_a_covariate_leaves_missing_unknown():
    skipped = [{"check_id": "value_completeness", "columns": ["z"], "reason": "check_failed"}]
    assert _one(_facts(skipped_checks=skipped)).missing.status == "unknown"


def test_the_grouping_column_of_a_shift_is_not_read_as_mismeasured():
    grouped_by_exposure = [_finding("scale_shift", "income", "x")]
    assert _one(_facts(findings=grouped_by_exposure)).measurement.status == "ok"
    shifted = [_finding("unit_break", "x", "month")]
    assert _one(_facts(findings=shifted)).measurement.status == "limited"


def test_a_pair_under_the_floor_is_descriptive():
    facts = _facts(variables=_vars(y=_levels("nominal", no=992, yes=8)))
    assert _one(facts).claim_ceiling == "descriptive"


def test_the_thresholds_come_from_the_settings():
    facts = _facts(variables=_vars(y=_levels("nominal", no=985, yes=15)))
    enough = _one(facts, DatasetSettings(pair_strength_per_parameter=7))
    assert enough.sample_strength.status == "ok" and enough.claim_ceiling == "association"
    strict = DatasetSettings(pair_strength_per_parameter=20, pair_floor_per_parameter=8)
    assert _one(facts, strict).claim_ceiling == "descriptive"
    lost = _facts(complete={("x", "y"): 790})
    assert _one(lost, DatasetSettings(pair_missing_share_max=0.5)).missing.status == "ok"


def test_the_floor_may_not_exceed_the_wanted_strength():
    with pytest.raises(ValueError, match="pair_floor_per_parameter"):
        DatasetSettings(pair_strength_per_parameter=4, pair_floor_per_parameter=5)


def test_a_small_count_is_not_written_in_a_reason():
    variables = _vars(y=_levels("nominal", no=997, yes=3))
    strength = _one(_facts(variables=variables)).sample_strength.reason
    assert "under 2.5 events" in strength and "1.5" not in strength
    assert "fewer than 5 of 1000" in _one(_facts(complete={("x", "y"): 997})).missing.reason


def test_a_reason_does_not_name_the_few_complete_rows_by_their_complement():
    reason = _one(_facts(complete={("x", "y"): 3})).missing.reason
    assert "more than 995 of 1000" in reason and "997" not in reason
    assert "900 of 1000" in _one(_facts(complete={("x", "y"): 100})).missing.reason  # control


def test_no_count_of_complete_rows_leaves_the_dimensions_unknown_and_the_pair_descriptive():
    pair = _one(_facts(complete={}, n_rows=None))
    assert pair.sample_strength.status == "unknown" and pair.missing.status == "unknown"
    assert pair.claim_ceiling == "descriptive"
    assert "descriptive" in pair.sample_strength.reason


def test_without_covariates_positivity_is_not_known():
    question_map = [r for r in _map() if r["kind"] != "covariate"]
    pair = _one(_facts(question_map=question_map))
    assert pair.positivity.status == "unknown" and pair.claim_ceiling == "association"


def test_repeated_units_are_handled_only_by_a_family_that_clusters():
    repeated = [{"column": "id", "n_units": 400}]
    clustered = _one(_facts(repeated=repeated, analysis_unit="id"))
    assert clustered.cluster.status == "ok" and clustered.claim_ceiling == "association"
    ordinal = _vars(y=_levels("ordinal", a=300, b=400, c=300))
    assert _one(
        _facts(repeated=repeated, analysis_unit="id", variables=ordinal)
    ).cluster.status == ("limited")


def test_a_small_grouping_only_found_in_the_values_is_not_a_repeated_unit():
    found = [{"column": "region", "n_units": 4, "found": True}]
    assert _one(_facts(repeated=found)).cluster.status == "ok"


def test_generalisation_warns_about_the_sample_and_time_but_never_moves_the_ceiling():
    selected = _one(_facts(attributes={"design": "cross_section", "sampling": "self_selected"}))
    assert selected.generalisation.status == "limited" and selected.claim_ceiling == "association"
    panel = _one(_facts(attributes={"design": "panel", "sampling": "census", "represents": "yes"}))
    assert "proven on cross-sections only" in panel.generalisation.reason
    assert panel.generalisation.status == "limited" and panel.claim_ceiling == "association"
    assert _one(_facts(attributes={})).generalisation.status == "unknown"


def test_a_time_column_with_repeated_rows_reads_as_longitudinal():
    pair = _one(
        _facts(
            time_columns=["visit"],
            repeated=[{"column": "id", "n_units": 400}],
            analysis_unit="id",
        )
    )
    assert "cross-sections only" in pair.generalisation.reason


@pytest.mark.parametrize("coverage", ["exact", "derived"])
@pytest.mark.parametrize("by", ["agent", None])
@pytest.mark.parametrize("column", ["x", "y"])
def test_a_coverage_no_researcher_confirmed_limits_the_measurement(column, coverage, by):
    pair = _one(_facts(question_map=_map_with(column, coverage, by)))
    assert pair.measurement.status == "limited"
    assert column in pair.measurement.reason and "researcher" in pair.measurement.reason
    assert pair.claim_ceiling == "association"


@pytest.mark.parametrize("coverage", ["exact", "derived"])
def test_a_coverage_the_researcher_confirmed_leaves_the_measurement_ok(coverage):
    pair = _one(_facts(question_map=_map_with("x", coverage, "researcher")))
    assert pair.measurement.status == "ok"


def test_the_coverage_of_a_covariate_does_not_limit_the_measurement_of_the_pair():
    assert _one(_facts(question_map=_map_with("z", "exact", "agent"))).measurement.status == "ok"


def test_a_number_of_levels_not_shown_leaves_the_contrast_to_the_rows_per_level():
    exposure = _levels("nominal", no=500, yes=500)
    exposure["summary"]["n_distinct"] = None
    variables = {"x": exposure, "y": _scale(), "z": _scale()}
    pair = _one(_facts(variables=variables))
    assert "no contrast" not in (pair.positivity.reason or "")
    assert pair.claim_ceiling == "association"
    # positive control: the rows per level still show a column with one usable level
    lopsided = _one(_facts(variables=variables, level_counts={"x": [1000, None]}))
    assert "no contrast" in lopsided.positivity.reason
    assert lopsided.claim_ceiling == "descriptive"


def test_every_exposure_is_paired_with_every_outcome_and_a_gap_gives_no_pair():
    rows = [
        {"kind": "exposure", "column": "a", "coverage": "exact"},
        {"kind": "exposure", "column": "b", "coverage": "exact"},
        {"kind": "exposure", "column": None, "coverage": "gap"},
        {"kind": "outcome", "column": "y", "coverage": "exact"},
        {"kind": "outcome", "column": "w", "coverage": "exact"},
        {"kind": "covariate", "column": "z", "coverage": "exact"},
    ]
    assert pairs_of(rows) == [("a", "y"), ("a", "w"), ("b", "y"), ("b", "w")]


def test_the_positivity_reason_reads_as_the_measure_it_comes_from():
    found = [_finding("positivity", "x", "z")]
    reason = _one(_facts(findings=found)).positivity.reason
    assert "could hardly" not in reason
    assert "x" in reason and "share" in reason
