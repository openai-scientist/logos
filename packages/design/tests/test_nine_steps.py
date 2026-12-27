"""The outputs of the nine steps (ed-1.2): each is built by code from the inputs and decisions."""

from __future__ import annotations

import math

import pytest
from fixtures import (
    bank_data,
    bank_decisions,
    bank_question,
    gpa_data,
    gpa_decisions,
    gpa_question,
)

from logos_design import diagnosis, fill
from logos_design.export import document
from logos_design.fill import Aggregates
from logos_design.model import DataLimit, Deviation, ForkOff, Intercurrent
from logos_design.standard import load

AGG = Aggregates(n_a=120, n_b=300, sd=0.6)


def _gpa(**changes):
    return fill(gpa_question(), gpa_data(), gpa_decisions(**changes), aggregates=AGG)


def test_old_standard_has_no_nine_step_parts_and_keeps_its_hash_shape():
    filled = fill(gpa_question(), gpa_data(), gpa_decisions(), standard=load("ed-1.1"))
    dumped = filled.protocol.model_dump(mode="json")
    for key in ("estimand", "variables", "strategy", "if_then", "diagnosis", "forks", "rivals"):
        assert key not in dumped


def test_the_estimand_names_population_contrast_summary_and_the_outcome_event():
    e = _gpa(population="Students in their first year, 2024").protocol.estimand
    assert e is not None
    assert e.claim == "associational"
    # the groups leave out the rows between them (above 0, up to 15 h): the population says so
    assert e.population.startswith("Students in their first year, 2024, only those in")
    assert "rows between the two groups are left out" in e.population
    assert e.contrast == "Working more than 15 h minus Not working"
    assert "mean of gpa_cuoi_nam" in e.summary
    # a missing outcome is missing data (the missing-data part), not an intercurrent event
    assert not any("outcome" in x.event.lower() for x in e.intercurrent)
    assert e.level == "confirmation"


def test_a_researcher_event_replaces_nothing_and_is_kept():
    event = Intercurrent(event="Student left the course mid-year", strategy="while_observed")
    e = _gpa(intercurrent=[event]).protocol.estimand
    assert e is not None and e.intercurrent[0] == event


def test_each_variable_carries_its_use_role_and_reason():
    rows = {v.column: v for v in _gpa().protocol.variables}
    assert rows["gpa_cuoi_nam"].use == "outcome"
    assert rows["gio_lam"].use == "group"
    assert rows["thu_nhap_gd"].use == "adjust" and rows["thu_nhap_gd"].role == "confounder"
    assert rows["gio_tu_hoc"].use == "excluded" and rows["gio_tu_hoc"].role == "mediator"
    assert all(v.ground for v in rows.values())


def test_a_prediction_excludes_forbidden_columns_and_uses_the_rest():
    rows = {
        v.column: v for v in fill(bank_question(), bank_data(), bank_decisions()).protocol.variables
    }
    assert rows["duration"].use == "excluded" and rows["duration"].by == "data_stage"
    assert rows["age"].use == "feature" and rows["age"].timing == "before"


def test_the_strategy_states_the_part_the_split_and_what_was_known():
    s = fill(bank_question(), bank_data(), bank_decisions()).protocol.strategy
    assert s is not None
    assert s.part == "sealed_part" and s.rows_used == bank_data().sealed.rows
    assert "rolling origins" in s.split
    assert s.declared


def test_if_then_rules_follow_the_question_type():
    groups = [x.id for x in _gpa().protocol.if_then]
    models = [x.id for x in fill(bank_question(), bank_data(), bank_decisions()).protocol.if_then]
    # a continuous outcome compared between groups: a skewed outcome and unequal spreads have
    # their answer written before any result (Gamble et al. 2017)
    assert groups == ["outcome_missing", "group_empty", "skewed_outcome", "unequal_spread"]
    assert "fit_fails" in models and "one_class" in models
    assert "fold_differences_skewed" in models


def test_the_analytic_diagnosis_matches_the_normal_formula():
    d = _gpa().protocol.diagnosis
    assert d is not None and d.method == "analytic"
    se = 0.6 * math.sqrt(1 / 120 + 1 / 300)
    assert math.isclose(d.se or 0, se, rel_tol=1e-4)
    z = 1.959963984540054
    expected = 0.5 * math.erfc(-(0.15 / se - z) / math.sqrt(2))
    assert math.isclose(d.power_at_sesoi or 0, expected, abs_tol=1e-3)
    assert d.adequate is False
    assert d.curve[0].margin == 0 and math.isclose(d.curve[0].power, 0.05, abs_tol=1e-3)


def test_low_power_is_a_warning_never_a_block():
    found = [p for p in _gpa().problems if p.code == "EX-ED-29"]
    assert found and not found[0].blocking


def test_a_comparison_of_models_waits_for_the_twin_then_reads_its_folds():
    plain = fill(bank_question(), bank_data(), bank_decisions()).protocol
    assert plain.diagnosis is not None and plain.diagnosis.method == "pending"
    ids = [c.id for c in plain.matrix]
    twin = {
        cid: [
            {
                "repeat": 0,
                "fold": f,
                "average_precision": 0.1 + 0.01 * i + 0.002 * ((f * (i + 1)) % 3),
            }
            for f in range(5)
        ]
        for i, cid in enumerate(ids)
    }
    d = fill(bank_question(), bank_data(), bank_decisions(), twin=twin).protocol.diagnosis
    assert d is not None and d.method == "twin_folds"
    assert d.se is not None and d.se > 0 and d.detectable is not None
    assert d.inputs["folds_read"] == 5


def test_fold_differences_skip_a_configuration_without_two_folds():
    got = diagnosis.fold_differences(
        {"C1": [{"repeat": 0, "fold": 0, "m": 1.0}], "C2": [{"repeat": 0, "fold": 0, "m": 2.0}]},
        "C1",
        ["C2"],
        "m",
    )
    assert got == {}


def test_forks_come_from_the_standard_and_the_data_limits_and_may_be_left_out_with_a_reason():
    data = gpa_data(
        limitations=[
            DataLimit(
                id="L1", kind="finding", text="Outliers in income kept", columns=["thu_nhap_gd"]
            )
        ]
    )
    filled = fill(
        gpa_question(),
        data,
        gpa_decisions(
            forks_off=[ForkOff(id="robust_standard_errors", reason="Equal spread checked")]
        ),
        aggregates=AGG,
    )
    forks = {f.id: f for f in filled.protocol.forks}
    assert forks["limit:L1"].source == "limitation"
    assert "thu_nhap_gd" in forks["limit:L1"].change
    assert forks["robust_standard_errors"].kept is False
    assert (
        filled.protocol.strategy is not None and filled.protocol.strategy.limitations[0].id == "L1"
    )


def test_the_secondary_analyses_the_researcher_locks_are_in_the_plan_as_planned():
    own = {
        "id": "calibration",
        "name": "Calibration of each model",
        "what": "The intercept and slope of each model on the sealed rows.",
        "why": "Says how the probabilities are wrong.",
    }
    plain = gpa_decisions()
    assert "planned_analyses" not in plain.model_dump()  # decisions saved before keep their hash
    p = fill(
        gpa_question(), gpa_data(), gpa_decisions(planned_analyses=[own]), aggregates=AGG
    ).protocol
    fork = next(f for f in p.forks if f.source == "researcher")
    assert (fork.id, fork.change) == ("planned:calibration", own["what"]) and fork.kept
    sections = {s["id"]: s for s in document(p, {})["sections"]}
    assert "Calibration of each model" in str(sections["secondary"])
    assert "Calibration of each model" not in str(sections.get("robustness"))
    with pytest.raises(ValueError, match="unique ID"):
        gpa_decisions(planned_analyses=[own, own])


def test_a_plan_that_tunes_nothing_lists_no_rerun_without_tuning():
    """COIL: with the penalty fixed by a deviation, "the models without tuning" was listed as a
    check beside a main analysis that is that one."""
    decisions = bank_decisions(level="confirmation")
    tuned = fill(bank_question(), bank_data(), decisions).protocol
    assert "no_tuning" in {f.id for f in tuned.forks} and tuned.validation.tuning != "none"
    fixed = Deviation(
        field="validation.tuning",
        standard_value=tuned.validation.tuning,
        value="none",
        reason="The study compares ways of using one model.",
    )
    p = fill(bank_question(), bank_data(), decisions, deviations=[fixed]).protocol
    assert p.validation.tuning == "none"
    assert "no_tuning" not in {f.id for f in p.forks}


def test_rivals_are_stated_as_limits_until_a_check_tells_them_apart():
    question = gpa_question(rivals=["Students who work were already weaker"])
    rivals = fill(question, gpa_data(), gpa_decisions(), aggregates=AGG).protocol.rivals
    assert rivals[0].testable is False and "limit" in rivals[0].how


def test_a_comparison_of_models_says_one_thing_of_what_it_estimates():
    """Two reviewers of a live run found the estimand a mean over folds, the estimator the
    folds' corrected t, and the result one score of the sealed rows: they say the same now."""
    sealed = fill(bank_question(), bank_data(), bank_decisions(level="confirmation")).protocol
    assert sealed.analysis.test == "paired_bootstrap_on_sealed"
    assert sealed.estimand and sealed.estimand.summary.startswith("The difference in average_pre")
    assert "on the sealed rows" in sealed.estimand.summary
    assert sealed.estimator and sealed.estimator.source.startswith("Efron")
    folds = fill(
        bank_question(),
        bank_data(constraints=[], sealed=None),
        bank_decisions(level="exploration"),
    ).protocol
    assert folds.analysis.test == "corrected_resampled_t"
    assert folds.estimand and "corrected for overlapping" in folds.estimand.summary
    assert folds.estimator and "corrected resampled t-test" in folds.estimator.interval


def test_several_comparisons_say_how_their_tests_are_adjusted():
    """The rule names intervals; its conclusions follow the adjusted tests, and it says so."""
    question = bank_question(question_type="compare_methods")
    arms = ["imbalance:none", "imbalance:class_weight", "imbalance:smote"]
    p = fill(question, bank_data(), bank_decisions(level="confirmation", arms=arms)).protocol
    assert p.analysis.comparisons > 1 and p.analysis.multiplicity == "holm"
    assert "Holm's method" in (p.analysis.rule.family or "")
    assert "imbalance:class_weight" in p.validation.learned_in_fold


def test_a_limit_with_no_predictor_to_drop_stays_a_limitation_and_is_no_fork():
    data = gpa_data(
        limitations=[
            DataLimit(id="L1", kind="finding", text="Rare class", columns=[gpa_data().outcome]),
            DataLimit(id="L2", kind="criterion", text="Unit of observation unknown"),
        ]
    )
    filled = fill(gpa_question(), data, gpa_decisions(), aggregates=AGG)
    assert not [f for f in filled.protocol.forks if f.id.startswith("limit:")]
    assert filled.protocol.strategy is not None
    assert {x.id for x in filled.protocol.strategy.limitations} == {"L1", "L2"}
