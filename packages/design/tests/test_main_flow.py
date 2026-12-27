"""The main flow of the two examples, end to end in the core: fill, submit, lock."""

from __future__ import annotations

from logos_design import fill, lock_hash, submit_problems
from logos_design.fill import Aggregates
from logos_design.model import ColumnFact
from logos_design.rules import apply
from tests.fixtures import (
    bank_data,
    bank_decisions,
    bank_question,
    gpa_data,
    gpa_decisions,
    gpa_question,
)


def codes(problems):
    return sorted(p.code for p in problems)


def test_bank_is_filled_like_the_sample_plan():
    filled = fill(bank_question(), bank_data(), bank_decisions())
    p = filled.protocol
    assert [x for x in filled.problems if x.blocking] == []
    assert p.level == "confirmation"
    assert p.ceiling.basis == "sealed_part"
    assert p.validation.scheme == "rolling_origin"
    assert p.validation.origins == 5
    assert p.validation.sealed is True
    assert p.validation.time_by == ["contact_date"]
    assert "imbalance:smote" in p.validation.learned_in_fold
    assert [a.value for a in p.validation.locked_out][0] == "shuffled k-fold"
    # six configurations: two models times no handling, class weight, SMOTE
    assert len(p.matrix) == 6
    assert [c.role for c in p.matrix].count("baseline") == 1
    assert [c.role for c in p.matrix].count("reference") == 1
    assert {c.model for c in p.matrix} == {"logistic_regression", "gradient_boosting"}
    assert p.analysis.test == "paired_bootstrap_on_sealed"
    assert p.analysis.comparisons == 2
    assert p.analysis.multiplicity == "holm"
    assert p.analysis.rule.template == "comparison_min_effect_equivalence"
    assert p.analysis.rule.sesoi == 0.01
    assert "roc_auc" in p.analysis.secondary_metrics
    assert p.precision is not None and p.precision.half_width is None  # from the dry run


def test_bank_submit_needs_a_statement():
    filled = fill(bank_question(), bank_data(), bank_decisions())
    stops = submit_problems(filled.protocol, filled.problems)
    assert codes(stops) == ["BR-ED-11"]
    good = fill(
        bank_question(),
        bank_data(),
        bank_decisions(),
        statement="I will conclude SMOTE is better only if the lower bound of the interval of "
        "the average precision difference is above 0.01.",
    )
    assert submit_problems(good.protocol, good.problems) == []


def test_lock_hash_is_stable_and_changes_with_content():
    a = fill(bank_question(), bank_data(), bank_decisions()).protocol
    b = fill(bank_question(), bank_data(), bank_decisions()).protocol
    c = fill(bank_question(), bank_data(), bank_decisions(sesoi=0.02)).protocol
    assert lock_hash(a) == lock_hash(b)
    assert lock_hash(a) != lock_hash(c)
    assert len(lock_hash(a)) == 64


def test_gpa_adjusts_for_confounders_only_and_runs_blind():
    filled = fill(gpa_question(), gpa_data(), gpa_decisions())
    p = filled.protocol
    assert [x for x in filled.problems if x.blocking] == []
    assert p.level == "confirmation"
    assert p.ceiling.basis == "blind_all_rows"
    assert p.validation.scheme == "none_blind"
    assert p.validation.blind is True
    assert sorted(p.adjust_for) == ["nam_hoc", "nganh", "thu_nhap_gd"]
    assert p.roles["gio_tu_hoc"] == "mediator"
    assert p.roles["gpa_nam_truoc"] == "unclear"
    assert "with_unclear_variables" in p.analysis.sensitivity
    assert any("gpa_nam_truoc" in limit for limit in p.limits)
    assert p.analysis.test == "registered_method_ci"
    assert p.analysis.multiplicity == "none_needed"
    assert p.matrix[0].model == "registered:mean_difference"


def test_gpa_precision_from_aggregates_matches_the_worked_example():
    # sd 0.6, groups of 300 and 900: half-width about 0.078 (spec, section 12)
    filled = fill(
        gpa_question(), gpa_data(), gpa_decisions(), aggregates=Aggregates(n_a=300, n_b=900, sd=0.6)
    )
    assert filled.protocol.precision is not None
    assert abs(filled.protocol.precision.half_width - 0.0784) < 1e-3
    assert filled.protocol.precision.enough is True


def test_rule_applies_like_the_spec_table():
    rule = fill(bank_question(), bank_data(), bank_decisions()).protocol.analysis.rule
    assert apply(rule, 0.012, 0.03) == "better_meaningful"
    assert apply(rule, 0.002, 0.009) == "equivalent"
    assert apply(rule, 0.004, 0.02) == "better_size_unclear"
    assert apply(rule, -0.03, -0.012) == "worse"
    assert apply(rule, -0.02, 0.02) == "inconclusive"


def test_execution_contract_from_what_scientisttwo_taught():
    bank = fill(bank_question(), bank_data(), bank_decisions()).protocol
    assert bank.execution is not None
    assert bank.execution.run_returns == "predictions"
    assert bank.execution.scoring == "platform" and bank.execution.scorer_read_only
    assert bank.execution.code_matches_protocol and bank.execution.environment_fingerprint
    assert bank.execution.unseen_seeds_recheck is True
    assert bank.execution.budgets == {
        "dry_run_fixes": 2,
        "critique_runs": 1,
        "assistant_calls_per_step": 1,
    }
    # at confirmation the development seeds give way to seeds never used
    assert "unseen_seeds_recheck" in bank.analysis.sensitivity
    assert "other_seeds" not in bank.analysis.sensitivity
    explore = fill(bank_question(), bank_data(), bank_decisions(level="exploration")).protocol
    assert explore.execution.unseen_seeds_recheck is False
    assert "other_seeds" in explore.analysis.sensitivity
    gpa = fill(gpa_question(), gpa_data(), gpa_decisions()).protocol
    assert gpa.execution.run_returns == "platform_method"
    assert gpa.execution.unseen_seeds_recheck is False


def test_categories_are_encoded_only_when_a_column_may_hold_them():
    """The data stage recorded every predictor as a number: no step encodes categories, so the
    plan (and the paper read from it) does not claim one. A column of unknown kind keeps it."""
    numbers = [
        ColumnFact(name="y", role="outcome"),
        ColumnFact(name="duration", forbidden=True),
        ColumnFact(name="age", kind="continuous"),
        ColumnFact(name="contact_date", role="time", kind="continuous"),
    ]
    plain = fill(bank_question(), bank_data(columns=numbers), bank_decisions()).protocol
    assert all("encode_categories" not in c.steps for c in plain.matrix)
    assert "encode_categories" not in plain.validation.learned_in_fold
    unknown = fill(bank_question(), bank_data(), bank_decisions()).protocol
    assert any("encode_categories" in c.steps for c in unknown.matrix)
