"""The main flow of the two examples, end to end in the core: fill, submit, lock."""

from __future__ import annotations

from logos_design import fill, lock_hash
from logos_design.brief import brief
from logos_design.fill import Aggregates
from logos_design.parts import UNADJUSTED, WITHOUT_DOUBT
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


def test_lock_hash_is_stable_and_changes_with_content():
    a = fill(bank_question(), bank_data(), bank_decisions()).protocol
    b = fill(bank_question(), bank_data(), bank_decisions()).protocol
    c = fill(bank_question(), bank_data(), bank_decisions(sesoi=0.02)).protocol
    assert lock_hash(a) == lock_hash(b)
    assert lock_hash(a) != lock_hash(c)
    assert len(lock_hash(a)) == 64


def test_gpa_holds_a_column_in_doubt_equal_and_runs_blind():
    filled = fill(gpa_question(), gpa_data(), gpa_decisions())
    p = filled.protocol
    assert [x for x in filled.problems if x.blocking] == []
    assert p.level == "confirmation"
    assert p.ceiling.basis == "blind_all_rows"
    assert p.validation.scheme == "none_blind"
    assert p.validation.blind is True
    # only what the group or the outcome is said to change goes out of the main number
    assert sorted(p.adjust_for) == ["gpa_nam_truoc", "nam_hoc", "nganh", "thu_nhap_gd"]
    assert p.roles["gio_tu_hoc"] == "mediator"
    assert p.roles["gpa_nam_truoc"] == "unclear"
    assert "gpa_nam_truoc" in p.estimand.summary
    assert any("may have changed them: gpa_nam_truoc" in limit for limit in p.limits)
    (beside,) = [f for f in p.forks if f.id == WITHOUT_DOUBT]
    assert beside.kept and beside.check == {"without": ["gpa_nam_truoc"]}
    later = {"changed_by_outcome": "yes"}
    answers = [v.model_copy(update=later) if v.column == "gpa_nam_truoc" else v
               for v in gpa_decisions().variables]  # fmt: skip
    out = fill(gpa_question(), gpa_data(), gpa_decisions(variables=answers)).protocol
    assert "gpa_nam_truoc" not in out.adjust_for
    # one that came after the groups were set is no doubt: it goes out, and the page names it
    answers = [v.model_copy(update={"before": "no", "changed_by_exposure": "no"})
               if v.column == "thu_nhap_gd" else v for v in gpa_decisions().variables]  # fmt: skip
    p = fill(gpa_question(), gpa_data(), gpa_decisions(variables=answers)).protocol
    assert p.roles["thu_nhap_gd"] == "late" and "thu_nhap_gd" not in p.adjust_for
    (row,) = [v for v in p.variables if v.column == "thu_nhap_gd"]
    assert row.timing == "after" and "came after the groups" in row.ground
    does = brief(p)["sections"][0]["blocks"][0]["rows"]
    assert [r[0] for r in does if "thu_nhap_gd" in r[1] and "set after" in r[1]] == ["Left out"]
    # nothing else held equal: the comparison without it is the one before adjustment
    only = [v for v in gpa_decisions().variables if v.column == "gpa_nam_truoc"]
    alone = fill(gpa_question(), gpa_data(), gpa_decisions(variables=only)).protocol
    assert alone.adjust_for == ["gpa_nam_truoc"]
    assert UNADJUSTED in [f.id for f in alone.forks]
    assert WITHOUT_DOUBT not in [f.id for f in alone.forks]
    assert p.analysis.test == "registered_method_ci"
    assert p.analysis.multiplicity == "none_needed"
    assert p.matrix[0].model == "registered:mean_difference"


def test_gpa_precision_from_aggregates_matches_the_worked_example():
    # sd 0.6, groups of 300 and 900: half-width about 0.078
    filled = fill(
        gpa_question(), gpa_data(), gpa_decisions(), aggregates=Aggregates(n_a=300, n_b=900, sd=0.6)
    )
    assert filled.protocol.precision is not None
    assert abs(filled.protocol.precision.half_width - 0.0784) < 1e-3
    assert "to compare that with is 0.15" in filled.protocol.precision.note


def test_rule_applies_like_the_spec_table():
    rule = fill(bank_question(), bank_data(), bank_decisions()).protocol.analysis.rule
    assert apply(rule, 0.012, 0.03) == "better_meaningful"
    assert apply(rule, 0.002, 0.009) == "equivalent"
    assert apply(rule, 0.004, 0.02) == "better_size_unclear"
    assert apply(rule, -0.03, -0.012) == "worse"
    assert apply(rule, -0.02, 0.02) == "inconclusive"


def test_the_seeds_of_confirmation_are_never_those_of_development():
    bank = fill(bank_question(), bank_data(), bank_decisions()).protocol
    assert bank.execution is not None
    assert bank.execution.run_returns == "predictions"
    assert bank.execution.unseen_seeds_recheck is True
    # at confirmation the development seeds give way to seeds never used
    assert "unseen_seeds_recheck" in bank.analysis.sensitivity
    assert "other_seeds" not in bank.analysis.sensitivity
    explore = fill(bank_question(), bank_data(), bank_decisions(level="exploration")).protocol
    assert explore.execution.unseen_seeds_recheck is False
    assert "other_seeds" in explore.analysis.sensitivity
    gpa = fill(gpa_question(), gpa_data(), gpa_decisions()).protocol
    assert gpa.execution.run_returns == "platform_method"
    assert gpa.execution.unseen_seeds_recheck is False
