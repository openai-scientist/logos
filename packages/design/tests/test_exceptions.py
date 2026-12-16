"""The exceptions of the ED specification (EX-ED-xx) and the rules they guard (BR-ED-xx)."""

from __future__ import annotations

import pytest

from logos_design import DesignError, Deviation, fill
from logos_design.fill import Aggregates
from logos_design.model import ColumnFact, Decisions, HandedRule, LookFact, Sealed
from logos_design.rules import apply
from tests.fixtures import (
    LOOK_ALL,
    bank_data,
    bank_decisions,
    bank_question,
    gpa_data,
    gpa_decisions,
    gpa_question,
)


def codes(filled):
    return sorted({p.code for p in filled.problems})


def test_ex01_a_question_not_approved_cannot_be_designed():
    with pytest.raises(DesignError) as err:
        fill(bank_question(status="draft"), bank_data(), bank_decisions())
    assert err.value.code == "EX-ED-01"


def test_ex01_an_external_question_is_allowed():
    filled = fill(bank_question(status="committed", external=True), bank_data(), bank_decisions())
    assert filled.protocol.question.external is True


def test_ex01_an_unpublished_handoff_cannot_be_designed_on():
    with pytest.raises(DesignError) as err:
        fill(bank_question(), bank_data(published=False), bank_decisions())
    assert err.value.code == "EX-ED-01"


def test_ex02_an_unknown_handoff_schema_is_refused():
    with pytest.raises(DesignError) as err:
        fill(bank_question(), bank_data(handoff_schema_version="0.9"), bank_decisions())
    assert err.value.code == "EX-ED-02"


def test_ex03_a_question_needing_an_outcome_without_one():
    filled = fill(bank_question(), bank_data(outcome=None), bank_decisions(outcome=None))
    assert "EX-ED-03" in codes(filled)


def test_ex04_forbidden_and_open_timing_columns_are_refused():
    data = gpa_data(
        columns=[
            *gpa_data().columns,
            ColumnFact(name="hoc_bong", forbidden=True),
            ColumnFact(name="ky_thi", timing_open=True),
        ]
    )
    decisions = gpa_decisions(
        variables=[
            *gpa_decisions().variables,
            {"column": "hoc_bong", "before": "yes", "changed_by_exposure": "no"},
            {"column": "ky_thi", "before": "yes", "changed_by_exposure": "no"},
        ]
    )
    filled = fill(gpa_question(), data, decisions)
    ex04 = [p for p in filled.problems if p.code == "EX-ED-04"]
    assert len(ex04) == 2 and all(p.blocking for p in ex04)


def test_ex05_accuracy_is_locked_with_its_reason():
    filled = fill(bank_question(), bank_data(), bank_decisions(primary_metric="accuracy"))
    problem = next(p for p in filled.problems if p.code == "EX-ED-05")
    assert "larger class" in problem.message


def test_ex05_smote_needs_a_binary_outcome():
    filled = fill(
        bank_question(),
        bank_data(outcome_kind="continuous", positive_class=None),
        bank_decisions(primary_metric="mae"),
    )
    assert "EX-ED-05" in codes(filled)


def test_ex06_confirmation_refused_after_the_relation_was_looked_at():
    filled = fill(gpa_question(), gpa_data(looks=[LOOK_ALL]), gpa_decisions())
    assert "EX-ED-06" in codes(filled)
    assert filled.protocol.level == "exploration"


def test_ex06_a_question_formed_after_looking_needs_sealed_rows():
    filled = fill(gpa_question(looked="after"), gpa_data(), gpa_decisions())
    assert filled.protocol.level == "exploration"
    sealed = fill(
        gpa_question(looked="after"),
        gpa_data(sealed=Sealed(method="random", rows=240)),
        gpa_decisions(),
    )
    assert sealed.protocol.level == "confirmation"
    assert sealed.protocol.validation.scheme == "sealed_part"


def test_ex07_spent_sealed_rows_cannot_confirm():
    filled = fill(
        bank_question(looked="after"),
        bank_data(sealed=Sealed(method="by_time", rows=8238, spent=True)),
        bank_decisions(),
    )
    assert filled.protocol.level == "exploration"
    assert any("already opened" in p.message for p in filled.problems)


def test_ex08_i_dont_know_gives_a_sign_only_rule_and_a_limit():
    filled = fill(bank_question(), bank_data(), bank_decisions(sesoi=None, sesoi_unknown=True))
    assert filled.protocol.analysis.rule.template == "comparison_sign_only"
    ex08 = next(p for p in filled.problems if p.code == "EX-ED-08")
    assert ex08.blocking is False
    assert any("interval only" in limit for limit in filled.protocol.limits)
    assert apply(filled.protocol.analysis.rule, 0.001, 0.002) == "better_size_unclear"


def test_br04_a_missing_sesoi_blocks():
    filled = fill(bank_question(), bank_data(), bank_decisions(sesoi=None))
    assert "BR-ED-04" in codes(filled)


def test_ex09_too_little_precision_blocks_a_confirmation_only():
    agg = Aggregates(n_a=30, n_b=30, sd=0.6)
    confirm = fill(gpa_question(), gpa_data(), gpa_decisions(), aggregates=agg)
    ex09 = next(p for p in confirm.problems if p.code == "EX-ED-09")
    assert ex09.blocking is True
    explore = fill(gpa_question(), gpa_data(), gpa_decisions(level="exploration"), aggregates=agg)
    assert next(p for p in explore.problems if p.code == "EX-ED-09").blocking is False


def test_ex10_time_and_groups_together_split_by_time_keeping_units_whole():
    data = bank_data(
        constraints=[
            *bank_data().constraints,
            HandedRule(kind="split_by_group", columns=["client_id"]),
        ]
    )
    filled = fill(bank_question(), data, bank_decisions())
    v = filled.protocol.validation
    assert v.scheme == "rolling_origin_grouped"
    assert v.group_by == ["client_id"]
    assert {a.value for a in v.locked_out} >= {"shuffled k-fold", "k-fold by rows"}


def test_ex11_too_few_rows_is_exploration_only():
    filled = fill(gpa_question(), gpa_data(rows=40), gpa_decisions())
    assert filled.protocol.level == "exploration"
    assert next(p for p in filled.problems if p.code == "EX-ED-11").blocking is True


def test_ex17_sealed_rows_held_by_another_locked_design():
    filled = fill(
        bank_question(looked="after"), bank_data(), bank_decisions(), sealed_held_by_other=True
    )
    assert filled.protocol.level == "exploration"


def test_ex19_a_level_one_rule_cannot_be_deviated():
    dev = Deviation(
        field="validation.scheme",
        standard_value="rolling_origin",
        value="repeated_kfold",
        reason="I want more folds than the time split gives me.",
    )
    filled = fill(bank_question(), bank_data(), bank_decisions(), deviations=[dev])
    assert "EX-ED-19" in codes(filled)
    assert filled.protocol.validation.scheme == "rolling_origin"


def test_br10_a_level_two_deviation_is_applied_and_recorded():
    dev = Deviation(
        field="validation.origins",
        standard_value=5,
        value=8,
        reason="Eight campaign months give eight natural origins.",
    )
    filled = fill(bank_question(), bank_data(), bank_decisions(), deviations=[dev])
    assert filled.protocol.validation.origins == 8
    assert any(
        c.set_by == "deviation" and c.field == "validation.origins" for c in filled.protocol.choices
    )


def test_br10_a_deviation_needs_a_reason_of_twenty_characters():
    with pytest.raises(ValueError):
        Deviation(field="validation.origins", standard_value=5, value=8, reason="more")


def test_ex21_a_deviation_written_against_an_old_standard_value_is_refused():
    dev = Deviation(
        field="validation.origins",
        standard_value=4,
        value=8,
        reason="Eight campaign months as origins.",
    )
    filled = fill(bank_question(), bank_data(), bank_decisions(), deviations=[dev])
    assert "EX-ED-21" in codes(filled)


def test_br03_arms_from_two_factors_are_refused():
    filled = fill(
        bank_question(), bank_data(), bank_decisions(arms=["imbalance:smote", "scaling:standard"])
    )
    assert any(p.code == "BR-ED-03" and p.field == "arms" for p in filled.problems)


def test_br06_a_model_comparison_without_the_baseline_gets_it_added():
    filled = fill(
        bank_question(),
        bank_data(),
        bank_decisions(
            arms=["model:random_forest", "model:gradient_boosting"], primary_metric="roc_auc"
        ),
    )
    roles = {c.model: c.role for c in filled.protocol.matrix}
    assert roles["logistic_regression"] == "baseline"
    assert filled.protocol.analysis.comparisons == 1


def test_a_data_column_scoped_lower_lowers_the_ceiling():
    data = gpa_data(
        columns=[
            c if c.name != "thu_nhap_gd" else ColumnFact(name="thu_nhap_gd", level="analysis")
            for c in gpa_data().columns
        ]
    )
    filled = fill(gpa_question(), data, gpa_decisions())
    assert filled.protocol.level == "exploration"


def test_clustering_stays_exploration_and_needs_a_stability_target():
    question = gpa_question(question_type="cluster")
    decisions = Decisions(
        level="exploration", primary_metric="stability", features=["gio_lam", "gio_tu_hoc"]
    )
    filled = fill(question, gpa_data(), decisions)
    assert any(p.field == "target" for p in filled.problems)
    ok = fill(question, gpa_data(), decisions.model_copy(update={"target": 0.75}))
    assert ok.protocol.validation.scheme == "bootstrap_stability"
    assert ok.protocol.analysis.rule.template == "stability"
    assert len(ok.protocol.matrix) == 10


def test_a_forecast_without_time_order_is_refused():
    question = bank_question(question_type="forecast")
    data = bank_data(constraints=[], outcome_kind="continuous", positive_class=None)
    filled = fill(question, data, bank_decisions(primary_metric="mae", arms=[], horizon=3))
    assert "EX-ED-03" in codes(filled)


def test_a_description_with_weights_keeps_the_unweighted_sensitivity():
    question = gpa_question(question_type="describe")
    data = gpa_data(
        constraints=[HandedRule(kind="weights", columns=["w"])],
        columns=[*gpa_data().columns, ColumnFact(name="w", role="weight")],
    )
    decisions = Decisions(
        level="exploration", outcome="gpa_cuoi_nam", primary_metric="mean", target=0.05
    )
    filled = fill(question, data, decisions, aggregates=Aggregates(n=1200, sd=0.6))
    p = filled.protocol
    assert p.matrix[0].model == "estimate:mean:weighted"
    assert "unweighted" in p.analysis.sensitivity
    assert p.analysis.rule.template == "precision"
    assert p.precision is not None and p.precision.enough is True


def test_a_look_on_other_columns_does_not_lower_the_ceiling():
    filled = fill(
        gpa_question(),
        gpa_data(looks=[LookFact(columns=["nganh", "gpa_cuoi_nam"], part="all")]),
        gpa_decisions(),
    )
    assert filled.protocol.level == "confirmation"


def test_ex03_an_outcome_without_a_declared_positive_class():
    filled = fill(
        bank_question(),
        bank_data(outcome_kind="categorical", positive_class=None),
        bank_decisions(),
    )
    problem = next(p for p in filled.problems if p.code == "EX-ED-03")
    assert "positive class" in problem.message
    assert not any(p.field == "primary_metric" for p in filled.problems)


def test_columns_left_out_for_open_timing_are_named_in_the_limits():
    data = bank_data(columns=[*bank_data().columns, ColumnFact(name="balance", timing_open=True)])
    filled = fill(bank_question(), data, bank_decisions())
    [limit] = [x for x in filled.protocol.limits if "data stage did not settle" in x]
    assert "balance" in limit and "balance" not in filled.protocol.features
    assert not [
        x
        for x in fill(bank_question(), bank_data(), bank_decisions()).protocol.limits
        if "data stage did not settle" in x
    ]


def test_a_rolling_split_names_its_order_and_where_tuning_looks():
    from logos_design.model import Validation
    from logos_design.parts import split_text

    by_file = split_text(Validation(scheme="rolling_origin", origins=5, tuning="tuning:defaults"))
    assert "by \n" not in by_file + "\n" and "of the rows in the file" in by_file
    assert "tuned only on the rows before each origin" in by_file
    by_day = split_text(
        Validation(scheme="rolling_origin", origins=5, time_by=["day"], tuning="none")
    )
    assert by_day == "5 rolling origins in time order by day"
