"""What a design is refused or warned for, and the rules those problems guard."""

from __future__ import annotations

import pytest

from logos_design import DesignError, Deviation, check, fill
from logos_design.model import (
    ColumnFact,
    Groups,
    HandedRule,
    LookFact,
    RowFilter,
    Sealed,
)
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


def test_a_question_not_approved_cannot_be_designed():
    with pytest.raises(DesignError) as err:
        fill(bank_question(status="draft"), bank_data(), bank_decisions())
    assert err.value.code == "INPUT_NOT_OFFICIAL"


def test_forbidden_columns_are_refused():
    data = gpa_data(
        columns=[
            *gpa_data().columns,
            ColumnFact(name="hoc_bong", forbidden=True),
        ]
    )
    decisions = gpa_decisions(
        variables=[
            *gpa_decisions().variables,
            {"column": "hoc_bong", "before": "yes", "changed_by_exposure": "no"},
        ]
    )
    filled = fill(gpa_question(), data, decisions)
    ex04 = [p for p in filled.problems if p.code == "COLUMN_FORBIDDEN"]
    assert len(ex04) == 1 and all(p.blocking for p in ex04)


def test_a_confirmation_the_data_cannot_give_goes_on_as_an_exploration_and_says_so():
    filled = fill(gpa_question(), gpa_data(looks=[LOOK_ALL]), gpa_decisions())
    assert "LEVEL_ABOVE_CEILING" in codes(filled)
    assert not [p for p in filled.problems if p.blocking]  # lowered, and nothing to clear
    p = filled.protocol
    assert p.level == "exploration" and set(p.ceiling.reasons) <= set(p.limits)


def test_a_question_formed_after_looking_needs_sealed_rows():
    filled = fill(gpa_question(looked="after"), gpa_data(), gpa_decisions())
    assert filled.protocol.level == "exploration"
    sealed = fill(
        gpa_question(looked="after"),
        gpa_data(sealed=Sealed(method="random", rows=240)),
        gpa_decisions(),
    )
    assert sealed.protocol.level == "confirmation"
    assert sealed.protocol.validation.scheme == "sealed_part"


@pytest.mark.parametrize("looked", ["before", "after"])
def test_a_sealed_part_already_read_never_becomes_a_blind_analysis_of_every_row(looked):
    """A look at another column read the outcome of the sealed rows: the hypothesis was never
    looked at, but the rows are seen, and a blind analysis would read them under another name."""
    look = LookFact(columns=["gpa_cuoi_nam", "nganh"], part="all", check="outcome_view")
    data = gpa_data(sealed=Sealed(method="random", rows=240, spent=True), looks=[look])
    filled = fill(gpa_question(looked=looked), data, gpa_decisions())
    assert filled.protocol.level == "exploration"
    assert filled.protocol.ceiling.basis is None
    (refused,) = [p for p in filled.problems if p.code == "LEVEL_ABOVE_CEILING"]
    assert "outcome_view (gpa_cuoi_nam, nganh)" in refused.message
    assert "No look is recorded on the main relation" in refused.message
    assert "new rows" in refused.message
    # the exploration goes on, on the exploration rows
    explored = fill(
        gpa_question(looked=looked),
        data,
        gpa_decisions().model_copy(update={"level": "exploration"}),
    )
    assert [p for p in explored.problems if p.blocking] == []
    assert explored.protocol.strategy.part == "exploration_rows"


def test_rows_another_design_holds_are_not_read_by_a_blind_analysis():
    data = gpa_data(sealed=Sealed(method="random", rows=240))
    filled = fill(gpa_question(), data, gpa_decisions(), sealed_held_by_other=True)
    assert filled.protocol.level == "exploration" and filled.protocol.ceiling.basis is None


def test_time_and_groups_together_split_by_time_keeping_units_whole():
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


def test_sealed_rows_held_by_another_locked_design():
    filled = fill(
        bank_question(looked="after"), bank_data(), bank_decisions(), sealed_held_by_other=True
    )
    assert filled.protocol.level == "exploration"
    (refused,) = [p for p in filled.problems if p.code == "LEVEL_ABOVE_CEILING"]
    assert "already holds the sealed rows" in refused.message


def test_a_level_one_rule_cannot_be_deviated():
    dev = Deviation(
        field="validation.scheme",
        standard_value="rolling_origin",
        value="repeated_kfold",
        reason="I want more folds than the time split gives me.",
    )
    filled = fill(bank_question(), bank_data(), bank_decisions(), deviations=[dev])
    assert "STANDARD_RULE_FIXED" in codes(filled)
    assert filled.protocol.validation.scheme == "rolling_origin"


def test_a_level_two_deviation_is_applied_and_recorded():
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


def test_a_forecast_without_time_order_is_refused():
    question = bank_question(question_type="forecast")
    data = bank_data(constraints=[], outcome_kind="continuous", positive_class=None)
    filled = fill(question, data, bank_decisions(primary_metric="mae", arms=[], horizon=3))
    assert "DATA_FACT_MISSING" in codes(filled)


def test_groups_cut_by_the_outcome_are_refused():
    by_result = Groups(
        a=[RowFilter(column="gpa_cuoi_nam", op=">", value=2.5)],
        b=[RowFilter(column="gpa_cuoi_nam", op="<=", value=2.5)],
        a_label="High", b_label="Low",
    )  # fmt: skip
    made = fill(gpa_question(), gpa_data(), gpa_decisions(groups=by_result))
    stops = {(p.code, p.field) for p in made.problems if p.blocking}
    assert ("COLUMN_FORBIDDEN", "groups") in stops


def test_a_plan_says_when_its_method_cannot_follow_the_weights():
    drawn = [HandedRule(kind="weights", columns=["w"])]
    columns = [*gpa_data().columns, ColumnFact(name="w", role="weight")]
    told = "The data say how the rows were drawn (the weight w)"
    groups = fill(gpa_question(), gpa_data(constraints=drawn, columns=columns), gpa_decisions())
    assert not any(told in x for x in groups.protocol.limits)
    assert "w" in check.columns(groups.protocol)
    assert check.plan(groups.protocol)["survey"]["weight"] == "w"
    assert "drawn (the weight w)" in groups.protocol.estimator.interval
    model = fill(bank_question(), bank_data(constraints=[*bank_data().constraints, *drawn],
                 columns=[*bank_data().columns, columns[-1]]), bank_decisions())  # fmt: skip
    assert any(told in x for x in model.protocol.limits)
    assert "survey" not in check.plan(model.protocol)
