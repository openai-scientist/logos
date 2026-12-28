"""What a design is refused or warned for, and the rules those problems guard."""

from __future__ import annotations

import pytest

from logos_design import DesignError, Deviation, check, fill, survey
from logos_design.fill import Aggregates
from logos_design.model import (
    ColumnFact,
    Decisions,
    Groups,
    HandedRule,
    LookFact,
    RowFilter,
    Sealed,
)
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


def test_a_question_not_approved_cannot_be_designed():
    with pytest.raises(DesignError) as err:
        fill(bank_question(status="draft"), bank_data(), bank_decisions())
    assert err.value.code == "INPUT_NOT_OFFICIAL"


def test_an_external_question_is_allowed():
    filled = fill(bank_question(status="committed", external=True), bank_data(), bank_decisions())
    assert filled.protocol.question.external is True


def test_an_unpublished_handoff_cannot_be_designed_on():
    with pytest.raises(DesignError) as err:
        fill(bank_question(), bank_data(published=False), bank_decisions())
    assert err.value.code == "INPUT_NOT_OFFICIAL"


def test_an_unknown_handoff_schema_is_refused():
    with pytest.raises(DesignError) as err:
        fill(bank_question(), bank_data(handoff_schema_version="0.9"), bank_decisions())
    assert err.value.code == "VERSION_NOT_SUPPORTED"


def test_a_question_needing_an_outcome_without_one():
    filled = fill(bank_question(), bank_data(outcome=None), bank_decisions(outcome=None))
    assert "DATA_FACT_MISSING" in codes(filled)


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


def test_smote_needs_a_binary_outcome():
    filled = fill(
        bank_question(),
        bank_data(outcome_kind="continuous", positive_class=None),
        bank_decisions(primary_metric="mae"),
    )
    assert "CHOICE_NOT_ALLOWED" in codes(filled)


def test_confirmation_refused_after_the_relation_was_looked_at():
    filled = fill(gpa_question(), gpa_data(looks=[LOOK_ALL]), gpa_decisions())
    assert "LEVEL_ABOVE_CEILING" in codes(filled)
    assert filled.protocol.level == "exploration"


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


def test_spent_sealed_rows_cannot_confirm():
    filled = fill(
        bank_question(looked="after"),
        bank_data(sealed=Sealed(method="by_time", rows=8238, spent=True)),
        bank_decisions(),
    )
    assert filled.protocol.level == "exploration"
    (refused,) = [p for p in filled.problems if p.code == "LEVEL_ABOVE_CEILING"]
    assert refused.blocking and "already opened" in refused.message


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


def test_i_dont_know_gives_a_sign_only_rule_and_a_limit():
    filled = fill(bank_question(), bank_data(), bank_decisions(sesoi=None, sesoi_unknown=True))
    assert filled.protocol.analysis.rule.template == "comparison_sign_only"
    ex08 = next(p for p in filled.problems if p.code == "SMALLEST_DIFFERENCE_MISSING")
    assert ex08.blocking is False
    assert any("interval only" in limit for limit in filled.protocol.limits)
    assert apply(filled.protocol.analysis.rule, 0.001, 0.002) == "better_size_unclear"


def test_a_description_with_too_little_precision_is_filled_and_told():
    agg = Aggregates(n=400, sd=0.6)
    decisions = gpa_decisions(primary_metric="mean", groups=None, variables=[], target=0.03)
    filled = fill(gpa_question(question_type="describe"), gpa_data(), decisions, aggregates=agg)
    told = [p.code for p in filled.problems if p.code in ("PRECISION_TOO_LOW", "POWER_TOO_LOW")]
    assert told == ["PRECISION_TOO_LOW"]


def test_too_little_precision_is_a_limit_the_locked_plan_carries():
    """Bench run 1221-125244-0f94: half-width 5.43 against a smallest difference of 3."""
    from logos_design.critique import accepted_limits, critique, critique_problems

    agg = Aggregates(n_a=30, n_b=30, sd=0.6)
    filled = fill(gpa_question(), gpa_data(), gpa_decisions(), aggregates=agg)
    protocol = filled.protocol
    assert protocol.level == "confirmation"
    assert next(p for p in filled.problems if p.code == "PRECISION_TOO_LOW").blocking is False
    found = critique(
        protocol, "h", critic_items=[], answers={}, independent=True, model="critic", ran=True
    )
    assert "code:precision" not in [p.field for p in critique_problems(found, required=True)]
    (limit,) = [x for x in accepted_limits(found) if "half-width" in x]
    assert "opened once" in limit and "inconclusive" in limit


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


def test_too_few_rows_is_exploration_only():
    filled = fill(gpa_question(), gpa_data(rows=40), gpa_decisions())
    assert filled.protocol.level == "exploration"
    assert next(p for p in filled.problems if p.code == "TOO_FEW_ROWS").blocking is False


def test_sealed_rows_held_by_another_locked_design():
    filled = fill(
        bank_question(looked="after"), bank_data(), bank_decisions(), sealed_held_by_other=True
    )
    assert filled.protocol.level == "exploration"
    (refused,) = [p for p in filled.problems if p.code == "LEVEL_ABOVE_CEILING"]
    assert refused.blocking and "already holds the sealed rows" in refused.message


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


def test_a_deviation_needs_a_reason_of_twenty_characters():
    with pytest.raises(ValueError):
        Deviation(field="validation.origins", standard_value=5, value=8, reason="more")


def test_a_deviation_written_against_an_old_standard_value_is_refused():
    dev = Deviation(
        field="validation.origins",
        standard_value=4,
        value=8,
        reason="Eight campaign months as origins.",
    )
    filled = fill(bank_question(), bank_data(), bank_decisions(), deviations=[dev])
    assert "CHANGED_SINCE_LOADED" in codes(filled)


def test_arms_from_two_factors_are_refused():
    filled = fill(
        bank_question(), bank_data(), bank_decisions(arms=["imbalance:smote", "scaling:standard"])
    )
    assert any(p.code == "DECISION_INVALID" and p.field == "arms" for p in filled.problems)


def test_a_model_comparison_without_the_baseline_gets_it_added():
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


def test_a_limitation_of_the_data_is_a_condition_and_lowers_no_level():
    from logos_design.model import DataLimit

    data = gpa_data(
        columns=[
            c if c.name != "thu_nhap_gd" else ColumnFact(name="thu_nhap_gd", level="exploration")
            for c in gpa_data().columns
        ],
        limitations=[
            DataLimit(id="a", kind="unit_unknown", text="rows may repeat one case"),
            DataLimit(id="b", kind="kept_as_is", text="not used here", columns=["khac"]),
            DataLimit(
                id="c",
                kind="class_outcome_metric",
                text="score it with F1",
                columns=["gpa_cuoi_nam"],
            ),
        ],
    )
    protocol = fill(gpa_question(), data, gpa_decisions()).protocol
    assert protocol.level == "confirmation"
    assert protocol.ceiling.conditions == ["rows may repeat one case"]


def test_clustering_stays_exploration_and_needs_a_stability_target():
    question = gpa_question(question_type="cluster")
    decisions = Decisions(
        level="exploration", primary_metric="stability", features=["gio_lam", "gio_tu_hoc"]
    )
    ok = fill(question, gpa_data(), decisions.model_copy(update={"target": 0.75}))
    assert ok.protocol.validation.scheme == "bootstrap_stability"
    assert ok.protocol.analysis.rule.template == "stability"
    assert len(ok.protocol.matrix) == 10


def test_a_forecast_without_time_order_is_refused():
    question = bank_question(question_type="forecast")
    data = bank_data(constraints=[], outcome_kind="continuous", positive_class=None)
    filled = fill(question, data, bank_decisions(primary_metric="mae", arms=[], horizon=3))
    assert "DATA_FACT_MISSING" in codes(filled)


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


def test_an_outcome_without_a_declared_positive_class():
    filled = fill(
        bank_question(),
        bank_data(outcome_kind="categorical", positive_class=None),
        bank_decisions(),
    )
    problem = next(p for p in filled.problems if p.code == "DATA_FACT_MISSING")
    assert "positive class" in problem.message
    assert not any(p.field == "primary_metric" for p in filled.problems)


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


def test_a_note_to_fix_that_nobody_fixed_is_reported_as_left_as_it_is():
    from logos_design.critique import UNFIXED, accepted_limits
    from logos_design.model import Critique, CritiqueItem

    def item(id_, verdict):
        return CritiqueItem(
            id=id_, source="critic", ref="SAP 27f", text="No threshold is given.",
            verdict=verdict, resolution="limit", reason="Left for later by the team.",
        )  # fmt: skip

    found = Critique(
        plan_hash="x", items=[item("critic:1", "fix"), item("critic:2", "limit")],
        independent=True, model="m",
    )  # fmt: skip
    flaw, limit = accepted_limits(found)
    assert flaw.startswith(UNFIXED) and not limit.startswith(UNFIXED)


def test_groups_cut_by_the_outcome_are_refused():
    by_result = Groups(
        a=[RowFilter(column="gpa_cuoi_nam", op=">", value=2.5)],
        b=[RowFilter(column="gpa_cuoi_nam", op="<=", value=2.5)],
        a_label="High", b_label="Low",
    )  # fmt: skip
    made = fill(gpa_question(), gpa_data(), gpa_decisions(groups=by_result))
    stops = {(p.code, p.field) for p in made.problems if p.blocking}
    assert ("COLUMN_FORBIDDEN", "groups") in stops


def _filters(*said):
    return [RowFilter(column=c, op=op, value=v) for c, op, v in said]


@pytest.mark.parametrize(("a", "b"), [
    (_filters(("nganh", "==", "x"), ("gio_lam", ">", 3)),
     _filters(("nganh", "==", "y"), ("gio_lam", ">", 3))),
    (_filters(("gio_lam", ">=", 0), ("gio_lam", "<", 5)),
     _filters(("gio_lam", ">=", 5), ("gio_lam", "<", 20))),
])  # fmt: skip
def test_groups_on_two_columns_or_ranges_can_be_confirmed(a, b):
    groups = Groups(a=a, b=b, a_label="A", b_label="B")
    plain = fill(gpa_question(), gpa_data(), gpa_decisions())
    assert codes(fill(gpa_question(), gpa_data(), gpa_decisions(groups=groups))) == codes(plain)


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
    assert survey.not_done(groups.protocol, "Difference of the two means or shares; interval x")
    assert survey.not_done(groups.protocol, "Mean; each row weighted by w; interval x") is None


def test_a_rehearsal_is_judged_with_the_uncertainty_of_its_draws():
    assert check.too_sure({"missed": 0.10, "draws": 200})  # one of 14% to 18% by chance
    assert not check.too_sure({"missed": 0.07, "draws": 200})
    assert not check.too_sure({"missed": 0.10, "draws": 40})
    assert not check.too_sure({"missed": None, "draws": 12})
