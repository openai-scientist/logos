"""The parts of a statistical analysis plan beyond the core: missing data, balance, unmeasured
confounding, the rows a prediction model needs, the power band, subgroups and the tables."""

from __future__ import annotations

import math
from typing import Any

from fixtures import bank_data, bank_decisions, bank_question, gpa_data
from test_inputs import gpa_input

from logos_design import check, fill
from logos_design import diagnosis as diagnose
from logos_design.fill import Aggregates
from logos_design.inputs import DesignInput, prefilled, question_of, tightened
from logos_design.model import Decisions, MissingPlan
from logos_design.science import e_value


def _gpa(agg: dict[str, Any] | None = None, **decisions: Any):
    parsed = DesignInput.model_validate(gpa_input())
    question = question_of(parsed, "H1")
    data = tightened(gpa_data(), parsed)
    d, _ = prefilled(parsed, "H1", ["mean_difference"])
    d = Decisions.model_validate(
        {**d.model_dump(mode="json"), "sesoi": 0.15, "level": "confirmation", **decisions}
    )
    base = {"n_a": 120, "n_b": 300, "sd": 0.6}
    return fill(question, data, d, aggregates=Aggregates(**{**base, **(agg or {})}))


def _codes(found) -> dict[str, bool]:
    return {p.code: p.blocking for p in found.problems}


# --- missing data ---------------------------------------------------------------------------------


def test_missing_values_are_counted_and_the_mechanism_is_asked_above_five_percent():
    found = _gpa({"missing": {"gpa_cuoi_nam": 0.02, "thu_nhap_gd": 0.12, "nganh": 0.0}})
    m = found.protocol.missing
    assert m is not None and m.largest == 0.12 and m.rows[0].column == "thu_nhap_gd"
    # 88% of the rows are full at worst: every row is read, its blanks drawn many times
    assert m.primary == "multiple_imputation" and check.blanks(found.protocol) == {"impute": 20}
    assert m.sensitivity and m.limit  # the whole rows run beside it; the limit is stated
    few = _gpa({"missing": {"thu_nhap_gd": 0.04, "gpa_cuoi_nam": 0.0}, "complete": 0.96}).protocol
    assert few.missing.primary == "complete_case"
    assert "96.0% of the rows" in few.missing.primary_text
    assert few.missing.sensitivity and check.blanks(few) == {}
    assert any(r.id == "missing_limit" for r in found.protocol.readings)


def test_a_few_missing_values_still_say_which_rows_the_result_speaks_for():
    """Under five percent missing the plan still names its assumption."""
    found = _gpa({"missing": {"gpa_cuoi_nam": 0.02}})
    m = found.protocol.missing
    assert m is not None and m.primary == "complete_case" and not m.sensitivity
    assert m.limit and "2.0%" in m.limit and "unrelated to the outcome" in m.limit


def test_completely_at_random_needs_no_limit_and_missing_not_at_random_adds_a_tipping_point():
    shares = {"missing": {"thu_nhap_gd": 0.12}}
    mcar = _gpa(shares, missing_mechanism="mcar", missing_reason="A form page was lost at random")
    assert mcar.protocol.missing.limit is None
    mnar = _gpa(shares, missing_mechanism="mnar", missing_reason="Low earners skip the question")
    assert any("tipping" in x for x in mnar.protocol.missing.sensitivity)
    assert mnar.protocol.missing.limit


def test_a_comparison_of_models_fills_missing_values_inside_the_folds():
    found = fill(
        bank_question(),
        bank_data(),
        bank_decisions(),
        aggregates=Aggregates(n=400, p_a=0.2, missing={"age": 0.1}, levels={"job": 4}),
    )
    assert found.protocol.missing.primary == "impute_in_fold"


def test_without_the_counts_the_missing_plan_waits():
    found = fill(bank_question(), bank_data(), bank_decisions())
    assert found.protocol.missing.primary == "pending"


def test_blank_cells_nobody_counted_are_drawn_and_said_on_the_page_of_the_plan():
    """Filled with the median, a column with 20% blank left a false effect in 95% of studies."""
    from logos_design.brief import brief
    from logos_design.critique import accepted_limits, critique

    said = "Blank cells were not counted."
    plan = _gpa(None).protocol
    assert plan.adjust_for and check.blanks(plan) == {"impute": 20}
    assert plan.missing.primary == "multiple_imputation"  # the one field recount reads too
    found = critique(plan, "0" * 64, critic_items=[], answers={}, independent=False,
                     model=None, ran=False)  # fmt: skip
    assert next(i.verdict for i in found.items if i.id == "code:missing") == "limit"
    limits = accepted_limits(found)
    assert any(x.startswith(said) for x in limits)
    page = brief(plan.model_copy(update={"critique": found, "limits": limits}))
    assert said in str(page)


def test_a_plan_locked_before_the_blanks_were_counted_keeps_the_median():
    plan = _gpa(None).protocol
    before = plan.model_copy(update={"missing": MissingPlan(primary="pending", primary_text="")})
    assert check.blanks(before) == {"fill_covariates": True}


def test_an_uncounted_prediction_still_says_its_blanks_are_filled_inside_the_folds():
    from logos_design.critique import checklist

    plan = fill(bank_question(), bank_data(), bank_decisions()).protocol
    said = next(i for i in checklist(plan) if i.id == "code:missing")
    assert said.verdict == "limit" and "imputed inside the folds" in said.text
    assert "held equal" not in said.text


# --- balance --------------------------------------------------------------------------------------


def test_the_balance_of_each_adjusted_column_is_shown_the_largest_first():
    far = {"smd": 0.31, "a": "4.1 (SD 1)", "b": "3.8 (SD 1)"}
    found = _gpa({"balance": {"nganh": {"smd": -0.08}, "thu_nhap_gd": far}})
    b = found.protocol.balance
    assert [r.smd for r in b.rows] == [0.31, -0.08] and b.largest == 0.31
    assert "the method's assumptions" in b.text


# --- unmeasured confounding -----------------------------------------------------------------------


def test_the_e_value_follows_vanderweele_and_ding():
    assert math.isclose(e_value(1.5), 1.5 + math.sqrt(1.5 * 0.5))
    assert math.isclose(e_value(0.5), e_value(2.0))  # a protective ratio is inverted


def test_the_e_value_of_the_smallest_difference_is_read_before_any_result():
    p = _gpa().protocol
    e = p.e_value
    assert e is not None and e.at_sesoi is not None
    rr = math.exp(0.91 * 0.15 / 0.6)
    assert math.isclose(e.at_sesoi, round(e_value(rr), 3))
    assert any(r.id == "e_value" for r in p.readings)


def test_a_prediction_has_no_e_value():
    assert fill(bank_question(), bank_data(), bank_decisions()).protocol.e_value is None


# --- the rows a prediction model needs ------------------------------------------------------------


def _bank(n: int, levels: dict[str, int] | None = None, **decisions: Any):
    return fill(
        bank_question(),
        bank_data(),
        bank_decisions(**decisions),
        aggregates=Aggregates(n=n, p_a=0.2, levels=levels or {}),
    )


def test_rileys_criteria_for_a_binary_outcome():
    z = _bank(400).protocol.sample_size
    assert z is not None and len(z.criteria) == 3
    phi = 0.2
    assert z.criteria[2].required == math.ceil((1.96 / 0.05) ** 2 * phi * (1 - phi))
    max_r2 = 1 - (phi**phi * (1 - phi) ** (1 - phi)) ** 2
    assert math.isclose(z.r2, round(0.15 * max_r2, 4))
    assert z.required == max(c.required for c in z.criteria)


def test_more_parameters_need_more_rows_and_too_few_rows_are_named():
    # the bank plan fits one column, age: read as a category of 12 levels it fits 11 parameters
    few = _bank(400).protocol.sample_size
    many = _bank(400, levels={"age": 12}).protocol.sample_size
    assert many.parameters > few.parameters and many.required > few.required
    short = _bank(50).protocol
    (said,) = [r.say for r in short.readings if r.id == "sample_size"]
    assert "50 rows" in said and str(short.sample_size.required) in said
    assert "will overfit" not in short.sample_size.text


# --- the power band -------------------------------------------------------------------------------


def test_the_power_of_a_confirmation_is_a_band_read_from_its_rehearsal():
    common = {"sesoi": 0.02, "alpha": 0.05, "target": 0.8, "margins": [1.0], "comparisons": 2}
    noise = {"se": {"C2-C1": 0.004, "C3-C2": 0.006}, "rows": 100, "sealed_rows": 200}
    one = diagnose.from_rehearsal(noise, **common, multiplicity="holm")
    band = diagnose.from_rehearsal(
        {**noise, "ordered": True}, **common, multiplicity="holm", inflation=2.0
    )
    assert one.se == 0.006 and one.inputs["noisiest"] == "C3-C2" and not one.band
    assert band.power_at_sesoi_low < band.power_at_sesoi == one.power_at_sesoi
    assert [p.margin for p in band.band] == [p.margin for p in band.curve]
    assert "later in time" in band.note
    assert diagnose.from_rehearsal({}, **common, multiplicity="holm") is None


def test_a_comparison_read_on_the_development_rows_claims_no_power():
    found = diagnose.from_twin({"C2": [0.01, -0.02, 0.03]}, alpha=0.05)
    assert found.method == "twin_folds" and "not estimated" in found.note
    assert found.se is found.power_at_sesoi is None and not found.curve


# --- subgroups and tables -------------------------------------------------------------------------


def test_a_subgroup_measured_after_time_zero_is_refused():
    late = _gpa(subgroups=[{"column": "gio_tu_hoc", "reason": "Study hours change the effect"}])
    assert "SUBGROUP_INVALID" in _codes(late)


def test_a_declared_subgroup_is_a_secondary_analysis_with_its_figure_and_table():
    found = _gpa(
        subgroups=[
            {
                "column": "nganh",
                "reason": "Some majors leave more free time",
                "direction": "Larger in STEM",
            }
        ]
    )
    p = found.protocol
    assert "SUBGROUP_INVALID" not in _codes(found)
    g = p.subgroups
    assert g is not None and g.subgroups[0].column == "nganh" and len(g.subgroups[0].credible) == 3
    assert any(r.id == "subgroups" for r in p.readings)
    assert p.figures[-1].key == "subgroups"
    assert [t.title for t in p.tables][-1] == "Subgroups"


def test_the_tables_follow_the_question():
    p = _gpa().protocol
    first = p.tables[0]
    assert first.id == "T1" and first.columns[:2] == ["Working more than 15 h", "Not working"]
    assert set(first.rows) == set(p.adjust_for)
    models = fill(bank_question(), bank_data(), bank_decisions()).protocol.tables
    assert models[0].title == "Characteristics of the rows analysed"


def test_an_adjusted_comparison_estimates_the_standardized_difference():
    """Adjusting for confounders changes the estimand: the standardized difference, not the crude
    one (the skeptic's challenge on a live run), and the plan names how it is computed."""
    p = _gpa().protocol
    assert p.adjust_for and p.estimand is not None
    assert "standardized over" in p.estimand.summary
    assert all(c in p.estimand.summary for c in p.adjust_for)
    est = p.estimator
    assert est is not None and est.name.startswith("Covariate-adjusted")  # a continuous outcome
    assert all(c in est.model for c in p.adjust_for)


def test_the_estimator_names_the_method_execution_runs():
    """REFORMS 5c on a live run: the plan says which registered method computes its estimator."""
    est = _gpa().protocol.estimator
    assert est is not None and est.executed_as and "linear regression" in est.executed_as


def test_a_crude_threshold_comparison_is_named_as_crude():
    """With no covariate the plan names the crude difference, not a standardization,
    and shows every column known before the outcome in both groups."""
    p = _gpa(variables=[]).protocol
    assert not p.adjust_for
    est = p.estimator
    assert est is not None and est.name == "Difference of two means"
    assert "standardiz" not in (est.name + est.contrast).lower()
    assert "Welch" in est.interval and "over the units" in est.interval  # as the harness does
    assert p.tables[0].rows and p.data.outcome not in p.tables[0].rows


def test_the_analytic_diagnosis_shows_the_counts_it_came_from():
    """The power of a comparison is redone from its group sizes and spread."""
    p = _gpa().protocol
    assert p.diagnosis is not None and p.diagnosis.method == "analytic"
    assert p.diagnosis.inputs["n_a"] == 120 and p.diagnosis.inputs["n_b"] == 300
    assert p.diagnosis.inputs["sd"] == 0.6
