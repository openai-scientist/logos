"""The parts of a statistical analysis plan beyond the core: missing data, balance, unmeasured
confounding, the rows a prediction model needs, the power band, subgroups and the tables."""

from __future__ import annotations

import math
from typing import Any

import pytest
from fixtures import bank_data, bank_decisions, bank_question, gpa_data
from test_inputs import gpa_input

from logos_design import check, fill, precision
from logos_design.fill import Aggregates
from logos_design.inputs import DesignInput, prefilled, question_of, tightened
from logos_design.model import Decisions
from logos_design.science import LEVELS, e_value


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


def test_a_comparison_of_models_fills_missing_values_inside_the_folds():
    found = fill(
        bank_question(),
        bank_data(),
        bank_decisions(),
        aggregates=Aggregates(n=400, p_a=0.2, missing={"age": 0.1}, levels={"job": 4}),
    )
    assert found.protocol.missing.primary == "impute_in_fold"


# --- unmeasured confounding -----------------------------------------------------------------------


def test_the_e_value_follows_vanderweele_and_ding():
    assert math.isclose(e_value(1.5), 1.5 + math.sqrt(1.5 * 0.5))
    assert math.isclose(e_value(0.5), e_value(2.0))  # a protective ratio is inverted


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


# --- subgroups and tables -------------------------------------------------------------------------


def test_a_subgroup_measured_after_time_zero_is_refused():
    late = _gpa(subgroups=[{"column": "gio_tu_hoc", "reason": "Study hours change the effect"}])
    assert "SUBGROUP_INVALID" in _codes(late)


def test_a_plan_that_keeps_no_row_aside_promises_nothing_on_such_rows():
    """Two models are compared apart in levels on the sealed rows alone."""
    for data, kept in ((bank_data(), True), (bank_data(sealed=None), False)):
        level = {} if kept else {"level": "exploration"}
        plan = fill(
            bank_question(), data,
            bank_decisions(subgroups=[{"column": "age", "reason": "Older clients"}], **level),
            aggregates=Aggregates(n=4000, p_a=0.2, levels={}, missing={"age": 0.1}),
        ).protocol  # fmt: skip
        said = plan.subgroups.subgroups[0].test + " ".join(plan.missing.sensitivity)
        assert ("compared apart on the rows" in said, "this plan keeps none" in said) == (
            kept, not kept)  # fmt: skip


@pytest.mark.parametrize("values", [30, 31])
def test_a_subgroup_of_too_many_values_is_told_while_it_can_still_be_changed(values):
    """The run reads none of its levels, which was found only once the plan had been locked."""
    for file, body in check.sandbox_files().items():
        if file in ("harness.py", "score.py"):
            assert f"\nLEVELS = {LEVELS}\n".encode() in body.replace(b"\r\n", b"\n")
    made = _gpa({"subgroup_levels": {"nam_hoc": values}},
                subgroups=[{"column": "nam_hoc", "reason": "They may work less"}])  # fmt: skip
    many = values > LEVELS
    assert _codes(made).get("SUBGROUP_INVALID") is (False if many else None)
    assert ("takes 31 values" in made.protocol.subgroups.subgroups[0].test) == many


def test_the_sandbox_gets_the_column_of_a_declared_subgroup():
    """A run on real data would stop on it: the plan named a column nothing else of it reads."""
    held = _gpa(subgroups=[{"column": "nam_hoc", "reason": "Older students may work less"}])
    assert "nam_hoc" not in held.protocol.adjust_for
    assert "nam_hoc" in check.columns(held.protocol)


@pytest.mark.parametrize("groups", [
    lambda effect: precision.mean_difference(1.0, 100, 100, design_effect=effect),
    lambda effect: precision.risk_difference(100, 100, design_effect=effect),
    lambda effect: precision.mean(1.0, 100, effect),
    lambda effect: precision.proportion(100, design_effect=effect),
])  # fmt: skip
def test_rows_that_repeat_their_units_promise_a_wider_interval(groups):
    """A design effect of 4 leaves a quarter of the information: twice the half-width."""
    assert groups(4.0) == pytest.approx(2 * groups(1.0))
