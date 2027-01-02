"""The checklist guides the researcher on two faults an outside review found in C01's locked plan:
a hypothesis read only against a constant prediction (beaten by construction), and a one-sided
hypothesis answered by a rule that reads both sides. Both are limits to answer, never blocks."""

from __future__ import annotations

from logos_design import fill
from logos_design.critique import checklist
from logos_design.export import _tuning_said
from tests.fixtures import bank_data, bank_decisions, bank_question


def _bank():
    return fill(bank_question(), bank_data(), bank_decisions()).protocol


def test_a_rule_read_on_both_sides_asks_which_conclusion_answers_a_one_sided_hypothesis():
    items = {i.id: i for i in checklist(_bank())}
    side = items["code:rule-side"]
    assert side.verdict == "limit" and not side.blocking
    assert "one side only" in side.text


def test_a_comparison_only_with_a_constant_prediction_is_a_floor_check():
    p = _bank()
    assert "code:floor" not in {i.id for i in checklist(p)}  # the bank compares real models
    model = p.matrix[0].model_copy(update={"id": "C1", "model": "logistic_regression"})
    constant = p.matrix[0].model_copy(update={"id": "C0", "model": "no_skill", "role": "baseline"})
    floor = p.model_copy(update={"matrix": [constant, model]})
    item = next(i for i in checklist(floor) if i.id == "code:floor")
    assert item.verdict == "limit" and not item.blocking
    assert "floor check" in item.text


def test_the_plan_says_the_grid_each_tuned_model_is_searched_over():
    said = _tuning_said(_bank())
    assert "at most 20 settings" in said and "inner folds" in said
    assert "gradient boosting:" in said
