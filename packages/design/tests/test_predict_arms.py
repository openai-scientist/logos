"""A prediction that names the models it compares runs those models only: the estimand Question
approved is the one the dry run and Execution run."""

from __future__ import annotations

from logos_execution.plan import pairs

from logos_design import fill
from tests.fixtures import bank_data, bank_decisions, bank_question


def _filled(arms):
    return fill(bank_question(question_type="predict"), bank_data(), bank_decisions(arms=arms))


def test_named_models_are_the_matrix_and_each_is_read_against_the_constant():
    protocol = _filled(["logistic_regression", "constant"]).protocol
    assert [(c.model, c.role) for c in protocol.matrix] == [
        ("constant", "baseline"),
        ("logistic_regression", "compared"),
    ]
    assert pairs(protocol) == [("C2", "C1")]


def test_a_prediction_without_arms_keeps_the_standard_menu():
    models = [c.model for c in _filled([]).protocol.matrix]
    assert models == ["logistic_regression", "random_forest", "gradient_boosting"]


def test_a_prediction_refuses_an_unknown_arm_or_one_that_is_not_a_model():
    for arms in (["constant", "no_such_model"], ["imbalance:none", "imbalance:smote"]):
        assert any(
            p.code == "DECISION_INVALID" and p.field == "arms" for p in _filled(arms).problems
        )


def test_one_model_is_read_against_the_baseline():
    filled = _filled(["random_forest"])
    assert not [p for p in filled.problems if p.field == "arms"]
    assert pairs(filled.protocol) == [("C2", "C1")]
    assert [c.model for c in filled.protocol.matrix] == ["logistic_regression", "random_forest"]
    alone = _filled(["logistic_regression"]).protocol
    assert [c.model for c in alone.matrix] == ["constant", "logistic_regression"]
