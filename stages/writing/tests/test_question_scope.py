"""A question that asks how well the outcome can be predicted, answered by analyses that measure
no prediction, is a paper that answers another question unless it says so.

RUN-011B asked "how well can dropout be predicted, and does the first semester's record add to
what is known at enrolment?" and its locked analyses estimated log odds ratios adjusted for the
enrolment record."""

from __future__ import annotations

import json

from logos_contract.artifacts import ExperimentResultPackage

from logos_writing.evidence import RECORD_WORDED, question_scope

from .support.data import erp_bytes, f2_regression_bytes

QUESTION = "How well can dropout be predicted at the end of the first semester?"


def _pkg(confirmatory_predicts: bool, exploratory_predicts: bool) -> ExperimentResultPackage:
    data = json.loads(erp_bytes())
    spec = data["protocol"]["specification"]
    spec["question"] = QUESTION
    spec["metrics"].append(
        {
            "metric_id": "lor",
            "name": "log_odds_ratio of dropout",
            "definition": "the log odds ratio of dropout per unit of the exposure",
            "unit": "log odds ratio",
            "direction": "lower",
            "aggregation": "one value",
            "granularity": "rows",
            "primary": False,
            "valid_min": None,
            "valid_max": None,
        }
    )
    for a in spec["analyses"]:
        if a["analysis_class"] == "confirmatory" and not confirmatory_predicts:
            a["metric_id"] = "lor"
        if a["analysis_class"] != "confirmatory" and not exploratory_predicts:
            a["metric_id"] = "lor"
    for c in data["results"]["comparisons"]:
        analysis = next(a for a in spec["analyses"] if a["analysis_id"] == c["analysis_id"])
        c["metric_id"] = analysis["metric_id"]
    return ExperimentResultPackage.model_validate(data)


def test_a_prediction_question_measured_by_a_confirmatory_analysis_owes_nothing():
    assert question_scope(_pkg(confirmatory_predicts=True, exploratory_predicts=True)) is None


def test_a_prediction_question_measured_by_the_error_of_a_regression_owes_nothing():
    # the record asks how well a year grade can be predicted, and its locked analyses compare RMSE
    pkg = ExperimentResultPackage.model_validate(json.loads(f2_regression_bytes()))
    assert question_scope(pkg) is None


def test_a_prediction_question_with_only_exploratory_prediction_cites_it_as_exploratory():
    found = question_scope(_pkg(confirmatory_predicts=False, exploratory_predicts=True))
    assert found is not None and found.kind == "question_scope"
    assert found.section == "limitations" and "exploratory" in found.what
    assert found.requires and all(f"{{{{{k}}}}}" in found.what for k in found.requires[0])


def test_a_prediction_question_nothing_measures_says_it_is_not_answered():
    found = question_scope(_pkg(confirmatory_predicts=False, exploratory_predicts=False))
    assert found is not None and found.requires == []
    assert "does not answer that part of the question" in found.what


def test_a_question_that_asks_no_prediction_owes_nothing():
    pkg = _pkg(confirmatory_predicts=False, exploratory_predicts=False)
    spec = pkg.protocol.specification
    asked = spec.model_copy(update={"question": "Is the grade associated with dropout?"})
    pkg = pkg.model_copy(
        update={"protocol": pkg.protocol.model_copy(update={"specification": asked})}
    )
    if "predict" not in (spec.objective or "").lower():
        assert question_scope(pkg) is None


def test_the_scope_is_worded_from_the_record():
    assert "question_scope" in RECORD_WORDED


def test_the_introduction_says_which_part_of_the_question_the_paper_answers():
    from logos_writing.evidence import build_evidence
    from logos_writing.steps.axis import seed
    from logos_writing.tokens import token_keys

    for explored, said in ((True, "exploratory"), (False, "unanswered")):
        pkg = _pkg(confirmatory_predicts=False, exploratory_predicts=explored)
        st = {s.statement_id: s for s in seed(build_evidence(pkg), [])}
        assert st["Q1"].text == QUESTION  # the question as asked stays as it was
        scope = st["O-scope"]
        assert scope.type == "objective" and said in scope.text
        assert "does not test how well the outcome can be predicted" in scope.text
        assert token_keys(scope.text) == []  # the Introduction names results without values
    pkg = _pkg(confirmatory_predicts=True, exploratory_predicts=True)
    assert "O-scope" not in {s.statement_id for s in seed(build_evidence(pkg), [])}
