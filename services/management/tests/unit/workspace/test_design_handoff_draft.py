"""A draft of a Hypothesis handoff's design fields reads the handoff and its Data Card."""

from management.workspace.design import draft


def test_a_column_reads_its_role_timing_and_kind():
    outcome = draft._column(
        "churn_next_30d",
        {"meaning": "Churn in the next 30 days"},
        "outcome",
        None,
        None,
        None,
        "predict",
        binary_outcome=True,
    )
    assert (outcome["kind"], outcome["role"], outcome["measured"]) == (
        "binary",
        "outcome",
        "at_outcome",
    )

    late = draft._column("refund", {}, "other", False, 2, "known only after the outcome", "predict")
    assert late["measured"] == "after_time_zero"
    assert late["forbidden_reason"] == "known only after the outcome"
    assert late["meaning"] == "The column refund"

    measure = draft._column("tenure", {"unit": "months"}, "measure", True, 5, None, "predict")
    assert (measure["kind"], measure["role"], measure["measured"]) == (
        "numeric",
        "candidate_predictor",
        "before_time_zero",
    )
    email = draft._column("email", {}, "identifier", True, 600, None, "predict")
    assert (email["kind"], email["role"], email["sensitive"]) == ("id", "id", True)


def test_a_hypothesis_is_drafted_from_the_question_family_and_its_look():
    question = {"family": "predict", "population": "Customers at the snapshot"}
    h = {
        "id": "hypothesis-1",
        "columns": {"target": ["churn_next_30d"], "predictors": ["sessions"]},
        "look": "after",
        "prediction": "AUC improves over the baseline",
        "chain": {"mechanism": "Engagement carries signal."},
    }
    spec = draft._hypothesis(h, question, {}, {"positive_class": "1"})

    assert spec["question_type"] == "predict" and spec["claim"] == "predictive"
    assert spec["contrast"]["kind"] == "models" and "sessions" in spec["contrast"]["text"]
    assert spec["origin"] == {"kind": "exploration"}
    assert spec["direction"] == "increase"
    assert spec["outcome"] == {
        "column": "churn_next_30d",
        "positive_class": "1",
        "horizon": "Within 30 days of the snapshot",
    }


def test_direction_and_horizon_are_read_from_words():
    assert draft._direction("lower GPA with more work", "explore") == "decrease"
    assert draft._direction(None, "explore") == "none"
    assert draft._horizon("score") is None
