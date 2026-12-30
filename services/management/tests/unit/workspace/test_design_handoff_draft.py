"""A draft of a Hypothesis handoff's design fields reads the handoff and its Data Card."""

from types import SimpleNamespace
from uuid import uuid4

import pytest

from management.workspace.design import draft, intake

NONE = frozenset()


@pytest.mark.parametrize("opened", [False, True])
async def test_the_rows_kept_aside_are_counted_as_published_and_known_to_be_opened(
    monkeypatch, opened
):
    version = SimpleNamespace(
        row_count=480, column_names=[], sha256="a",
        source_details={"seal_part": {"method": "random", "seal_id": "s", "confirmation_rows": 96}},
    )  # fmt: skip
    facts = {"seal": {"id": "s", "method": "random", "confirmation_rows": 97, "rows_seen": 0}}
    card = SimpleNamespace(
        payload={"data": {"dataset_version_id": str(uuid4()), "facts": facts}}
    )  # fmt: skip
    asked = []

    async def creation(*_):
        return card

    async def seal_opened(_db, project, seal):
        asked.append((project, seal))
        return opened

    async def get(*_):
        return version

    monkeypatch.setattr(draft.objects, "creation", creation)
    monkeypatch.setattr(draft.design_facts, "seal_opened", seal_opened)
    binding = SimpleNamespace(object_id="h", version=1, workspace_id="w")
    data, _ = await draft._data_part(
        SimpleNamespace(get=get), SimpleNamespace(project_id="p"),
        SimpleNamespace(data_handoff=binding), "predict",
    )  # fmt: skip
    assert data["rows"] == 480
    assert data["sealed"] == {"method": "random", "rows": 96, "opened": opened}
    assert asked == [("p", "s")]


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
    spec = draft._hypothesis(h, question, {}, {"positive_class": "1"}, NONE)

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


def test_the_prediction_shown_is_the_one_the_design_input_uses():
    test = {"supports": "RMSE falls by one point", "direction": "lower"}
    assert draft._prediction({"prediction": "AUC improves", "test": test}) == "AUC improves"
    assert draft._prediction({"prediction": None, "test": test}) == "RMSE falls by one point"
    assert draft._prediction({"test": None}) is None


def test_the_lower_end_of_an_interval_is_not_a_direction():
    text = "For the ranking, the lower paired AUC confidence bound exceeds 0.05"
    assert draft._direction(text, "predict") == "increase"
    assert draft._direction("The upper bound stays below; the error is lower", "x") == "decrease"


def test_a_claim_of_a_small_gain_is_not_read_as_the_gain():
    supports = "Interval for gain minus one entirely below zero"
    small = "Study hours add less than one point of RMSE improvement because they overlap"
    assert draft._direction(supports, "predict", small) == "no_difference"
    assert draft._direction(None, "predict", "Screen time changes the error by less than 1 ms") == (
        "no_difference"
    )
    large = "Adding hours reduces the error by more than one point"
    assert draft._direction("Interval above 1", "predict", large) == "increase"
    rows = "Reaction time is slower for people sleeping less than 6 hours"
    assert draft._direction("the gain exceeds 1", "predict", rows) == "increase"


def _handed(hid, statement, predictors):
    return {"id": hid, "statement": statement, "columns": {"predictors": predictors}}


def test_the_baseline_is_read_from_what_the_statement_compares_with():
    block = ["contract_type", "active_days_last_30d", "support_tickets_last_30d"]
    churn = "The engagement and support block improves ranking over contract alone by 0.05 AUC."
    grades = "Adding weekly study hours to attendance and pretest predicts final scores."
    assert draft._named_baseline(_handed("h", churn, block)) == ["contract_type"]
    assert draft._named_baseline(
        _handed("h", grades, ["study_hours", "attendance", "pretest_score"])
    ) == ["attendance", "pretest_score"]
    assert draft._named_baseline(_handed("h", "Support predicts churn.", block)) == []
    # naming every column says nothing of what is new
    assert draft._named_baseline(_handed("h", churn, ["contract_type"])) == []


def test_a_short_column_name_is_read_like_any_other():
    columns = ["age", "caffeine_cups", "sleep_hours"]
    known = ["age", "caffeine_cups"]
    for statement in (
        "Adding recorded sleep duration to age and caffeine will reduce RMSE by more than 3 ms.",
        "Sleep improves prediction beyond a model with age and caffeine.",
        "Sleep improves prediction over age plus caffeine, because it carries recovery.",
    ):
        assert draft._named_baseline(_handed("h", statement, columns)) == known
    # a unit or a small word of the sentence is not a column
    gain = _handed("h", "Sleep lowers the error by more than 3 ms.", ["reaction_ms", "sleep_hours"])
    assert draft._named_baseline(gain) == []


def test_a_list_with_commas_is_read_to_its_end():
    columns = ["age", "sex", "caffeine_cups", "sleep_hours"]
    known = ["age", "sex", "caffeine_cups"]
    for listed in ("age, sex and caffeine", "age, sex, and caffeine"):
        statement = f"Sleep improves prediction beyond {listed} in unseen people."
        assert draft._named_baseline(_handed("h", statement, columns)) == known
    # what follows the comma is another clause
    for clause in ("and sleep helps most at night", "so sleep adds something of its own"):
        statement = f"The full model improves prediction over age alone, {clause}."
        assert draft._named_baseline(_handed("h", statement, columns)) == ["age"]


def test_the_smaller_models_the_study_names_come_before_its_words():
    h = _handed("h", "Sleep improves prediction over age alone.", ["age", "sex", "sleep_hours"])
    h["test"] = {
        "against": [
            {"id": "a", "label": "Age", "columns": ["age"]},
            {"id": "b", "label": "Age and sex", "columns": ["age", "sex"]},
        ]
    }
    assert draft._named_baseline(h) == ["age", "sex"]


def test_a_rival_hypothesis_takes_the_baseline_of_the_one_that_names_it():
    columns = ["contract_type", "sessions"]
    named = _handed("a", "Sessions improve ranking over contract alone.", columns)
    rival = _handed("b", "Sessions add nothing because they overlap.", columns)
    other = _handed("c", "Sessions add nothing.", ["sessions", "region"])
    document = {"question": {"family": "predict"}, "hypotheses": [named, rival, other]}
    column = ["contract_type"]
    assert draft._baselines(document, NONE) == {"a": column, "b": column, "c": []}
    assert draft._baselines({**document, "question": {"family": "compare"}}, NONE) == {}


def _association(**hypothesis):
    h = {
        "id": "h1",
        "statement": "Study hours are positively associated with exam scores.",
        "look": "after",
        "rival": False,
        "rival_prediction": None,
        "columns": {"x": ["study_hours"], "y": ["exam_score"], "covariates": ["sleep", "absences"]},
        "test": {"supports": "The interval lies above zero."},
        "sesoi": {"value": 1.0, "metric": "points per hour", "source": "The researcher"},
        **hypothesis,
    }
    return h, {"question": {"family": "associate"}, "hypotheses": [h]}


def test_an_association_of_one_amount_is_tested_as_the_association_it_claims():
    """More against less of the column: what ``design_input.build`` compares of an amount."""
    h, document = _association()
    numeric = frozenset({"study_hours"})
    spec = draft._hypothesis(h, document["question"], document, {}, numeric)
    assert (spec["question_type"], spec["claim"]) == ("compare_groups", "associational")
    # said in full: the question may call the column its exposure where the hypothesis says x
    assert spec["contrast"] == {
        "kind": "amount",
        "text": "More against less of study_hours",
        "exposure": {"column": "study_hours"},
    }
    assert spec["outcome"]["column"] == "exam_score"
    assert "sesoi_suggestion" not in spec  # its size is one of the association
    assert not draft.as_prediction(h, document, numeric)
    assert draft._read(h, document, numeric) == ["study_hours"]
    assert draft._baselines(document, numeric) == {}


def test_an_association_is_tested_by_what_it_adds_to_the_columns_held_equal():
    h, document = _association()
    spec = draft._hypothesis(h, document["question"], document, {}, NONE)
    assert (spec["question_type"], spec["claim"]) == ("predict", "predictive")
    assert spec["outcome"]["column"] == "exam_score"  # an exploration lost it
    # points per hour is no size of an error
    assert spec["sesoi_suggestion"] is None
    assert draft._read(h, document, NONE) == ["study_hours", "absences", "sleep"]
    assert draft._baselines(document, NONE) == {"h1": ["absences", "sleep"]}


@pytest.mark.parametrize(
    "changed",
    [
        {"columns": {"x": ["study_hours"], "y": []}},
        {"columns": {"x": ["study_hours"], "y": ["exam_score", "pass"]}},
        # smaller than a size of the association: a prediction has no such size
        {"prediction": "< size"},
    ],
)
def test_an_association_a_prediction_cannot_stand_for_stays_an_exploration(changed):
    h, document = _association(**changed)
    spec = draft._hypothesis(h, document["question"], document, {}, NONE)
    assert spec["question_type"] == "explore" and "outcome" not in spec


def test_an_effect_is_never_read_as_a_prediction():
    h, document = _association()
    document["question"]["family"] = "effect"
    assert not draft.as_prediction(h, document, NONE)


def test_an_association_read_as_a_prediction_keeps_its_size_in_words_and_no_sign():
    h, document = _association()
    model = {
        "id": "h1",
        "question_type": "predict",
        "direction": "decrease",
        "sesoi_suggestion": None,
        "asked": {"claim_kind": "associate", "contrast": "Points per hour", "sesoi": 1.0},
    }
    read = intake._read_as_prediction(model, document)
    assert read["direction"] == "increase"
    assert "sesoi" not in read["asked"]
    assert read["asked"]["contrast"].endswith("(the size that matters there: 1 points per hour)")
    none = intake._read_as_prediction({**model, "direction": "no_difference"}, document)
    assert none["direction"] == "no_difference"
    predicted = {**model, "asked": {"claim_kind": "predict", "sesoi": 1.0}}
    assert intake._read_as_prediction(predicted, document) == predicted
