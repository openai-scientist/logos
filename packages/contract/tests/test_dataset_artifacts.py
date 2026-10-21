import pytest
from pydantic import ValidationError

from logos_contract.artifacts import (
    DATASET_BRIEF,
    DATASET_DATA_CARD,
    DataCard,
    DatasetBrief,
)

SHA = "a" * 64


def _variable(name: str, position: int, **extra) -> dict:
    return {
        "name": name,
        "position": position,
        "type": "string",
        "measure": "nominal",
        "measure_source": "code",
        "summary": {"n_valid": 10, "n_missing": 2},
    } | extra


def _card(**extra) -> dict:
    return {
        "title": "Developer survey 2025",
        "n_rows": 12,
        "n_columns": 3,
        "source": {"filename": "results.zip", "format": "csv", "sha256": SHA, "member": "r.csv"},
        "variables": [
            _variable("ResponseId", 0, kind="identifier", role="none"),
            _variable(
                "JobSat",
                1,
                measure="ordinal",
                values=[
                    {"value": "1"},
                    {"value": "2", "count": 7},
                    {"value": "NA", "missing": True},
                ],
                missing_values=["NA"],
                missing_source="code",
            ),
            _variable("Language", 2, kind="multi_response", delimiter=";"),
        ],
    } | extra


def test_schema_ids():
    assert DATASET_DATA_CARD == "dataset.data_card/v1"
    assert DATASET_BRIEF == "dataset.brief/v1"


def test_card_validates_and_keeps_extra_fields():
    card = DataCard.model_validate(_card(engine_note="kept"))
    assert card.dataset_id == "D1"
    assert card.variable("JobSat").values[2].missing is True
    assert card.variable("missing") is None
    assert card.model_extra["engine_note"] == "kept"


def test_card_rejects_duplicate_names_and_wrong_column_count():
    doubled = _card()
    doubled["variables"][2]["name"] = "JobSat"
    with pytest.raises(ValidationError, match="unique"):
        DataCard.model_validate(doubled)
    with pytest.raises(ValidationError, match="n_columns"):
        DataCard.model_validate(_card(n_columns=4))


def test_multi_response_needs_a_delimiter():
    card = _card()
    card["variables"][2]["delimiter"] = None
    with pytest.raises(ValidationError, match="delimiter"):
        DataCard.model_validate(card)


def test_scale_stored_as_text_needs_the_flag():
    card = _card()
    card["variables"][1] |= {"measure": "scale"}
    with pytest.raises(ValidationError, match="flag"):
        DataCard.model_validate(card)
    card["variables"][1]["flags"] = ["numeric_with_text_codes"]
    assert DataCard.model_validate(card).variable("JobSat").measure == "scale"


def _brief(**objective) -> dict:
    return {
        "data_card_sha256": SHA,
        "objective": {"text": "Does AI tool use relate to job satisfaction?", "source": "proposed"}
        | objective,
        "questions": [
            {
                "id": "Q1",
                "text": "Is daily AI use associated with higher JobSat?",
                "family": "association",
                "outcome": ["JobSat"],
                "predictors": ["AISelect"],
                "covariates": ["WorkExp", "JobSat"],
            }
        ],
    }


def test_brief_ties_the_objective_to_a_question():
    brief = DatasetBrief.model_validate(_brief(question_id="Q1"))
    assert brief.question.id == "Q1"
    assert brief.question.variables == ["JobSat", "AISelect", "WorkExp"]
    assert DatasetBrief.model_validate(_brief()).question is None


def test_brief_rejects_an_unknown_question_and_a_short_objective():
    with pytest.raises(ValidationError, match="unknown question"):
        DatasetBrief.model_validate(_brief(question_id="Q9"))
    with pytest.raises(ValidationError):
        DatasetBrief.model_validate(_brief(text="too short"))


def test_concerns_name_poor_analysis_choices_but_not_unknown_names():
    card = DataCard.model_validate(_card())
    assert card.concerns("ResponseId") == ["ResponseId is identifier, not a variable to analyse"]
    assert card.concerns("Language") == []
    assert card.concerns("Language", as_outcome=True) == [
        "Language is multi-response; use one of its options as the outcome"
    ]
    assert card.concerns("JobSat") == []
    assert card.concerns("missing") == []
