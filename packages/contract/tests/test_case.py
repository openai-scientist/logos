import pytest
from pydantic import ValidationError

from logos_contract import Charter, ConsultationRequest, IntentKind, Reference, ResearchCase

INTENT = {"kind": "explain", "text": "Decide which onboarding change to fund next quarter"}
PROBLEM = {"text": "What explains the drop in week-one retention?", "source": "researcher"}


def case(**overrides):
    return ResearchCase.model_validate({"intent": INTENT, "problem": PROBLEM} | overrides)


def test_a_case_needs_a_problem_unless_it_explores_a_dataset():
    with pytest.raises(ValidationError, match="problem is required"):
        ResearchCase.model_validate({"intent": INTENT})
    explore = {"kind": "explore_dataset", "text": "Find questions this survey can answer"}
    draft = ResearchCase.model_validate({"intent": explore, "dataset_version_id": "d1"})
    assert draft.problem is None and draft.status == "draft"


def test_exploring_needs_a_dataset_and_a_settled_case_needs_its_problem():
    explore = {"kind": "explore_dataset", "text": "Find questions this survey can answer"}
    with pytest.raises(ValidationError, match="requires a dataset"):
        ResearchCase.model_validate({"intent": explore})
    with pytest.raises(ValidationError, match="problem is required"):
        ResearchCase.model_validate(
            {"intent": explore, "dataset_version_id": "d1", "status": "settled"}
        )


@pytest.mark.parametrize(
    "field, value",
    [
        ("intent", {"kind": "explain", "text": "short"}),
        ("intent", {"kind": "guess", "text": "Decide which change to fund"}),
        ("constraints", ["   "]),
        ("constraints", ["x"] * 21),
        ("references", [{"citation": "ab"}]),
        ("domains", ["d"] * 11),
        ("context", "x" * 4001),
    ],
)
def test_limits_are_enforced(field, value):
    with pytest.raises(ValidationError):
        case(**{field: value})


def test_reference_doi_is_found_in_a_url_or_text():
    assert Reference(citation="https://doi.org/10.1145/3368089.3409741.").doi == (
        "10.1145/3368089.3409741"
    )
    assert Reference(citation="Smith 2020, doi:10.1000/ABC-12)").doi == "10.1000/abc-12"
    assert Reference(citation="Attention is all you need").doi is None


def test_from_params_reads_only_a_settled_case():
    settled = case(status="settled").model_dump(mode="json")
    assert ResearchCase.from_params({"case": settled}).intent.kind == IntentKind.explain
    with pytest.raises(ValueError, match="missing"):
        ResearchCase.from_params({"topic": "an old style topic"})
    with pytest.raises(ValueError, match="not settled"):
        ResearchCase.from_params({"case": case().model_dump(mode="json")})
    assert ResearchCase.from_params({"case": case().model_dump(mode="json")}, settled=False)
    with pytest.raises(ValueError, match="invalid"):
        ResearchCase.from_params({"case": {"intent": INTENT}})
    short = case().model_dump(mode="json") | {"problem": {"text": "too short"}}
    with pytest.raises(ValueError, match=r"inputs\.params\.case\.problem\.text is invalid"):
        ResearchCase.from_params({"case": short}, settled=False)


def test_the_charter_has_no_field_of_the_researchers_part():
    researcher = {"problem", "intent", "context", "constraints", "references", "domains"}
    assert not researcher & set(Charter.model_fields)
    assert {"question", "motivation"}.isdisjoint(Charter.model_fields)
    # An old charter with a question is read without it: the case's problem is the question.
    old = Charter.model_validate(
        {"question": "Q?", "objectives": ["o"], "success_criteria": ["s"], "constraints": ["c"]}
    )
    assert "question" not in old.model_dump()


def test_consultation_charter_is_the_case_charter():
    charter = Charter(objectives=["o"], success_criteria=["s"])
    assert "topic" not in ConsultationRequest.model_fields
    assert ConsultationRequest.model_fields["case"].is_required()
    assert case(charter=charter.model_dump()).charter == charter


def test_gaps_name_the_empty_optional_parts():
    assert case().gaps() == ["context", "constraints", "references", "domains"]
    full = case(
        context="Mobile app, EU users",
        constraints=["No new data"],
        domains=["hci"],
        references=[{"citation": "10.1000/xyz"}],
    )
    assert full.gaps() == []


def test_clarifications_and_amendments_ride_the_case():
    from datetime import UTC, datetime

    amended = case(
        status="settled",
        version=3,
        clarifications=[{"question": "Which cohort?", "answer": "Users who joined in 2025"}],
        amendments=[
            {
                "version": 3,
                "fields": ["constraints"],
                "reason": "The legal team allowed new data",
                "at": datetime.now(UTC).isoformat(),
            }
        ],
    )
    assert amended.clarifications[0].answer.startswith("Users")
    with pytest.raises(ValidationError):
        case(
            amendments=[
                {
                    "version": 2,
                    "fields": ["context"],
                    "reason": "too short",
                    "at": "2026-10-22T00:00:00Z",
                }
            ]
        )
    with pytest.raises(ValidationError):
        Charter(objectives=["o"], success_criteria=["s"], open_questions=["q"] * 6)
