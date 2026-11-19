import pytest

from logos_contract import Charter, IntentKind, ResearchCase

INTENT = {"kind": "explain", "text": "Decide which onboarding change to fund next quarter"}
PROBLEM = {"text": "What explains the drop in week-one retention?", "source": "researcher"}


def case(**overrides):
    return ResearchCase.model_validate({"intent": INTENT, "problem": PROBLEM} | overrides)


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
