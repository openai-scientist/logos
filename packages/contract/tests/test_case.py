import pytest

from logos_contract import IntentKind, ResearchCase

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
