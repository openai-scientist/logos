import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from logos_contract.artifacts import (
    HYPOTHESIS_EVIDENCE,
    HYPOTHESIS_HYPOTHESES,
    EvidenceArtifact,
    HypothesesArtifact,
)

FIXTURES = Path(__file__).parent / "fixtures"


def _load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def test_schema_ids():
    assert HYPOTHESIS_HYPOTHESES == "hypothesis.hypotheses/v1"
    assert HYPOTHESIS_EVIDENCE == "hypothesis.evidence/v1"


def test_real_hypotheses_payload_validates_and_keeps_extra_fields():
    doc = HypothesesArtifact.model_validate(_load("hypothesis_hypotheses.json"))
    assert [h.id for h in doc.hypotheses] == ["H1", "H2"]
    assert doc.hypotheses[0].evidence_refs == ["card-p-1", "card-p-2"]
    assert doc.hypotheses[0].model_extra["method"] == "fixed-effects panel regression"


def test_real_evidence_payload_validates_and_refs_resolve():
    hypotheses = HypothesesArtifact.model_validate(_load("hypothesis_hypotheses.json"))
    evidence = EvidenceArtifact.model_validate(_load("hypothesis_evidence.json"))
    cards = {c.card_id for c in evidence.cards}
    assert {r for h in hypotheses.hypotheses for r in h.evidence_refs} <= cards
    assert evidence.cards[1].year is None


def test_minimal_payloads_validate():
    doc = HypothesesArtifact.model_validate({"hypotheses": [{"id": "H1", "statement": "s"}]})
    assert doc.hypotheses[0].evidence_refs == []
    assert (
        EvidenceArtifact.model_validate({"cards": [{"card_id": "c", "title": "t"}]}).cards[0].year
        is None
    )
    assert EvidenceArtifact.model_validate({"cards": []}).cards == []


@pytest.mark.parametrize(
    "model, body",
    [
        (HypothesesArtifact, {}),
        (HypothesesArtifact, {"hypotheses": []}),
        (HypothesesArtifact, {"hypotheses": [{"statement": "s"}]}),
        (HypothesesArtifact, {"hypotheses": [{"id": "H1"}]}),
        (
            HypothesesArtifact,
            {"hypotheses": [{"id": "H1", "statement": "a"}, {"id": "H1", "statement": "b"}]},
        ),
        (
            HypothesesArtifact,
            {"hypotheses": [{"id": "H1", "statement": "s", "evidence_refs": "c"}]},
        ),
        (EvidenceArtifact, {}),
        (EvidenceArtifact, {"cards": [{"title": "t"}]}),
        (EvidenceArtifact, {"cards": [{"card_id": "c"}]}),
    ],
)
def test_invalid_payload_fails(model, body):
    with pytest.raises(ValidationError):
        model.model_validate(body)
