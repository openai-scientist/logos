import json
from pathlib import Path

from logos_contract.artifacts import (
    EvidenceArtifact,
    HypothesesArtifact,
)

FIXTURES = Path(__file__).parent / "fixtures"


def _load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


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
