import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from logos_contract.artifacts import (
    HYPOTHESIS_EVIDENCE,
    HYPOTHESIS_HYPOTHESES,
    EvidenceArtifact,
    HypothesesArtifact,
    Quantity,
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
    assert EvidenceArtifact.model_validate({"cards": []}).gaps == []
    assert doc.hypotheses[0].gap_id is None


def test_a_gap_names_the_cards_it_rests_on_and_the_hypotheses_narrowing_it():
    evidence = EvidenceArtifact.model_validate(
        {
            "cards": [{"card_id": "c", "title": "t"}],
            "gaps": [{"gap_id": "G2", "text": "open", "card_ids": ["c"], "hypothesis_ids": ["H1"]}],
        }
    )
    assert evidence.gaps[0].card_ids == ["c"] and evidence.gaps[0].hypothesis_ids == ["H1"]
    doc = HypothesesArtifact.model_validate(
        {"hypotheses": [{"id": "H1", "statement": "s", "gap_id": "G2"}]}
    )
    assert doc.hypotheses[0].gap_id == "G2"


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
        (
            EvidenceArtifact,
            {
                "cards": [{"card_id": "c", "title": "t"}],
                "gaps": [{"gap_id": "G1", "text": "open", "card_ids": ["missing"]}],
            },
        ),
        (EvidenceArtifact, {"cards": [], "gaps": [{"gap_id": "G1", "text": ""}]}),
    ],
)
def test_invalid_payload_fails(model, body):
    with pytest.raises(ValidationError):
        model.model_validate(body)


def test_quantities_default_to_empty_and_validate():
    old = HypothesesArtifact.model_validate(_load("hypothesis_hypotheses.json"))
    assert old.hypotheses[0].quantities == []
    doc = HypothesesArtifact.model_validate(
        {
            "hypotheses": [
                {
                    "id": "H1",
                    "statement": "s",
                    "quantities": [
                        {"name": "k", "value": "60", "provenance": "source", "ref": "card-p-1"},
                        {"name": "m", "value": "0.2", "unit": "SD", "provenance": "calculated"},
                        {
                            "name": "margin",
                            "value": "20%",
                            "provenance": "chosen",
                            "why": "smallest effect worth acting on",
                        },
                    ],
                }
            ]
        }
    )
    assert [q.provenance for q in doc.hypotheses[0].quantities] == [
        "source",
        "calculated",
        "chosen",
    ]


@pytest.mark.parametrize(
    "body",
    [
        {"name": "k", "value": "60", "provenance": "source"},
        {"name": "k", "value": "60", "provenance": "source", "ref": " "},
        {"name": "k", "value": "60", "provenance": "chosen"},
        {"name": "k", "value": "60", "provenance": "chosen", "why": "three short words"},
        {"name": "k", "value": "60", "provenance": "guessed"},
        {"name": "k", "provenance": "calculated"},
    ],
)
def test_invalid_quantity_fails(body):
    with pytest.raises(ValidationError):
        Quantity.model_validate(body)
