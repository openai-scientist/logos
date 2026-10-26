import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from logos_contract.artifacts import (
    HYPOTHESIS_EVIDENCE,
    HYPOTHESIS_HYPOTHESES,
    Construct,
    EvidenceArtifact,
    HypothesesArtifact,
    Quantity,
)

FIXTURES = Path(__file__).parent / "fixtures"
FALSIFY = {"text": "t", "zone": [None, 0.0], "unit": "SD"}


def _load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def test_schema_ids():
    assert HYPOTHESIS_HYPOTHESES == "hypothesis.hypotheses/v2"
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
    hypothesis = {"id": "H1", "statement": "s", "prediction": "> 0", "falsify": FALSIFY}
    doc = HypothesesArtifact.model_validate({"hypotheses": [hypothesis]})
    assert doc.hypotheses[0].evidence_refs == []
    assert (
        EvidenceArtifact.model_validate({"cards": [{"card_id": "c", "title": "t"}]}).cards[0].year
        is None
    )
    assert EvidenceArtifact.model_validate({"cards": []}).cards == []
    # A stage that ended without a hypothesis publishes an empty set with its gaps.
    assert HypothesesArtifact.model_validate({"hypotheses": []}).hypotheses == []


@pytest.mark.parametrize(
    "model, body",
    [
        (HypothesesArtifact, {}),
        (HypothesesArtifact, {"hypotheses": [{"statement": "s"}]}),
        (HypothesesArtifact, {"hypotheses": [{"id": "H1"}]}),
        (HypothesesArtifact, {"hypotheses": [{"id": "H1", "statement": "s"}]}),
        (
            HypothesesArtifact,
            {"hypotheses": [{"id": "H1", "statement": "s", "prediction": "> 0"}]},
        ),
        (
            HypothesesArtifact,
            {
                "hypotheses": [
                    {"id": "H1", "statement": "s", "prediction": "positive", "falsify": FALSIFY}
                ]
            },
        ),
        (
            HypothesesArtifact,
            {
                "hypotheses": [
                    {
                        "id": "H1",
                        "statement": "s",
                        "prediction": "> 0",
                        "falsify": FALSIFY | {"zone": [1.0]},
                    }
                ]
            },
        ),
        (
            HypothesesArtifact,
            {
                "hypotheses": [
                    {"id": "H1", "statement": "a", "prediction": "> 0", "falsify": FALSIFY},
                    {"id": "H1", "statement": "b", "prediction": "> 0", "falsify": FALSIFY},
                ]
            },
        ),
        (
            HypothesesArtifact,
            {
                "hypotheses": [
                    {
                        "id": "H1",
                        "statement": "s",
                        "prediction": "> 0",
                        "falsify": FALSIFY,
                        "evidence_refs": "c",
                    }
                ]
            },
        ),
        (EvidenceArtifact, {}),
        (EvidenceArtifact, {"cards": [{"title": "t"}]}),
        (EvidenceArtifact, {"cards": [{"card_id": "c"}]}),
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
                    "prediction": "> 0",
                    "falsify": FALSIFY,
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


def test_hypothesis_typed_fields():
    doc = HypothesesArtifact.model_validate(
        {
            "hypotheses": [
                {
                    "id": "H1",
                    "statement": "s",
                    "prediction": "≈ 0",
                    "equivalence_margin": 0.2,
                    "variables": {"outcome": ["Sleep"], "exposure": ["Shift"]},
                    "falsify": FALSIFY | {"zone": [None, None], "within": [-0.2, 0.2]},
                }
            ]
        }
    )
    h = doc.hypotheses[0]
    assert h.variables.covariates == [] and h.falsify.within == [-0.2, 0.2]


@pytest.mark.parametrize(
    "body",
    [
        {"concept": "wellbeing", "variable": None, "fit": "proxy"},
        {"concept": "wellbeing", "variable": "x", "fit": "unmeasured"},
        {"concept": "", "variable": "x", "fit": "direct"},
        {"concept": "wellbeing", "variable": "x", "fit": "maybe"},
    ],
)
def test_construct_unmeasured_iff_no_variable(body):
    with pytest.raises(ValidationError):
        Construct.model_validate(body)


def test_construct_accepts_the_consistent_pairs():
    assert Construct(concept="a", variable="x", fit="proxy").variable == "x"
    assert Construct(concept="a", variable=None, fit="unmeasured").variable is None


def test_hypothesis_defaults_to_association():
    doc = HypothesesArtifact.model_validate(
        {"hypotheses": [{"id": "H1", "statement": "s", "prediction": "> 0", "falsify": FALSIFY}]}
    )
    h = doc.hypotheses[0]
    assert h.claim_type == "association"
    assert h.confounders == [] and h.constructs == []
