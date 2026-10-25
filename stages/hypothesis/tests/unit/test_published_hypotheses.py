"""The published hypotheses carry typed predictions and a falsify zone."""

from __future__ import annotations

import pytest
from logos_contract.artifacts import HypothesesArtifact

from logos_hypothesis import documents
from tests.unit.test_stage_helpers import hypothesis


def published(*items: dict) -> list[dict]:
    doc = documents.hypotheses_document({"hypotheses": list(items)}, None, [])
    return doc["hypotheses"]


@pytest.mark.parametrize(
    ("prediction", "zone"),
    [("> 0", [None, 0.0]), ("< 0", [0.0, None]), ("≠ 0", [0.0, 0.0]), ("≈ 0", [None, None])],
)
def test_published_hypothesis_carries_a_falsify_zone(prediction: str, zone: list) -> None:
    (h,) = published(hypothesis(1, prediction=prediction, equivalence_margin=0.1))
    assert h["falsify"]["zone"] == zone
    assert h["falsify"]["unit"] == "score in SD units"
    assert h["falsify"]["text"].startswith("Wrong if")


def test_negligible_with_a_numeric_margin_has_a_band() -> None:
    (h,) = published(hypothesis(1, prediction="≈ 0", equivalence_margin=0.2))
    assert h["falsify"]["within"] == [-0.2, 0.2] and h["equivalence_margin"] == 0.2


def test_negligible_without_margin_has_no_within() -> None:
    for margin in ("small", None, True):
        (h,) = published(hypothesis(1, prediction="≈ 0", equivalence_margin=margin))
        assert h["falsify"]["within"] is None and h["equivalence_margin"] is None


def test_the_published_set_validates_against_the_contract() -> None:
    doc = documents.hypotheses_document(
        {
            "hypotheses": [
                hypothesis(1, prediction="≠ 0"),
                hypothesis(2, prediction="≈ 0", equivalence_margin="small"),
            ]
        },
        None,
        [],
    )
    documents.validate_hypotheses(doc)
    parsed = HypothesesArtifact.model_validate(doc)
    assert [h.prediction for h in parsed.hypotheses] == ["!= 0", "≈ 0"]
