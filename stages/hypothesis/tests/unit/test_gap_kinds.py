"""The gap kinds beyond the six of the evidence map: size and shape set by code, and the kinds a
model tags, which must cite a card of the gap."""

from logos_hypothesis import gaps
from logos_hypothesis.evidence.evidence_map import build_map
from logos_hypothesis.evidence.models import (
    Appraisal,
    Card,
    Concept,
    Design,
    Effect,
    GapType,
    Peco,
    Protocol,
)

PROTOCOL = Protocol(
    version=1,
    question="Does tenure relate to satisfaction?",
    peco=Peco(population="developers", exposure="tenure", comparator="none", outcome="sat"),
    exposures=[Concept(key="tenure", label="Tenure", columns=["Tenure"])],
    outcomes=[Concept(key="sat", label="Satisfaction", columns=["JobSat"])],
    inclusion=["empirical"],
    exclusion=["editorial"],
    sources=["openalex"],
    search_strings=["tenure satisfaction"],
    locked=True,
)
CARD = "card-p-0123456789ab"


def cell_gaps(*effects: Effect) -> list[GapType]:
    cards = [Card(card_id=CARD, record_id="p-0123456789ab", effects=list(effects))]
    appraisals = [
        Appraisal(
            card_id=CARD,
            design=Design.cohort,
            risk_of_bias="low",
            population_match=True,
            reason="x",
        )
    ]
    return build_map(PROTOCOL, cards, appraisals, None).cells[0].gaps


def effect(measure: str = "correlation", value: float | None = None) -> Effect:
    return Effect(
        exposure="tenure",
        outcome="sat",
        measure=measure,
        value=value,
        direction="positive",
        quote="a link",
    )


def test_a_cell_with_cards_and_no_effect_number_gets_magnitude_shape_from_code():
    assert GapType.magnitude_shape in cell_gaps(effect(value=None))


def test_a_cell_with_only_a_dichotomised_effect_gets_magnitude_shape():
    assert GapType.magnitude_shape in cell_gaps(effect("odds ratio, above median", 1.4))


def test_positive_control_a_cell_with_an_effect_number_has_no_magnitude_shape():
    assert GapType.magnitude_shape not in cell_gaps(effect("correlation", 0.3))


def test_a_cell_with_no_card_is_empty_not_a_magnitude_gap():
    assert build_map(PROTOCOL, [], [], None).cells[0].gaps == [GapType.no_studies]


def test_a_tag_that_cites_no_card_of_the_gap_is_refused():
    assert gaps.tag_problems([("theory", "")], [CARD]) == [
        "the theory tag must cite the id of a stored card of this gap"
    ]
    assert gaps.tag_problems([("measurement", "card-p-ffffffffffff")], [CARD]) != []


def test_positive_control_a_tag_with_a_card_of_the_gap_is_kept():
    kinds = ["measurement", "heterogeneity", "theory"]
    assert gaps.tag_problems([(k, CARD) for k in kinds], [CARD]) == []


def test_a_kind_set_by_code_cannot_be_tagged_by_a_model():
    assert gaps.tag_problems([("magnitude_shape", CARD)], [CARD]) != []


def test_a_gap_without_an_effect_size_says_so_in_its_line_and_still_ranks():
    cell_ranked = {
        "id": "G1",
        "label": "Tenure x Satisfaction",
        "kind": "replication",
        "studies": 1,
        "student": False,
        "magnitude_shape": True,
    }
    assert "no usable effect size" in gaps.line(cell_ranked) or "no study gives" in (
        gaps.line(cell_ranked).lower()
    )
