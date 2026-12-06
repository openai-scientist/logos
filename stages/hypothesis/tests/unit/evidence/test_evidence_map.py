"""The evidence map: cells, gaps, risk of bias, contribution type, the tool and the check."""

from typing import Any

import pytest
from logos_contract.handoff import ContributionType

from logos_hypothesis.evidence.evidence_map import (
    build_map,
    contribution_type,
    indirect_card_ids,
    indirect_cards,
    literature_summary,
    placed_effects,
    prior_effect_range,
    related_cards,
)
from logos_hypothesis.evidence.models import (
    Appraisal,
    Card,
    Concept,
    Design,
    Effect,
    EvidenceMap,
    MapCell,
    Peco,
    Protocol,
)

PROTOCOL = Protocol(
    version=1,
    question="Does work setting relate to satisfaction and pay?",
    peco=Peco(population="developers", exposure="setting", comparator="office", outcome="outcomes"),
    exposures=[
        Concept(key="remote", label="Remote work", columns=["RemoteWork"]),
        Concept(key="size", label="Org size", columns=["OrgSize"]),
    ],
    outcomes=[
        Concept(key="satisfaction", label="Job satisfaction", columns=["JobSat"]),
        Concept(key="hours", label="Working hours", columns=[]),
    ],
    inclusion=["empirical"],
    exclusion=["editorial"],
    sources=["openalex"],
    search_strings=["remote work satisfaction"],
)


#: The column each exposure key of the fixtures is measured by.
COLUMN_OF = {"remote": "RemoteWork", "size": "OrgSize"}


def effect(exposure: str, outcome: str, direction: str, **kw: Any) -> Effect:
    kw.setdefault("exposure_column", COLUMN_OF[exposure])
    return Effect(
        exposure=exposure, outcome=outcome, measure="correlation", direction=direction,
        quote="r = 0.1", **kw,
    )  # fmt: skip


def card(card_id: str, effects: list[Effect], scope: str = "abstract") -> Card:
    return Card(card_id=card_id, record_id="r-" + card_id, scope=scope, effects=effects)


def appraisal(card_id: str, design: Design, match: bool = True) -> Appraisal:
    return Appraisal(
        card_id=card_id, design=design, risk_of_bias="low", population_match=match, reason="x"
    )


CARDS = [
    card("c1", [effect("remote", "satisfaction", "positive")], "full_text"),
    card("c2", [effect("remote", "satisfaction", "negative")], "full_text"),
    card(
        "c3",
        [effect("remote", "hours", "positive"), effect("remote", "hours", "negative")],
    ),
    card("c4", [effect("size", "satisfaction", "positive")], "full_text"),
]
APPRAISALS = [
    appraisal("c1", Design.rct),
    appraisal("c2", Design.cohort),
    appraisal("c3", Design.cross_sectional, match=False),
    appraisal("c4", Design.cohort),
]


def cell_of(m: EvidenceMap, exposure: str, outcome: str) -> MapCell:
    return next(c for c in m.cells if (c.exposure, c.outcome) == (exposure, outcome))


# -- build_map ------------------------------------------------------------------------------------


def test_build_map_counts_one_direction_per_card_and_picks_strongest_design():
    m = build_map(PROTOCOL, CARDS, APPRAISALS, None)
    conflict = cell_of(m, "remote", "satisfaction")
    assert conflict.card_ids == ["c1", "c2"]
    assert conflict.study_count == 2
    assert conflict.directions == {"positive": 1, "negative": 1}
    assert conflict.strongest_design == Design.rct
    mixed = cell_of(m, "remote", "hours")
    assert mixed.directions == {"mixed": 1}
    assert mixed.strongest_design == Design.cross_sectional


def _judged(card_id: str, verdict: str) -> dict[str, Any]:
    return {
        "card_id": card_id,
        "checked": True,
        "effects": [{"effect": 1, "verdict": verdict, "reason": "a dose of the exposure"}],
    }


def test_a_card_judged_another_construct_stays_related_and_counts_in_no_vote():
    own = card("c5", [effect("remote", "satisfaction", "positive")])
    # a close construct, not the concept
    other = card("c6", [effect("remote", "satisfaction", "null")])
    unsupported = card("c7", [effect("remote", "satisfaction", "negative")])
    cards = [own, other, unsupported]
    concepts = [_judged("c5", "same"), _judged("c6", "different"), _judged("c7", "different")]
    support = [{"card_id": "c7", "effects": [{"effect": 1, "verdict": "no", "reason": "x"}]}]
    cell = cell_of(
        build_map(
            PROTOCOL,
            placed_effects(cards, support, concepts),
            [],
            None,
            related=related_cards(cards, support, concepts),
        ),
        "remote",
        "satisfaction",
    )
    # a same-concept card is placed as before; the other-construct card is kept, not counted
    assert cell.card_ids == ["c5"] and cell.study_count == 1
    assert cell.directions == {"positive": 1}
    assert cell.related_card_ids == ["c6"]  # c7's quote does not support its claim: not related


def test_an_indirect_effect_is_placed_with_its_label_and_lowers_the_certainty():
    cards = [
        card("c8", [effect("remote", "satisfaction", "positive")]),
        card("c9", [effect("remote", "satisfaction", "positive")]),
        card("c10", [effect("remote", "satisfaction", "negative")]),
    ]
    concepts = [_judged("c8", "indirect"), _judged("c9", "indirect"), _judged("c10", "same")]
    cell = cell_of(
        build_map(
            PROTOCOL,
            placed_effects(cards, None, concepts),
            [appraisal(i, Design.cohort) for i in ("c8", "c9", "c10")],
            None,
            indirect=indirect_cards(cards, None, concepts),
        ),
        "remote",
        "satisfaction",
    )
    assert sorted(cell.card_ids) == ["c10", "c8", "c9"]
    assert cell.study_count == 3 and cell.related_card_ids == []
    assert cell.indirect_card_ids == ["c8", "c9"]
    assert any(r.startswith("indirectness") for r in cell.certainty_reasons)
    # the effect range names the cards as indirect
    assert indirect_card_ids(None, concepts) == {"c8", "c9"}


def _log(*entries: tuple[str, str, str], hits: int = 5, limit: int = 20) -> list[dict[str, Any]]:
    return [
        {"round": 1, "query": query, "source": source, "error": error, "hits": hits, "limit": limit}
        for query, source, error in entries
    ]


def _size_hours(log: list[dict[str, Any]], cards: list[Card] = CARDS) -> MapCell:
    return cell_of(build_map(PROTOCOL, cards, APPRAISALS, None, search_log=log), "size", "hours")


QUERY = "Org size and Working hours"


def test_an_empty_cell_is_a_true_gap_when_two_sources_returned_hits_below_the_limit():
    cell = _size_hours(_log((QUERY, "openalex", ""), (QUERY, "arxiv", "")))
    assert cell.sources_answered == 2 and cell.search_capped is False
    assert contribution_type(cell) == ContributionType.true_gap


def test_an_empty_cell_with_one_working_source_is_search_limited():
    one_failed = _log((QUERY, "openalex", ""), (QUERY, "semantic_scholar", "HTTP 429"))
    other_cell = _log(("Remote work and Job satisfaction", "openalex", ""))
    zero = _log((QUERY, "openalex", ""), (QUERY, "arxiv", ""), hits=0)
    for log, answered in ((one_failed, 1), (other_cell, 0), (zero, 0)):
        cell = _size_hours(log)
        assert cell.sources_answered == answered
        assert contribution_type(cell) == ContributionType.search_limited


def _numbered(card_id: str, value: float | None, measure: str = "Correlation") -> dict[str, Any]:
    effect = {
        "exposure": "remote",
        "outcome": "satisfaction",
        "measure": measure,
        "value": value,
        "direction": "positive",
        "quote": "r",
    }
    return {"card_id": card_id, "effects": [effect]}


def test_the_prior_effect_range_is_the_numbers_the_cited_cards_quote_in_one_measure():
    cards = [
        _numbered("c1", 0.12),
        _numbered("c2", 0.30, "correlation"),
        _numbered("c3", 2.0, "odds ratio"),
        _numbered("c4", 0.9),
        _numbered("c5", None),
    ]
    found = prior_effect_range(cards, ["c1", "c2", "c3", "c5"], "remote", "satisfaction")
    assert found == {
        "measure": "correlation",
        "low": 0.12,
        "high": 0.30,
        "card_ids": ["c1", "c2"],
        "smallest": {"value": 0.12, "card_id": "c1", "indirect": False},
    }
    # the smallest effect keeps the id and the standing of its own card, not of the first card
    swapped = [_numbered("c1", 0.30), _numbered("c2", 0.12)]
    for indirect, own in (({"c2"}, True), ({"c1"}, False)):
        flagged = prior_effect_range(
            swapped, ["c1", "c2"], "remote", "satisfaction", indirect_ids=indirect
        )
        assert flagged is not None and flagged["indirect"] is False
        assert flagged["smallest"] == {"value": 0.12, "card_id": "c2", "indirect": own}


def _directed(card_id: str, direction: str, exposure: str = "remote") -> dict[str, Any]:
    effect = {
        "exposure": exposure,
        "outcome": "satisfaction",
        "measure": "p-value",
        "value": 0.03,
        "direction": direction,
        "quote": "p",
    }
    return {"card_id": card_id, "effects": [effect]}


def test_a_cell_with_seven_positive_two_null_and_one_negative_card_counts_them_with_the_interval():
    cards = [
        *(_directed(f"p{i}", "positive") for i in range(7)),
        *(_directed(f"n{i}", "null") for i in range(2)),
        _directed("neg", "negative"),
        _directed("other", "positive", exposure="size"),
    ]
    found = literature_summary(cards, "remote", "satisfaction", "> 0")
    assert found["counts"] == {"positive": 7, "negative": 1, "null": 2, "unclear": 0}
    assert len(found["card_ids"]) == 10
    assert found["share_in_planned_direction"] == pytest.approx(0.7)
    # Wilson 95% interval of 7 of 10
    assert found["interval"] == pytest.approx([0.3968, 0.8922], abs=1e-3)
    assert literature_summary(cards, "remote", "satisfaction", "< 0")["counts"]["negative"] == 1


# -- the certainty floor and high-risk evidence ---------------------------------------------------


def _appraised(card_id: str, risk: str, design: Design = Design.cohort) -> Appraisal:
    return Appraisal(
        card_id=card_id, design=design, risk_of_bias=risk, population_match=True, reason="x"
    )


def _cell_of(directions: list[str], risks: list[str], design: Design) -> MapCell:
    cards = [
        card(f"c{i}", [effect("remote", "satisfaction", d)], "full_text")
        for i, d in enumerate(directions)
    ]
    appraisals = [_appraised(c.card_id, r, design) for c, r in zip(cards, risks, strict=True)]
    built = build_map(PROTOCOL, cards, appraisals, None)
    return next(c for c in built.cells if (c.exposure, c.outcome) == ("remote", "satisfaction"))


@pytest.mark.parametrize(
    ("directions", "risks", "design", "level", "reasons"),
    [
        # A randomized start is high; three consistent, low-risk studies lose nothing.
        (["positive"] * 3, ["low"] * 3, Design.rct, "high", 0),
        # Two studies are imprecise: one downgrade from high.
        (["positive"] * 2, ["low"] * 2, Design.rct, "moderate", 1),
        # Imprecise and half high risk: two downgrades.
        (["positive"] * 2, ["low", "high"], Design.rct, "low", 2),
        # A cohort starts low; three consistent low-risk studies stay low.
        (["positive"] * 3, ["low"] * 3, Design.cohort, "low", 0),
        # All high risk and a conflict: two downgrades from low, cut at very low.
        (["positive", "positive", "negative"], ["high"] * 3, Design.cohort, "very_low", 2),
    ],
)
def test_the_certainty_ceiling_equals_the_hand_scored_cell(
    directions, risks, design, level, reasons
):
    cell = _cell_of(directions, risks, design)
    assert cell.certainty == level and len(cell.certainty_reasons) == reasons


def test_a_card_worded_on_the_low_end_of_the_exposure_counts_for_the_concept_rising():
    # "high remote work lowers burnout" and "no remote work lowers burnout" disagree on the concept
    high = effect("remote", "satisfaction", "negative", outcome_good="down")
    low = effect("remote", "satisfaction", "negative", outcome_good="down", exposure_low_end=True)
    cards = [card("high", [high]), card("low", [low])]
    built = build_map(PROTOCOL, cards, [appraisal("high", Design.cohort)], None)
    assert cell_of(built, "remote", "satisfaction").directions == {"positive": 1, "negative": 1}


def test_a_cell_whose_outcome_side_the_agent_cannot_name_claims_no_share_in_a_direction():
    cards = [card("c1", [effect("remote", "satisfaction", "negative", outcome_good="down")])]
    appraisals = [appraisal("c1", Design.cohort)]
    for sides, unclear in (({}, False), ({"satisfaction": "neither"}, True)):
        built = build_map(PROTOCOL, cards, appraisals, None, outcome_sides=sides)
        cell = cell_of(built, "remote", "satisfaction")
        assert cell.direction_unclear is unclear
        assert cell.falling_is_good is not unclear
        shown = literature_summary(
            [c.model_dump(mode="json") for c in cards],
            "remote",
            "satisfaction",
            "> 0",
            cell.falling_is_good,
            cell.direction_unclear,
        )
        assert (shown["share_in_planned_direction"] is None) is unclear
