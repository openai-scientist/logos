"""The choice of gaps: ranked by code, picked by the researcher or taken from the top, the six
sentences of a chosen gap checked, and the hypotheses kept to the chosen cells."""

from typing import Any

from logos_engine.context import Answer
from logos_engine.harness import Actor, Workspace, bound_workspace

from logos_hypothesis import gaps
from logos_hypothesis.evidence.evidence_map import build_map
from logos_hypothesis.evidence.models import (
    Appraisal,
    Card,
    Concept,
    Design,
    Effect,
    Peco,
    Protocol,
)
from logos_hypothesis.hypotheses import (
    ProposeArgs,
    record_hypothesis,
)

CARD = "card-p-0123456789ab"
RECORD = "p-0123456789ab"
PROTOCOL = Protocol(
    version=1,
    question="Does work setting relate to satisfaction?",
    peco=Peco(population="developers", exposure="setting", comparator="office", outcome="outcome"),
    exposures=[
        Concept(key="remote", label="Remote work", columns=["RemoteWork"]),
        Concept(key="size", label="Organisation size", columns=["OrgSize"]),
        Concept(key="tenure", label="Tenure", columns=["Tenure"]),
    ],
    outcomes=[Concept(key="satisfaction", label="Job satisfaction", columns=["JobSat"])],
    inclusion=["empirical"],
    exclusion=["editorial"],
    sources=["openalex"],
    search_strings=["remote work satisfaction"],
    locked=True,
)
# Tenure is in no dictionary row, so its cell is not testable with the dataset.
SNAPSHOT = {
    "id": "snap",
    "version": 1,
    "dictionary": [{"column": c} for c in ("RemoteWork", "OrgSize", "JobSat")],
    "question_map": [],
    # a split with an exploration part: the dataset stage judged leakage
    "split": {"fractions": {"exploration": 0.3, "confirmation": 0.7}},
}
SECOND = "card-p-aaaaaaaaaaaa"


def study(card_id: str, record_id: str, direction: str) -> Card:
    effect = Effect(
        exposure="size",
        outcome="satisfaction",
        measure="correlation",
        direction=direction,
        quote="r",
        exposure_column="OrgSize",
    )
    return Card(card_id=card_id, record_id=record_id, effects=[effect])


# two studies that disagree on the effect of size
CARDS = [study(CARD, RECORD, "negative"), study(SECOND, "p-aaaaaaaaaaaa", "positive")]
APPRAISALS = [
    Appraisal(
        card_id=c.card_id,
        design=Design.cohort,
        risk_of_bias="low",
        population_match=True,
        reason="x",
    )
    for c in CARDS
]


class _Host:
    def write(self, name: str, value: Any) -> None:
        pass


def workspace() -> Workspace:
    ws = Workspace(_Host())  # type: ignore[arg-type]
    ws.put("protocol", PROTOCOL.model_dump(mode="json"), Actor.code)
    ws.put("snapshot", SNAPSHOT, Actor.code)
    ws.put("cards", [c.model_dump(mode="json") for c in CARDS], Actor.code)
    ws.put("records", [{"record_id": RECORD, "title": "t"}], Actor.code)
    cells = build_map(PROTOCOL, CARDS, APPRAISALS, SNAPSHOT).model_dump(mode="json")
    for cell in cells["cells"]:
        if cell["exposure"] == "remote":
            cell["sources_answered"] = 1  # one source answered: too few to call it a gap
    ws.put("evidence_map", cells, Actor.code)
    return ws


def chosen(ws: Workspace, *pairs: tuple[str, str]) -> None:
    ws.put(
        gaps.SELECTED,
        {
            "ids": ["G1"],
            "cells": [{"exposure": e, "outcome": o} for e, o in pairs],
            "confirmed": True,
            "by": "researcher",
        },
        Actor.user,
        answer=Answer(option_id="pick", label="pick", text="", by="researcher", gate_id="gaps"),
    )


def test_gap_candidates_keep_placed_concept_cards_when_the_column_has_no_direct_match():
    ws = workspace()
    indirect = CARDS[1].model_copy(
        update={"effects": [CARDS[1].effects[0].model_copy(update={"exposure_column": None})]}
    )
    built = build_map(
        PROTOCOL,
        [indirect],
        APPRAISALS,
        SNAPSHOT,
        indirect={("size", "satisfaction"): [SECOND]},
    )
    ws.put("evidence_map", built.model_dump(mode="json"), Actor.code)

    ranked = {gap["exposure"]: gap for gap in gaps.candidates(ws)["ranked"]}
    size = ranked["size"]
    assert (size["studies"], size["card_ids"]) == (0, [])
    assert size["concept_only_card_ids"] == [SECOND]
    assert "not_read" not in size
    assert ranked["remote"].get("concept_only_card_ids", []) == []


# -- the six sentences --------------------------------------------------------------------------


def test_a_sentence_of_the_model_holds_no_number():
    assert gaps.anatomy_problems("Run 12 more studies.", "assumed") == [
        "evidence_needed holds a number; write it without one"
    ]
    # positive control: the same sentence in words passes
    assert gaps.anatomy_problems("Run more studies.", "assumed") == []


# -- the hypotheses stay on the chosen cells ----------------------------------------------------


def proposal(exposure: str, column: str, prediction: str = "< 0") -> ProposeArgs:
    return ProposeArgs.model_validate(
        {
            "statement": "Larger organisations have lower satisfaction.",
            "claim_type": "association",
            "exposure": exposure,
            "outcome": "satisfaction",
            "card_ids": [CARD] if exposure == "size" else [],
            "variables": {"exposure": [column], "outcome": ["JobSat"], "covariates": []},
            "draft_estimand": {
                "population": "developers",
                "exposure_contrast": "high versus low",
                "outcome": "satisfaction",
                "summary_measure": "mean difference",
            },
            "prediction": prediction,
            "confounders": [{"name": "age", "card_ids": [CARD]}],
        }
    )


def test_a_hypothesis_on_a_cell_the_researcher_did_not_choose_is_refused():
    ws = workspace()
    chosen(ws, ("size", "satisfaction"))
    with bound_workspace(ws):
        refused = record_hypothesis(ws, proposal("remote", "RemoteWork"))
        assert refused["error"].startswith("the cell remote x satisfaction is not a gap")
        assert "propose on one of: size x satisfaction" in refused["error"]
        assert record_hypothesis(ws, proposal("size", "OrgSize"))["id"] == "H1"


def test_a_gap_keeps_its_id_when_the_map_is_built_again_and_the_order_changes():
    ws = workspace()
    first = gaps.candidates(ws)["ranked"]
    assert len(first) >= 2
    # an earlier build ranked the same cells the other way round
    earlier = [{**g, "id": other["id"]} for g, other in zip(first, first[::-1], strict=True)]
    ws.put(gaps.CANDIDATES, {"ranked": earlier, "left_out": []}, Actor.code)
    again = gaps.candidates(ws)["ranked"]
    assert {g["id"]: (g["exposure"], g["outcome"]) for g in again} == {
        g["id"]: (g["exposure"], g["outcome"]) for g in earlier
    }
