"""The good side of an outcome column: proposed once, used when the cards agree, else a label."""

from typing import Any

from logos_engine.harness import Actor, Workspace, bound_workspace

from logos_hypothesis.evidence.evidence_map import (
    BuildMapArgs,
    OutcomeSide,
    _NoArgs,
    build_map,
    check_map,
    literature_summary,
    map_tools,
)
from logos_hypothesis.evidence.models import (
    Card,
    Concept,
    Effect,
    EvidenceMap,
    MapCell,
    Peco,
    Protocol,
)
from logos_hypothesis.settings import HypothesisSettings

PROTOCOL = Protocol(
    version=1,
    question="Does remote work change how long developers stay?",
    peco=Peco(population="developers", exposure="remote", comparator="office", outcome="stay"),
    exposures=[Concept(key="remote", label="Remote work", columns=["RemoteWork"])],
    outcomes=[Concept(key="retention", label="Retention", columns=["Retention"])],
    inclusion=["empirical"],
    exclusion=["editorial"],
    sources=["openalex"],
    search_strings=["remote work retention"],
)


def _card(card_id: str, good: str) -> Card:
    effect = Effect(
        exposure="remote",
        outcome="retention",
        measure="odds ratio",
        direction="negative",
        quote="remote work lowered attrition",
        outcome_good=good,
    )
    return Card(card_id=card_id, record_id=card_id, effects=[effect])


#: Studies that measure attrition: a fall of it is good, though the column counts people who stay.
ATTRITION = [_card("a", "down"), _card("b", "down")]


def _cell(sides: dict[str, str] | None, cards: list[Card] = ATTRITION) -> MapCell:
    return build_map(PROTOCOL, cards, [], None, outcome_sides=sides).cells[0]


def test_a_proposal_that_differs_from_the_cards_marks_the_cell_unclear_and_keeps_the_cards_side():
    cell = _cell({"retention": "up"})  # the column counts people who stay; the studies, attrition
    assert cell.direction_unclear
    assert cell.falling_is_good  # the cards' side, as without a proposal


def test_a_differing_proposal_leaves_the_share_in_the_planned_direction_as_without_one():
    cards = [c.model_dump(mode="json") for c in ATTRITION]

    def share(sides: dict[str, str] | None) -> float | None:
        falling = _cell(sides).falling_is_good
        found = literature_summary(cards, "remote", "retention", "< 0", falling_is_good=falling)
        return found["share_in_planned_direction"]

    assert share({"retention": "up"}) == share(None) == 1.0


def test_a_proposal_that_agrees_with_the_cards_leaves_the_cell_as_the_cards_read_it():
    cell = _cell({"retention": "down"})
    assert not cell.direction_unclear
    assert cell.falling_is_good  # positive control: the cards' side is still used


def test_with_no_proposal_the_cell_reads_as_before_the_sides_existed():
    assert _cell(None).falling_is_good
    assert not _cell(None).direction_unclear


def test_a_proposal_with_no_card_side_to_meet_it_changes_nothing():
    cell = _cell({"retention": "up"}, [_card("a", "neither")])
    assert not cell.direction_unclear and not cell.falling_is_good


class _Ctx:
    settings = HypothesisSettings()

    def write(self, name: str, value: Any) -> None:
        pass


def _workspace() -> Workspace:
    ws = Workspace(_Ctx())  # type: ignore[arg-type]
    ws.put("protocol", PROTOCOL.model_dump(mode="json"), Actor.code)
    ws.put("cards", [c.model_dump(mode="json") for c in ATTRITION], Actor.code)
    ws.put("appraisals", [], Actor.code)
    return ws


def _run(ws: Workspace, args: BuildMapArgs) -> Any:
    (tool,) = map_tools()
    with bound_workspace(ws):
        return tool.tool.run(_Ctx(), args)


def test_the_tool_stores_the_proposed_sides_and_the_check_agrees_with_the_build():
    ws = _workspace()
    _run(ws, BuildMapArgs(outcome_sides=[OutcomeSide(outcome="retention", good="up")]))
    assert ws.get("outcome_sides") == {"retention": "up"}
    stored = EvidenceMap.model_validate(ws.get("evidence_map"))
    assert stored.cells[0].direction_unclear
    with bound_workspace(ws):
        assert check_map(ws).ok


def test_a_side_for_a_concept_the_protocol_lacks_is_refused_and_nothing_is_stored():
    ws = _workspace()
    result = _run(ws, BuildMapArgs(outcome_sides=[OutcomeSide(outcome="pay", good="up")]))
    assert "pay" in result["error"]
    assert ws.get("outcome_sides") is None and ws.get("evidence_map") is None


def test_the_first_build_without_a_side_for_every_outcome_is_refused_with_the_way_to_fix_it():
    ws = _workspace()
    result = _run(ws, BuildMapArgs())
    assert "retention" in result["error"] and "outcome_sides" in result["error"]
    assert ws.get("evidence_map") is None


def test_after_the_sides_are_given_a_later_build_needs_none_and_code_builds_without_them():
    ws = _workspace()
    _run(ws, BuildMapArgs(outcome_sides=[OutcomeSide(outcome="retention", good="down")]))
    assert "error" not in _run(ws, BuildMapArgs())  # positive control: the refusal is lifted
    fresh = _workspace()
    assert "error" not in _run(fresh, _NoArgs())  # code's own build proposes no side


def test_a_later_build_with_one_side_keeps_the_stored_side_of_the_other_outcome():
    pay = Concept(key="pay", label="Pay", columns=["Pay"])
    protocol = PROTOCOL.model_copy(update={"outcomes": [*PROTOCOL.outcomes, pay]})
    pay_card = _card("p", "down")
    pay_card.effects[0].outcome = "pay"
    ws = _workspace()
    ws.put("protocol", protocol.model_dump(mode="json"), Actor.code)
    ws.put("cards", [c.model_dump(mode="json") for c in [*ATTRITION, pay_card]], Actor.code)
    both = [OutcomeSide(outcome="retention", good="down"), OutcomeSide(outcome="pay", good="up")]
    _run(ws, BuildMapArgs(outcome_sides=both))
    _run(ws, BuildMapArgs(outcome_sides=[OutcomeSide(outcome="retention", good="down")]))
    assert ws.get("outcome_sides") == {"retention": "down", "pay": "up"}
    cells = {c.outcome: c for c in EvidenceMap.model_validate(ws.get("evidence_map")).cells}
    assert cells["pay"].direction_unclear  # the pay side still meets the cards' opposite side
    assert not cells["retention"].direction_unclear  # positive control: an agreeing side
