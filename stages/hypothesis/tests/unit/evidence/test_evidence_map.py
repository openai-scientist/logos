"""The evidence map: cells, gaps, risk of bias, contribution type, the tool and the check."""

from typing import Any

import pytest
from logos_contract.handoff import ContributionType
from logos_engine.harness import Actor, Workspace, bound_workspace

from logos_hypothesis.evidence.evidence_map import (
    BUILD_MAP,
    _NoArgs,
    build_map,
    cell_for_columns,
    cell_sentence,
    check_map,
    contribution_type,
    gap_reasons,
    literature_summary,
    map_tools,
    measure_family,
    not_read,
    pair_view,
    prior_effect_range,
)
from logos_hypothesis.evidence.models import (
    Appraisal,
    Card,
    Concept,
    Design,
    Effect,
    EvidenceMap,
    GapType,
    MapCell,
    Peco,
    Protocol,
)
from logos_hypothesis.settings import HypothesisSettings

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


def snapshot(columns: tuple[str, ...] = ()) -> dict:
    names = columns or ("RemoteWork", "OrgSize", "JobSat")
    return {"dictionary": [{"column": n} for n in names], "question_map": []}


def cell_of(m: EvidenceMap, exposure: str, outcome: str) -> MapCell:
    return next(c for c in m.cells if (c.exposure, c.outcome) == (exposure, outcome))


# -- build_map ------------------------------------------------------------------------------------


def test_build_map_has_one_cell_per_pair_in_protocol_order_including_empty():
    m = build_map(PROTOCOL, CARDS, APPRAISALS, None)
    assert [(c.exposure, c.outcome) for c in m.cells] == [
        ("remote", "satisfaction"),
        ("remote", "hours"),
        ("size", "satisfaction"),
        ("size", "hours"),
    ]
    empty = cell_of(m, "size", "hours")
    assert (empty.card_ids, empty.study_count, empty.directions) == ([], 0, {})
    assert empty.strongest_design is None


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


def test_build_map_marks_each_gap_type():
    m = build_map(PROTOCOL, CARDS, APPRAISALS, None)
    assert cell_of(m, "size", "hours").gaps == [GapType.no_studies]
    # no card of these fixtures gives an effect number, so every cell with a card has the gap of
    # size and shape
    assert cell_of(m, "remote", "satisfaction").gaps == [
        GapType.conflicting,
        GapType.magnitude_shape,
    ]
    assert cell_of(m, "remote", "hours").gaps == [
        GapType.only_cross_sectional,
        GapType.not_in_this_population,
        GapType.magnitude_shape,
    ]
    assert cell_of(m, "size", "satisfaction").gaps == [GapType.magnitude_shape]


def test_build_map_testable_is_none_without_a_snapshot():
    m = build_map(PROTOCOL, CARDS, APPRAISALS, None)
    assert {c.testable for c in m.cells} == {None}


def test_build_map_testable_needs_the_columns_in_the_dictionary():
    m = build_map(PROTOCOL, CARDS, APPRAISALS, snapshot())
    assert cell_of(m, "remote", "satisfaction").testable is True
    assert cell_of(m, "size", "satisfaction").testable is True
    assert cell_of(m, "remote", "hours").testable is False  # no columns for the outcome

    missing = build_map(PROTOCOL, CARDS, APPRAISALS, snapshot(columns=("RemoteWork",)))
    assert cell_of(missing, "remote", "satisfaction").testable is False


def _with_ceilings(*rows: tuple[str, str, str]) -> dict:
    pairs = [{"exposure": e, "outcome": o, "claim_ceiling": c} for e, o, c in rows]
    return {**snapshot(), "pair_fitness": pairs}


def test_a_cell_the_dataset_stage_can_only_describe_stays_testable():
    rows = _with_ceilings(("RemoteWork", "JobSat", "descriptive"))
    described = build_map(PROTOCOL, CARDS, APPRAISALS, rows)
    # its claim is held at a description later, so the cell is not taken off the map
    assert cell_of(described, "remote", "satisfaction").testable is True
    # positive control: a cell whose columns are not in the dictionary is not testable
    missing = build_map(PROTOCOL, CARDS, APPRAISALS, snapshot(columns=("RemoteWork",)))
    assert cell_of(missing, "remote", "satisfaction").testable is False


# -- contribution type ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("gaps", "expected"),
    [
        ([GapType.no_studies], ContributionType.true_gap),
        ([GapType.conflicting, GapType.only_cross_sectional], ContributionType.conflict_resolution),
        ([GapType.not_in_this_population], ContributionType.extension),
        ([GapType.only_cross_sectional], ContributionType.extension),
        ([], ContributionType.replication),
    ],
)
def test_contribution_type_follows_the_gap_rules(gaps, expected):
    cell = MapCell(exposure="remote", outcome="satisfaction", study_count=1, gaps=gaps)
    assert contribution_type(cell) == expected


# -- tool and check -------------------------------------------------------------------------------


class _Ctx:
    settings = HypothesisSettings()

    def write(self, name: str, value: Any) -> None:
        pass


def workspace(**objects: Any) -> Workspace:
    ws = Workspace(_Ctx())  # type: ignore[arg-type]
    for name, value in objects.items():
        ws.put(name, value, Actor.code)
    return ws


def full_workspace() -> Workspace:
    return workspace(
        protocol=PROTOCOL.model_dump(mode="json"),
        cards=[c.model_dump(mode="json") for c in CARDS],
        appraisals=[a.model_dump(mode="json") for a in APPRAISALS],
    )


def run_tool(ws: Workspace) -> Any:
    (tool,) = map_tools()
    assert tool.action == BUILD_MAP.name
    with bound_workspace(ws):
        return tool.tool.run(_Ctx(), _NoArgs())


def test_build_map_tool_stores_the_map_and_reports_counts_and_gaps():
    ws = full_workspace()
    result = run_tool(ws)
    first = result["cells"][0]
    assert (first["exposure"], first["study_count"], first["gaps"]) == (
        "remote",
        2,
        ["conflicting", "magnitude_shape"],
    )
    assert "pooled_priors" not in result
    assert ws.get("evidence_map") == build_map(PROTOCOL, CARDS, APPRAISALS, None).model_dump(
        mode="json"
    )
    assert ws.get("pooled_priors") is None


@pytest.mark.parametrize("missing", ["protocol", "cards", "appraisals"])
def test_build_map_tool_errors_when_an_input_is_missing(missing):
    objects = {
        "protocol": PROTOCOL.model_dump(mode="json"),
        "cards": [],
        "appraisals": [],
    }
    del objects[missing]
    ws = workspace(**objects)
    result = run_tool(ws)
    assert missing in result["error"]
    assert ws.get("evidence_map") is None


def test_check_map_is_green_after_build_and_red_after_a_tampered_count():
    ws = full_workspace()
    assert not check_map(ws).ok  # not built yet
    run_tool(ws)
    assert check_map(ws).ok
    tampered = ws.get("evidence_map")
    tampered["cells"][2]["study_count"] = 5
    ws.put("evidence_map", tampered, Actor.agent)
    result = check_map(ws)
    assert not result.ok
    assert "size x satisfaction" in result.reason


def test_code_builds_the_map_only_when_cards_and_appraisals_are_final_and_the_map_is_stale(
    monkeypatch,
):
    from logos_engine.harness import CheckResult

    from logos_hypothesis.evidence import evidence_map
    from logos_hypothesis.evidence.evidence_map import build_map_call

    ws = full_workspace()
    final = lambda _: CheckResult(True)  # noqa: E731 - the real checks are tested with the cards
    monkeypatch.setattr(evidence_map, "check_cards", lambda _: CheckResult(False, "no card"))
    monkeypatch.setattr(evidence_map, "check_appraisal", final)
    assert build_map_call(ws) is None  # the cards are not final
    monkeypatch.setattr(evidence_map, "check_cards", final)
    assert build_map_call(ws)[0] == "build_map"
    run_tool(ws)
    assert build_map_call(ws) is None  # built and current
    ws.put("appraisals", [], Actor.agent)
    assert build_map_call(ws) is not None  # the stored map no longer matches


def test_check_map_is_red_when_the_cards_change_after_the_build():
    ws = full_workspace()
    run_tool(ws)
    ws.put(
        "cards",
        [
            c.model_dump(mode="json")
            for c in [*CARDS, card("c5", [effect("size", "hours", "null")])]
        ],
        Actor.agent,
    )
    ws.put(
        "appraisals",
        [a.model_dump(mode="json") for a in [*APPRAISALS, appraisal("c5", Design.cohort)]],
        Actor.agent,
    )
    result = check_map(ws)
    assert not result.ok
    assert "size x hours" in result.reason


# -- conflict share -------------------------------------------------------------------------------


def opposed(positive: int, negative: int) -> list[Card]:
    return [
        card(f"p{i}", [effect("remote", "satisfaction", "positive")]) for i in range(positive)
    ] + [card(f"n{i}", [effect("remote", "satisfaction", "negative")]) for i in range(negative)]


def gaps_of(cards: list[Card], **kw: Any) -> list[GapType]:
    return cell_of(build_map(PROTOCOL, cards, [], None, **kw), "remote", "satisfaction").gaps


def test_one_opposing_card_among_many_is_not_a_conflict():
    assert GapType.conflicting not in gaps_of(opposed(14, 1))  # 1 of 15 is under the 0.2 share


def test_an_opposing_minority_at_the_share_is_a_conflict():
    assert GapType.conflicting in gaps_of(opposed(4, 1))  # 1 of 5 is exactly 0.2
    assert GapType.conflicting in gaps_of(opposed(1, 1))


def test_the_minority_share_comes_from_the_argument():
    assert GapType.conflicting in gaps_of(opposed(14, 1), conflict_minority_share=0.05)
    assert GapType.conflicting not in gaps_of(opposed(1, 1), conflict_minority_share=0.6)


def test_cards_of_one_direction_are_never_a_conflict():
    assert GapType.conflicting not in gaps_of(opposed(3, 0))


def test_two_columns_of_one_concept_that_point_opposite_ways_are_not_a_conflict():
    exposure = Concept(key="remote", label="Remote work", columns=["RemoteWork", "HybridDays"])
    protocol = PROTOCOL.model_copy(update={"exposures": [exposure]})
    cards = [
        card("a", [effect("remote", "satisfaction", "positive", exposure_column="RemoteWork")]),
        card("b", [effect("remote", "satisfaction", "negative", exposure_column="HybridDays")]),
    ]
    gaps = cell_of(build_map(protocol, cards, [], None), "remote", "satisfaction").gaps
    assert GapType.conflicting not in gaps


def test_an_effect_that_names_no_column_cannot_make_a_conflict():
    cards = [
        card("a", [effect("remote", "satisfaction", "positive", exposure_column=None)]),
        card("b", [effect("remote", "satisfaction", "negative", exposure_column=None)]),
    ]
    assert GapType.conflicting not in gaps_of(cards)
    # positive control: the same two cards on one column do conflict
    assert GapType.conflicting in gaps_of(opposed(1, 1))


def test_a_fall_of_a_bad_outcome_agrees_with_a_rise_of_a_good_one():
    agreeing = [
        card("a", [effect("remote", "satisfaction", "positive", outcome_good="up")]),
        card("b", [effect("remote", "satisfaction", "negative", outcome_good="down")]),
    ]
    assert GapType.conflicting not in gaps_of(agreeing)
    built = cell_of(build_map(PROTOCOL, agreeing, [], None), "remote", "satisfaction")
    assert built.directions == {"positive": 2}


def test_a_rise_of_a_bad_outcome_opposes_a_rise_of_a_good_one():
    opposing = [
        card("a", [effect("remote", "satisfaction", "positive", outcome_good="up")]),
        card("b", [effect("remote", "satisfaction", "positive", outcome_good="down")]),
    ]
    assert GapType.conflicting in gaps_of(opposing)


def test_a_descriptive_result_counts_as_no_direction():
    cards = [
        card("a", [effect("remote", "satisfaction", "positive")]),
        card("b", [effect("remote", "satisfaction", "negative", kind="descriptive")]),
    ]
    built = cell_of(build_map(PROTOCOL, cards, [], None), "remote", "satisfaction")
    assert built.directions == {"positive": 1} and built.study_count == 2
    assert GapType.conflicting not in built.gaps


def test_the_conflict_share_counts_only_the_cards_that_point_one_way_or_the_other():
    nulls = [card(f"z{i}", [effect("remote", "satisfaction", "null")]) for i in range(21)]
    # 14 of the 52 signed cards oppose the rest; over all 73 cards it would be under the 0.2 share
    assert GapType.conflicting in gaps_of([*opposed(38, 14), *nulls])


def test_a_conflict_is_not_called_inconsistency_in_the_reasons_of_the_certainty():
    cell = _cell_of(["positive", "positive", "negative"], ["low"] * 3, Design.cohort)
    assert GapType.conflicting in cell.gaps
    assert not any("inconsistency" in r for r in cell.certainty_reasons)
    assert any("opposite directions" in r for r in cell.certainty_reasons)


def test_the_cell_says_when_most_of_its_cards_call_a_fall_good():
    falling = [card("a", [effect("remote", "satisfaction", "positive", outcome_good="down")])]
    rising = [card("a", [effect("remote", "satisfaction", "positive", outcome_good="up")])]
    assert cell_of(build_map(PROTOCOL, falling, [], None), "remote", "satisfaction").falling_is_good
    assert not cell_of(
        build_map(PROTOCOL, rising, [], None), "remote", "satisfaction"
    ).falling_is_good


def test_the_tool_stores_the_minority_share_so_the_check_agrees_with_the_build():
    class Ctx(_Ctx):
        settings = HypothesisSettings(conflict_minority_share=0.5)

    ws = workspace(
        protocol=PROTOCOL.model_dump(mode="json"),
        cards=[c.model_dump(mode="json") for c in opposed(4, 1)],
        appraisals=[],
    )
    (tool,) = map_tools()
    with bound_workspace(ws):
        tool.tool.run(Ctx(), _NoArgs())
    stored = cell_of(EvidenceMap.model_validate(ws.get("evidence_map")), "remote", "satisfaction")
    assert GapType.conflicting not in stored.gaps
    assert check_map(ws).ok


# -- cards without an effect ----------------------------------------------------------------------


def test_a_cell_is_empty_only_when_no_card_could_belong_to_it():
    cards = [*CARDS, card("c9", [])]
    m = build_map(PROTOCOL, cards, APPRAISALS, None)
    assert m.unplaced_card_ids == ["c9"]
    empty = cell_of(m, "size", "hours")
    assert empty.study_count == 0 and empty.gaps == []
    assert cell_of(build_map(PROTOCOL, CARDS, APPRAISALS, None), "size", "hours").gaps == [
        GapType.no_studies
    ]


def test_an_empty_cell_beside_an_unplaced_card_is_not_called_a_true_gap():
    m = build_map(PROTOCOL, [*CARDS, card("c9", [])], APPRAISALS, None)
    empty = cell_of(m, "size", "hours")
    assert empty.gaps == [] and contribution_type(empty) == ContributionType.search_limited


def test_a_cell_with_no_card_and_none_unplaced_is_a_true_gap():
    m = build_map(PROTOCOL, [], [], None)
    assert {tuple(c.gaps) for c in m.cells} == {(GapType.no_studies,)}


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


def test_a_log_of_one_source_at_the_cap_and_one_empty_is_search_limited():
    # The clinic review: OpenAlex filled the page in both rounds, arXiv found nothing.
    log = [
        {"round": r, "query": QUERY, "source": s, "error": "", "hits": h, "limit": 20}
        for r in (1, 2)
        for s, h in (("openalex", 20), ("arxiv", 0))
    ]
    cell = _size_hours(log)
    assert cell.search_capped is True
    assert contribution_type(cell) == ContributionType.search_limited


def test_a_full_page_keeps_an_empty_cell_search_limited_as_the_prompt_and_rules_say():
    # A full page means records exist beyond what the search returned and nobody read them, so
    # the search cannot show that no study exists. The rule table and the prompt say so; the
    # code once read a full page as nothing, and the researcher saw "no prior study".
    log = _log((QUERY, "openalex", ""), (QUERY, "arxiv", ""))
    log[0]["hits"] = log[0]["limit"]
    cell = _size_hours(log)
    assert cell.sources_answered == 2 and cell.search_capped is True
    assert contribution_type(cell) == ContributionType.search_limited
    assert "page of its search was full" in not_read(cell)
    # positive control: the same log one hit below the limit is a true gap
    log[0]["hits"] = log[0]["limit"] - 1
    below = _size_hours(log)
    assert below.search_capped is False and contribution_type(below) == ContributionType.true_gap
    assert not_read(below) == ""


def _screened_cell(screened: set[str]) -> MapCell:
    log = _log((QUERY, "openalex", ""), (QUERY, "arxiv", ""))
    log[0]["record_ids"], log[1]["record_ids"] = ["r-a", "r-b"], ["r-b", "r-c"]
    built = build_map(PROTOCOL, CARDS, APPRAISALS, None, search_log=log, screened=screened)
    return cell_of(built, "size", "hours")


def test_records_returned_and_never_screened_keep_an_empty_cell_search_limited():
    # The search found records for the cell and none was read into the map: that is not a gap of
    # the literature, whatever the number of sources that answered.
    none_read = _screened_cell(set())
    assert none_read.unscreened == 3
    assert contribution_type(none_read) == ContributionType.search_limited
    assert "3 records for it that were never screened" in not_read(none_read)
    one_left = _screened_cell({"r-a", "r-b"})
    assert one_left.unscreened == 1
    assert contribution_type(one_left) == ContributionType.search_limited
    # positive control: every returned record screened (and none placed) is a true gap
    all_read = _screened_cell({"r-a", "r-b", "r-c", "r-other"})
    assert all_read.unscreened == 0
    assert contribution_type(all_read) == ContributionType.true_gap


def test_a_build_without_screening_ids_does_not_count_unscreened_records():
    cell = _size_hours(_log((QUERY, "openalex", ""), (QUERY, "arxiv", "")))
    assert cell.unscreened is None and contribution_type(cell) == ContributionType.true_gap


def _unplaced_card_of(record_id: str) -> Card:
    return Card(card_id=f"card-{record_id}", record_id=record_id, effects=[])


def test_a_card_without_an_effect_keeps_a_cell_open_only_when_its_search_named_the_cell():
    log = _log((QUERY, "openalex", ""), (QUERY, "arxiv", ""))
    log[0]["record_ids"] = ["r-mine"]
    log.append({**log[0], "query": "Remote work and Job satisfaction", "record_ids": ["r-other"]})
    of_cell = _size_hours(log, [*CARDS, _unplaced_card_of("r-mine")])
    assert of_cell.gaps == [] and contribution_type(of_cell) == ContributionType.search_limited
    # the card was found for another cell, so it cannot belong here
    other = _size_hours(log, [*CARDS, _unplaced_card_of("r-other")])
    assert other.gaps == [GapType.no_studies]
    assert contribution_type(other) == ContributionType.true_gap


def test_without_record_ids_in_the_log_any_card_without_an_effect_keeps_the_cell_open():
    log = _log((QUERY, "openalex", ""), (QUERY, "arxiv", ""))
    assert _size_hours(log, [*CARDS, _unplaced_card_of("r-any")]).gaps == []


# -- column pairs ---------------------------------------------------------------------------------

TWO_COLUMNS = PROTOCOL.model_copy(
    update={
        "exposures": [Concept(key="remote", label="Remote work", columns=["RemoteWork", "Hybrid"])],
        "outcomes": [Concept(key="satisfaction", label="Job satisfaction", columns=["JobSat"])],
    }
)


def _on(column: str | None, card_id: str, direction: str = "positive") -> Card:
    return card(card_id, [effect("remote", "satisfaction", direction, exposure_column=column)])


def _pairs(cards: list[Card]) -> dict[tuple[str, str], Any]:
    built = cell_of(build_map(TWO_COLUMNS, cards, [], None), "remote", "satisfaction")
    return {(p.exposure_column, p.outcome_column): p for p in built.pairs}


def test_each_column_pair_of_a_cell_holds_only_the_cards_of_its_column():
    pairs = _pairs([_on("RemoteWork", "a"), _on("Hybrid", "b", "negative")])
    assert list(pairs) == [("RemoteWork", "JobSat"), ("Hybrid", "JobSat")]
    assert pairs[("RemoteWork", "JobSat")].card_ids == ["a"]
    assert pairs[("Hybrid", "JobSat")].directions == {"negative": 1}


def test_a_pair_with_no_card_has_no_studies_unless_a_card_of_the_cell_names_no_column():
    assert _pairs([_on("RemoteWork", "a")])[("Hybrid", "JobSat")].gaps == [GapType.no_studies]
    # a card that names no column may be about this pair, so nobody can call it empty
    named_none = _pairs([_on("RemoteWork", "a"), _on(None, "b")])
    assert named_none[("Hybrid", "JobSat")].gaps == []


def test_a_conflict_is_a_gap_of_its_own_pair_only():
    pairs = _pairs([_on("RemoteWork", "a"), _on("RemoteWork", "b", "negative"), _on("Hybrid", "c")])
    assert GapType.conflicting in pairs[("RemoteWork", "JobSat")].gaps
    assert GapType.conflicting not in pairs[("Hybrid", "JobSat")].gaps


def test_the_view_of_a_pair_counts_its_own_cards_and_keeps_the_search_of_the_cell():
    built = cell_of(
        build_map(TWO_COLUMNS, [_on("RemoteWork", "a")], [], None), "remote", "satisfaction"
    )
    view = pair_view(built, built.pairs[1])
    assert (view.study_count, view.card_ids, view.pairs) == (0, [], [])
    assert view.sources_answered == built.sources_answered


def test_the_cell_of_a_hypothesis_is_the_pair_of_its_columns():
    built = cell_of(
        build_map(TWO_COLUMNS, [_on("RemoteWork", "a")], [], None), "remote", "satisfaction"
    )
    chosen = cell_for_columns(built, {"exposure": ["Hybrid"], "outcome": ["JobSat"]})
    assert chosen.study_count == 0
    assert cell_for_columns(built, {"exposure": ["Other"], "outcome": ["JobSat"]}) is built


@pytest.mark.parametrize(
    ("gaps", "count", "expected"),
    [
        ([GapType.no_studies], 0, ["insufficient"]),
        ([GapType.magnitude_shape], 5, ["insufficient"]),
        ([GapType.high_risk_of_bias], 5, ["biased"]),
        ([GapType.only_cross_sectional], 5, ["biased"]),
        ([GapType.conflicting], 5, ["inconsistent"]),
        ([], 1, ["insufficient", "inconsistent"]),
        ([GapType.not_in_this_population], 5, ["not_right"]),
        ([], 5, []),
    ],
)
def test_the_reason_of_a_gap_follows_the_four_reasons_a_gap_can_have(gaps, count, expected):
    cell = MapCell(exposure="remote", outcome="satisfaction", study_count=count, gaps=gaps)
    assert gap_reasons(cell) == expected


def test_without_a_search_log_the_source_count_is_unknown():
    unknown = _size_hours(None)
    assert unknown.sources_answered is None and unknown.search_capped is None
    assert contribution_type(unknown) == ContributionType.true_gap


# -- risk of bias and population ------------------------------------------------------------------


def test_each_cell_counts_its_cards_by_risk_of_bias_and_the_map_names_the_label():
    levels = {"c1": "low", "c2": "high"}
    appraisals = [
        a.model_copy(update={"risk_of_bias": levels.get(a.card_id, "some_concerns")})
        for a in APPRAISALS
    ]
    m = build_map(PROTOCOL, CARDS, appraisals, None)
    assert cell_of(m, "remote", "satisfaction").risk_of_bias == {"low": 1, "high": 1}
    assert cell_of(m, "size", "hours").risk_of_bias == {}
    assert "not a validated" in m.risk_of_bias_label and "Rapid appraisal" in m.risk_of_bias_label


def test_the_map_reports_the_share_of_cards_whose_population_does_not_match():
    m = build_map(PROTOCOL, CARDS, APPRAISALS, None)  # only c3 mismatches
    assert m.population_mismatch_share == pytest.approx(0.25)
    assert cell_of(m, "remote", "hours").population_mismatch_share == 1.0
    assert cell_of(m, "remote", "satisfaction").population_mismatch_share == 0.0
    assert cell_of(m, "size", "hours").population_mismatch_share is None
    assert build_map(PROTOCOL, CARDS, [], None).population_mismatch_share is None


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
    }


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


def test_a_disagreeing_card_is_unclear_and_an_unread_prediction_has_no_share():
    disagreeing = {
        "card_id": "d",
        "effects": [*_directed("d", "positive")["effects"], *_directed("d", "null")["effects"]],
    }
    found = literature_summary(
        [disagreeing, _directed("m", "mixed")], "remote", "satisfaction", None
    )
    assert found["counts"]["unclear"] == 2
    assert found["share_in_planned_direction"] is None and found["interval"] is None


def _good_side(card_id: str, direction: str, good: str) -> dict[str, Any]:
    card = _directed(card_id, direction)
    card["effects"][0]["outcome_good"] = good
    return card


def test_fewer_deaths_and_better_recovery_count_the_same_way_in_the_summary():
    cards = [_good_side("deaths", "negative", "down"), _good_side("recovery", "positive", "up")]
    found = literature_summary(cards, "remote", "satisfaction", "> 0")
    assert found["counts"]["positive"] == 2 and found["counts"]["negative"] == 0
    assert found["share_in_planned_direction"] == 1.0
    # control: read as the studies measured them, the same two cards split
    raw = [_directed("deaths", "negative"), _directed("recovery", "positive")]
    assert literature_summary(raw, "remote", "satisfaction", "> 0")[
        "share_in_planned_direction"
    ] == pytest.approx(0.5)


def test_where_a_fall_is_good_a_predicted_fall_is_in_the_planned_direction():
    cards = [_good_side("deaths", "negative", "down")]
    good = literature_summary(cards, "remote", "satisfaction", "< 0", falling_is_good=True)
    assert good["share_in_planned_direction"] == 1.0
    # control: without the reading of the cell the prediction points the other way
    plain = literature_summary(cards, "remote", "satisfaction", "< 0")
    assert plain["share_in_planned_direction"] == 0.0


def test_a_card_with_only_a_descriptive_result_is_not_counted_in_the_summary():
    described = _directed("d", "positive")
    described["effects"][0]["kind"] = "descriptive"
    found = literature_summary(
        [described, _directed("p", "positive")], "remote", "satisfaction", "> 0"
    )
    assert found["card_ids"] == ["p"]  # the second card is the control
    assert found["counts"]["positive"] == 1 and found["share_in_planned_direction"] == 1.0


def test_a_p_value_card_gives_a_direction_but_no_size_and_an_odds_ratio_card_gives_one():
    p_only = [_directed("c1", "positive")]
    assert literature_summary(p_only, "remote", "satisfaction", "> 0")["counts"]["positive"] == 1
    assert prior_effect_range(p_only, ["c1"], "remote", "satisfaction") is None
    odds = _numbered("c2", 1.8, "Odds ratio")
    found = prior_effect_range([*p_only, odds], ["c1", "c2"], "remote", "satisfaction")
    assert found == {"measure": "odds ratio", "low": 1.8, "high": 1.8, "card_ids": ["c2"]}


def test_a_measure_outside_the_allow_list_is_unclear_and_never_guessed():
    assert measure_family("Pearson r") == "correlation"
    assert measure_family("Cohen's d") == "standardized mean difference"
    assert measure_family("hazard-ratio") == "hazard ratio"
    for text in ("t statistic", "p-value", "share of respondents", "mean difference"):
        assert measure_family(text) == "unclear"


def test_the_prior_effect_range_leaves_out_an_effect_on_another_column_of_the_concept():
    other = _numbered("c1", 0.9)
    other["effects"][0]["exposure_column"] = "OfficeDays"
    own = _numbered("c2", 0.2)
    own["effects"][0]["exposure_column"] = "RemoteWork"
    unnamed = _numbered("c3", 0.3)
    found = prior_effect_range(
        [other, own, unnamed], ["c1", "c2", "c3"], "remote", "satisfaction", None, ["RemoteWork"]
    )
    assert (found["low"], found["high"], found["card_ids"]) == (0.2, 0.3, ["c2", "c3"])
    # control: without the columns of the hypothesis the other column's number is in the range
    every = prior_effect_range([other, own, unnamed], ["c1", "c2", "c3"], "remote", "satisfaction")
    assert every["high"] == 0.9


def test_the_prior_effect_range_is_none_without_a_quoted_number_for_the_pair():
    assert prior_effect_range([_numbered("c1", None)], ["c1"], "remote", "satisfaction") is None
    assert prior_effect_range([_numbered("c1", 0.1)], ["c1"], "size", "satisfaction") is None
    assert prior_effect_range([_numbered("c1", 0.1)], [], "remote", "satisfaction") is None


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


def test_a_cell_of_all_high_risk_cards_never_reads_as_a_replication():
    clean = _cell_of(["positive"] * 3, ["low"] * 3, Design.cohort)
    risky = _cell_of(["positive"] * 3, ["high"] * 3, Design.cohort)
    assert GapType.high_risk_of_bias not in clean.gaps
    assert contribution_type(clean) is ContributionType.replication
    assert GapType.high_risk_of_bias in risky.gaps
    assert contribution_type(risky) is ContributionType.extension


def test_a_cell_with_some_low_risk_cards_is_not_all_high_risk():
    mixed = _cell_of(["positive"] * 3, ["high", "high", "some_concerns"], Design.cohort)
    assert GapType.high_risk_of_bias not in mixed.gaps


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


def test_a_cell_without_a_study_has_no_certainty():
    built = build_map(PROTOCOL, [], [], None)
    assert all(c.certainty is None and c.certainty_reasons == [] for c in built.cells)


def test_the_cell_sentence_counts_the_high_risk_cards():
    sentence = cell_sentence(_cell_of(["positive"] * 3, ["high", "low", "low"], Design.cohort))
    assert sentence == "certainty at most low; 1 of 3 appraised cards high risk"


def test_a_cell_read_only_from_abstracts_loses_one_level_of_certainty_and_says_so():
    read = [card(f"c{i}", [effect("remote", "satisfaction", "positive")]) for i in range(3)]
    appraisals = [_appraised(c.card_id, "low", Design.rct) for c in read]
    cell = cell_of(build_map(PROTOCOL, read, appraisals, None), "remote", "satisfaction")
    assert cell.certainty == "moderate"
    assert any("abstract" in r for r in cell.certainty_reasons)
    # positive control: the same cards read from the full text keep the level
    full = [c.model_copy(update={"scope": "full_text"}) for c in read]
    kept = cell_of(build_map(PROTOCOL, full, appraisals, None), "remote", "satisfaction")
    assert kept.certainty == "high" and kept.certainty_reasons == []


def test_reading_only_abstracts_is_a_limit_of_the_review_and_not_a_gap_of_a_cell():
    built = build_map(PROTOCOL, CARDS, APPRAISALS, None)
    assert "abstract_only" not in {g.value for c in built.cells for g in c.gaps}
    assert "abstract_only" not in {g.value for g in GapType}


def _judged(card_id: str, verdict: str) -> dict[str, Any]:
    judged = {"effect": 1, "verdict": verdict, "reason": "x"}
    return {"card_id": card_id, "checked": True, "effects": [judged]}


def _remote_satisfaction(ws: Workspace) -> dict[str, Any]:
    cells = ws.get("evidence_map")["cells"]
    return next(c for c in cells if (c["exposure"], c["outcome"]) == ("remote", "satisfaction"))


def test_an_effect_whose_quote_does_not_support_it_places_no_study_in_the_cell():
    ws = full_workspace()
    ws.put("quote_support", [_judged("c1", "no"), _judged("c2", "partial")], Actor.code)
    run_tool(ws)
    cell = _remote_satisfaction(ws)
    assert cell["card_ids"] == ["c2"] and cell["directions"] == {"negative": 1}
    assert "c1" in ws.get("evidence_map")["unplaced_card_ids"]
    assert ws.get("cards")[0]["effects"]  # the card itself keeps its effect
    # positive control: without the judgment the card is in the cell
    plain = full_workspace()
    run_tool(plain)
    assert _remote_satisfaction(plain)["card_ids"] == ["c1", "c2"]
