"""The evidence map: cells, gaps, contribution type, pooled priors, the tool and the check."""

import math
from typing import Any

import pytest
from logos_contract.handoff import ContributionType
from logos_engine.harness import Actor, Workspace, bound_workspace

from logos_hypothesis.evidence.evidence_map import (
    BUILD_MAP,
    _NoArgs,
    build_map,
    check_map,
    contribution_type,
    map_tools,
    pooled_priors,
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


def effect(exposure: str, outcome: str, direction: str, **kw: Any) -> Effect:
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


def snapshot(gap_column: str | None = None, columns: tuple[str, ...] = ()) -> dict:
    names = columns or ("RemoteWork", "OrgSize", "JobSat")
    return {
        "dictionary": [{"column": n} for n in names],
        "question_map": [
            {
                "requirements": [
                    {
                        "requirement": "x",
                        "columns": [gap_column] if gap_column else [],
                        "coverage": "gap",
                    }
                    if gap_column
                    else {"requirement": "y", "columns": ["JobSat"], "coverage": "exact"}
                ]
            }
        ],
    }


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
    assert cell_of(m, "remote", "satisfaction").gaps == [GapType.conflicting]
    assert cell_of(m, "remote", "hours").gaps == [
        GapType.only_cross_sectional,
        GapType.not_in_this_population,
        GapType.abstract_only,
    ]
    assert cell_of(m, "size", "satisfaction").gaps == []


def test_build_map_testable_is_none_without_a_snapshot():
    m = build_map(PROTOCOL, CARDS, APPRAISALS, None)
    assert {c.testable for c in m.cells} == {None}


def test_build_map_testable_needs_columns_in_the_dictionary_and_no_gap_coverage():
    m = build_map(PROTOCOL, CARDS, APPRAISALS, snapshot())
    assert cell_of(m, "remote", "satisfaction").testable is True
    assert cell_of(m, "size", "satisfaction").testable is True
    assert cell_of(m, "remote", "hours").testable is False  # no columns for the outcome

    gap = build_map(PROTOCOL, CARDS, APPRAISALS, snapshot(gap_column="OrgSize"))
    assert cell_of(gap, "size", "satisfaction").testable is False
    assert cell_of(gap, "remote", "satisfaction").testable is True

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
        ([GapType.abstract_only], ContributionType.replication),
        ([], ContributionType.replication),
    ],
)
def test_contribution_type_follows_the_gap_rules(gaps, expected):
    cell = MapCell(exposure="remote", outcome="satisfaction", study_count=1, gaps=gaps)
    assert contribution_type(cell) == expected


# -- pooled priors --------------------------------------------------------------------------------


def pooled_cards(measure: str, rows: list[tuple[float, float, float]]) -> list[Card]:
    return [
        card(
            f"p{i}",
            [
                Effect(
                    exposure="remote",
                    outcome="satisfaction",
                    measure=measure,
                    value=v,
                    ci_low=lo,
                    ci_high=hi,
                    direction="positive",
                    quote="x",
                )  # fmt: skip
            ],
        )
        for i, (v, lo, hi) in enumerate(rows)
    ]


def map_of(cards: list[Card]) -> EvidenceMap:
    return build_map(PROTOCOL, cards, [], None)


def test_pooled_prior_of_mean_differences_weights_by_inverse_variance():
    # Half-widths 1, 1, 0.5 give weights 1, 1, 4 (se = half / 1.959964).
    cards = pooled_cards("mean difference", [(1, 0, 2), (2, 1, 3), (3, 2.5, 3.5)])
    (prior,) = pooled_priors(map_of(cards), cards)
    half = 1 / math.sqrt(6)  # 1 / (1.959964 * sqrt(sum of weights / 1.959964**2))
    assert prior["estimate"] == pytest.approx(2.5)
    assert prior["ci_low"] == pytest.approx(2.5 - half)
    assert prior["ci_high"] == pytest.approx(2.5 + half)
    assert (prior["k"], prior["label"], prior["measure"]) == (3, "exploratory", "mean difference")
    assert (prior["exposure"], prior["outcome"]) == ("remote", "satisfaction")
    assert prior["card_ids"] == ["p0", "p1", "p2"]


def test_pooled_prior_of_odds_ratios_is_computed_on_the_log_scale():
    # Odds ratios 2, 4, 8 with log half-width 0.5 each: equal weights, log mean = ln 4.
    rows = [(v, math.exp(math.log(v) - 0.5), math.exp(math.log(v) + 0.5)) for v in (2, 4, 8)]
    cards = pooled_cards("Odds Ratio", rows)
    (prior,) = pooled_priors(map_of(cards), cards)
    half = 0.5 / math.sqrt(3)
    assert prior["estimate"] == pytest.approx(4.0)
    assert prior["ci_low"] == pytest.approx(4 * math.exp(-half))
    assert prior["ci_high"] == pytest.approx(4 * math.exp(half))


def test_no_prior_with_fewer_than_three_estimates():
    cards = pooled_cards("mean difference", [(1, 0, 2), (2, 1, 3)])
    assert pooled_priors(map_of(cards), cards) == []


def test_estimates_without_an_interval_do_not_count_toward_a_prior():
    cards = pooled_cards("mean difference", [(1, 0, 2), (2, 1, 3)])
    cards.append(card("p9", [effect("remote", "satisfaction", "positive", value=3.0)]))
    assert pooled_priors(map_of(cards), cards) == []


def test_a_study_with_two_estimates_of_one_measure_counts_once():
    cards = pooled_cards("mean difference", [(1, 0, 2), (2, 1, 3)])
    twice = cards[1].model_copy(update={"card_id": "p1b"})
    extra = cards[0].effects[0].model_copy(update={"value": 1.5, "ci_low": 0.5, "ci_high": 2.5})
    cards[0] = cards[0].model_copy(update={"effects": [*cards[0].effects, extra]})
    assert pooled_priors(map_of(cards), cards) == []  # two studies, three estimates: no prior
    cards.append(twice)
    (prior,) = pooled_priors(map_of(cards), cards)
    assert prior["k"] == 3 and prior["card_ids"] == ["p0", "p1", "p1b"]


# -- tool and check -------------------------------------------------------------------------------


class _Ctx:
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
        return tool.tool.run(None, _NoArgs())


def test_build_map_tool_stores_the_map_and_reports_counts_and_gaps():
    ws = full_workspace()
    result = run_tool(ws)
    first = result["cells"][0]
    assert (first["exposure"], first["study_count"], first["gaps"]) == (
        "remote",
        2,
        ["conflicting"],
    )
    assert result["pooled_priors"] == 0
    assert ws.get("evidence_map") == build_map(PROTOCOL, CARDS, APPRAISALS, None).model_dump(
        mode="json"
    )
    assert ws.get("pooled_priors") == []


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
