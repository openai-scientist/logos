"""The published artifacts built from a small review workspace."""

from typing import Any

import pytest
from logos_contract.artifacts.hypothesis import EvidenceArtifact, HypothesesArtifact
from logos_contract.handoff import (
    DatasetSnapshot,
    HypothesisEntry,
    HypothesisSet,
    LiteratureBase,
    content_hash,
)
from logos_engine.harness import Actor, Workspace

from logos_hypothesis.evidence.evidence_map import build_map
from logos_hypothesis.evidence.models import (
    Appraisal,
    Card,
    Concept,
    Design,
    Effect,
    EvidenceMap,
    ExclusionReason,
    Peco,
    Prisma,
    Protocol,
    Quoted,
    Record,
    Screening,
    ScreeningDecision,
    SearchEntry,
)
from logos_hypothesis.evidence.search import check_prisma
from logos_hypothesis.handoff import (
    build_evidence,
    build_hypotheses,
    build_hypothesis_set,
    build_literature_base,
)
from logos_hypothesis.hypotheses import ProposeArgs, check_selected_set, record_hypothesis

PROTOCOL = Protocol(
    version=2,
    question="Does work setting relate to satisfaction?",
    peco=Peco(population="developers", exposure="setting", comparator="office", outcome="outcome"),
    exposures=[Concept(key="remote", label="Remote work", columns=["RemoteWork"])],
    outcomes=[
        Concept(key="satisfaction", label="Job satisfaction", columns=["JobSat"]),
        Concept(key="pay", label="Pay", columns=["Pay"]),
    ],
    inclusion=["empirical"],
    exclusion=["editorial"],
    sources=["openalex"],
    search_strings=["remote work satisfaction"],
    locked=True,
)
SNAPSHOT = {
    "id": "snap",
    "version": 1,
    "fitness": "fit",
    "dictionary": [
        {"column": "RemoteWork"},
        {"column": "JobSat"},
        {"column": "Pay"},
        {"column": "Age", "role": "covariate"},
    ],
}


class _Ctx:
    def write(self, name: str, value: Any) -> None:
        return None


def _record(record_id: str, title: str, year: int = 2020) -> Record:
    return Record(
        record_id=record_id,
        title=title,
        abstract=f"Abstract of {title}. Remote work and satisfaction were related.",
        year=year,
        doi=f"10.1/{record_id}",
        found_in_round=1,
    )


def _effect(outcome: str, direction: str) -> Effect:
    return Effect(
        exposure="remote",
        outcome=outcome,
        measure="correlation",
        direction=direction,
        quote="were related",
        exposure_column="RemoteWork",
    )


def _screening(record_id: str, include: bool) -> Screening:
    reason = None if include else ExclusionReason.wrong_design
    decision = ScreeningDecision(
        record_id=record_id, screener="first", include=include, score=0.9, reason=reason
    )
    return Screening(
        record_id=record_id,
        decisions=[decision],
        near_threshold=False,
        include=include,
        reason=reason,
    )


RECORDS = [
    _record("p-1", "Alpha {study}"),
    _record("p-2", "Beta study", 0),
    _record("p-3", "Gamma"),
]
CARDS = [
    Card(
        card_id="card-p-1",
        record_id="p-1",
        population=Quoted(value="developers", quote="Remote work"),
        effects=[_effect("satisfaction", "positive")],
    ),
    Card(card_id="card-p-2", record_id="p-2", effects=[_effect("satisfaction", "negative")]),
]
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


def workspace(snapshot: dict | None = SNAPSHOT) -> Workspace:
    ws = Workspace(_Ctx())  # type: ignore[arg-type]
    put = ws.put
    put("protocol", PROTOCOL.model_dump(mode="json"), Actor.code)
    if snapshot is not None:
        put("snapshot", snapshot, Actor.code)
    log = [SearchEntry(round=1, query="q", source="openalex", date="2026-01-01", hits=4)]
    put("search_log", [e.model_dump(mode="json") for e in log], Actor.code)
    put("records", [r.model_dump(mode="json") for r in RECORDS], Actor.code)
    screening = [_screening("p-1", True), _screening("p-2", True), _screening("p-3", False)]
    put("screening", [s.model_dump(mode="json") for s in screening], Actor.code)
    put("cards", [c.model_dump(mode="json") for c in CARDS], Actor.code)
    put("appraisals", [a.model_dump(mode="json") for a in APPRAISALS], Actor.code)
    evidence_map = build_map(PROTOCOL, CARDS, APPRAISALS, snapshot)
    put("evidence_map", evidence_map.model_dump(mode="json"), Actor.code)
    return ws


def args(**over: Any) -> ProposeArgs:
    base: dict[str, Any] = {
        "statement": "Remote developers report higher job satisfaction.",
        "claim_type": "association",
        "exposure": "remote",
        "outcome": "satisfaction",
        "card_ids": ["card-p-1", "card-p-2"],
        "variables": {"exposure": ["RemoteWork"], "outcome": ["JobSat"], "covariates": ["Age"]},
        "draft_estimand": {
            "population": "employed developers",
            "exposure_contrast": "remote versus on site",
            "outcome": "job satisfaction",
            "summary_measure": "mean difference",
        },
        "prediction": "> 0",
        "confounders": [{"name": "age", "card_ids": ["card-p-1"]}],
        "constructs": [{"concept": "work setting", "variable": "RemoteWork", "fit": "direct"}],
    }
    merged = {**base, **over}
    return ProposeArgs.model_validate(merged)


def with_hypotheses(ws: Workspace) -> Workspace:
    assert "id" in record_hypothesis(ws, args())
    other = args(
        statement="Remote developers earn more.",
        outcome="pay",
        card_ids=[],
        prediction="!= 0",
        variables={"exposure": ["RemoteWork"], "outcome": ["Pay"], "covariates": []},
        confounders=[{"name": "age", "column": "Age"}],
        constructs=[],
    )
    assert "id" in record_hypothesis(ws, other, Actor.user), "the cell must be testable"
    return ws


def selected(ws: Workspace, ids: list[str], primary: str) -> Workspace:
    ws.put("selected_set", {"ids": ids, "primary": primary}, Actor.agent)
    return ws


# -- hypotheses.json ------------------------------------------------------------------------------


def test_the_primary_artifact_maps_field_by_field_and_validates():
    artifact = build_hypotheses(with_hypotheses(workspace()))
    HypothesesArtifact.model_validate(artifact.model_dump(mode="json"))
    first, other = artifact.hypotheses
    assert (first.id, first.prediction, first.claim_type) == ("H1", "> 0", "association")
    assert (first.exposure, first.outcome) == ("Remote work", "Job satisfaction")
    assert first.estimand == (
        "Population: employed developers. Contrast: remote versus on site. "
        "Outcome: job satisfaction. Summary measure: mean difference."
    )
    assert first.variables is not None and first.variables.covariates == ["Age"]
    assert first.falsify.zone == [None, 0.0]
    assert first.falsify.unit == "the unit of the effect set at design"
    assert first.evidence_refs == ["card-p-1", "card-p-2"]
    assert first.confounders == ["age"]
    assert [(c.concept, c.variable, c.fit) for c in first.constructs] == [
        ("work setting", "RemoteWork", "direct")
    ]
    assert (first.origin, first.new_reason) == ("literature", None)
    assert (other.origin, other.new_reason) == ("user", "proposed by the researcher")


def test_the_selection_decides_which_hypotheses_are_published_and_in_which_order():
    ws = selected(with_hypotheses(workspace()), ["H2", "H1"], "H1")
    assert [h.id for h in build_hypotheses(ws).hypotheses] == ["H2", "H1"]


def test_both_hand_offs_publish_the_same_set_when_the_selection_is_not_valid():
    ws = selected(with_hypotheses(workspace()), ["H2", "gone"], "gone")
    assert not check_selected_set(ws).ok  # the selection names an id that does not exist
    hypothesis_set = build_hypothesis_set(ws)
    assert hypothesis_set is not None
    published = [h.id for h in hypothesis_set.hypotheses]
    assert [h.id for h in build_hypotheses(ws).hypotheses] == published
    assert "gone" not in published


def test_every_proposed_hypothesis_is_published_before_a_selection():
    assert [h.id for h in build_hypotheses(with_hypotheses(workspace())).hypotheses] == [
        "H1",
        "H2",
    ]


def test_a_run_without_hypotheses_publishes_an_empty_valid_set():
    artifact = build_hypotheses(workspace())
    assert HypothesesArtifact.model_validate(artifact.model_dump(mode="json")).hypotheses == []


def test_a_run_without_a_dataset_publishes_no_variables():
    ws = workspace(snapshot=None)
    record_hypothesis(ws, args(variables={"exposure": [], "outcome": [], "covariates": []}))
    assert build_hypotheses(ws).hypotheses[0].variables is None


# -- evidence.json --------------------------------------------------------------------------------


def test_the_evidence_artifact_has_one_card_per_card_with_its_quotes_and_citing_hypotheses():
    ws = with_hypotheses(workspace())
    artifact = build_evidence(ws)
    EvidenceArtifact.model_validate(artifact.model_dump(mode="json"))
    first, second = artifact.cards
    assert (first.card_id, first.paper_id, first.year, first.doi) == (
        "card-p-1",
        "p-1",
        2020,
        "10.1/p-1",
    )
    assert first.title == "Alpha {study}" and first.abstract.startswith("Abstract of Alpha")
    assert first.quotes == {"population": ["Remote work"], "effects": ["were related"]}
    assert first.hypothesis_ids == ["H1"]
    assert second.year is None and second.hypothesis_ids == ["H1"]


# -- literature_base.json -------------------------------------------------------------------------


def test_the_literature_base_carries_the_review_and_its_prisma_adds_up():
    base = build_literature_base(workspace())
    LiteratureBase.model_validate(base.model_dump(mode="json"))
    assert base.protocol_versions[0]["version"] == 2
    assert base.prisma_flow["identified"] == 4 and base.prisma_flow["included"] == 2
    assert base.prisma_flow["excluded_by_reason"] == {"wrong_design": 1}
    assert check_prisma(Prisma.model_validate(base.prisma_flow), len(RECORDS)) == []
    assert [c["card_id"] for c in base.evidence_cards] == ["card-p-1", "card-p-2"]
    assert len(base.screening) == 3 and len(base.evidence_map["cells"]) == 2


def test_the_published_map_states_that_the_review_is_restricted_and_which_sources_it_used():
    ws = workspace()
    ws.put(
        "search_log",
        [
            SearchEntry(
                round=1, query="q", source="openalex", date="2026-01-01", hits=4, limit=20
            ).model_dump(mode="json"),
            SearchEntry(
                round=1,
                query="q",
                source="arxiv",
                date="2026-01-01",
                hits=0,
                limit=20,
                error="'q': timeout",
            ).model_dump(mode="json"),
        ],
        Actor.code,
    )
    base = build_literature_base(ws)
    EvidenceMap.model_validate(base.evidence_map)
    text = " ".join(base.evidence_map["restrictions"])
    assert "Rapid review" in text and "Abstracts only: 2 of 2" in text
    assert "openalex returned 4 records for 1 queries" in text
    assert "arxiv returned 0 records for 1 queries, 1 of them failed" in text
    assert base.prisma_flow["identified_by_source"] == {"openalex": 4, "arxiv": 0}


def test_the_restrictions_name_a_protocol_source_that_was_never_searched():
    ws = workspace()  # the protocol names openalex only; the log holds openalex
    protocol = PROTOCOL.model_copy(update={"sources": ["openalex", "semantic_scholar"]})
    ws.put("protocol", protocol.model_dump(mode="json"), Actor.code)
    text = " ".join(build_literature_base(ws).evidence_map["restrictions"])
    assert "not searched: semantic_scholar" in text


def test_the_restrictions_name_a_searched_source_the_protocol_does_not():
    ws = workspace()  # the protocol names openalex only; the log holds openalex
    text = " ".join(build_literature_base(ws).evidence_map["restrictions"])
    assert "not named in the protocol" not in text  # positive control: no line when both agree
    entry = SearchEntry(round=1, query="q", source="arxiv", date="2026-01-01", hits=1)
    ws.put("search_log", [*ws.get("search_log"), entry.model_dump(mode="json")], Actor.code)
    text = " ".join(build_literature_base(ws).evidence_map["restrictions"])
    assert "Searched but not named in the protocol: arxiv" in text


def test_a_rate_limit_answered_and_a_query_never_sent_are_counted_apart():
    ws = workspace()
    errors = {
        "a": "'a': semantic_scholar: HTTP 429 (rate limited); circuit breaker opened",
        "b": "'b': semantic_scholar: circuit breaker open",
        "c": "'c': semantic_scholar: circuit breaker open",
    }
    log = [
        SearchEntry(
            round=1, query=q, source="semantic_scholar", date="2026-01-01", hits=0, error=e
        ).model_dump(mode="json")
        for q, e in errors.items()
    ]
    ws.put("search_log", log, Actor.code)
    text = " ".join(build_literature_base(ws).evidence_map["restrictions"])
    assert "answered HTTP 429, a rate limit, for 1 of them" in text
    assert "2 of them were never sent" in text


def test_a_review_without_a_map_still_states_its_restrictions():
    ws = Workspace(_Ctx())  # type: ignore[arg-type]
    base = build_literature_base(ws)
    assert base.evidence_map["cells"] == [] and len(base.evidence_map["restrictions"]) == 3


def test_the_literature_base_keeps_every_protocol_version_and_the_screening_agreement():
    ws = workspace()
    first = PROTOCOL.model_copy(update={"version": 1, "locked": False})
    ws.put("protocol", first.model_dump(mode="json"), Actor.agent)  # an older version, put again
    ws.put("protocol", PROTOCOL.model_dump(mode="json"), Actor.agent)
    ws.put("kappa", 0.6, Actor.code)
    base = build_literature_base(ws)
    assert [p["version"] for p in base.protocol_versions] == [1, 2]
    assert base.screening_agreement == 0.6


def test_the_bibtex_lists_the_included_records_only_and_drops_braces():
    bibtex = build_literature_base(workspace()).bibtex
    assert bibtex.count("@article{") == 2
    assert "@article{p-1," in bibtex and "title = {Alpha study}" in bibtex
    assert "doi = {10.1/p-1}" in bibtex and "year = {2020}" in bibtex
    assert "p-3" not in bibtex
    assert "year" not in bibtex.split("@article{p-2,")[1]


def test_the_base_is_pinned_to_the_snapshot_it_was_built_on():
    base = build_literature_base(workspace())
    expected = content_hash(DatasetSnapshot.model_validate(SNAPSHOT))
    assert base.pinned == {"snap": expected}
    assert build_literature_base(workspace(snapshot=None)).pinned == {}


# -- hypothesis_set.json --------------------------------------------------------------------------


def test_the_set_is_built_from_a_valid_selection_and_validates():
    ws = selected(with_hypotheses(workspace()), ["H1", "H2"], "H2")
    result = build_hypothesis_set(ws)
    assert result is not None
    HypothesisSet.model_validate(result.model_dump(mode="json"))
    first, other = result.hypotheses
    assert (first.primary, other.primary) == (False, True)
    assert first.claim_key == "remote|satisfaction|>0"
    assert first.pair_key == "remotework|jobsat"
    assert first.variables == ["RemoteWork", "JobSat", "Age"]
    assert first.exposure == ["RemoteWork"] and first.outcome == ["JobSat"]
    assert first.covariates == ["Age"] and first.prediction == "> 0"
    assert first.constructs == ["work setting"]
    assert "RemoteWork" in first.falsification and "JobSat" in first.falsification
    assert first.sesoi_suggestion["value"] is None and first.sesoi_suggestion["limitation"]
    assert (
        first.contribution_type.value == "conflict_resolution"
        and first.origin.value == "literature"
    )
    assert other.origin.value == "user" and other.contribution_type.value == "user_defined"
    summary = first.literature_summary
    assert summary is not None and summary["prediction"] == "> 0"
    assert sum(summary["counts"].values()) == len(summary["card_ids"])
    base = build_literature_base(ws)
    assert result.pinned == {"snap": content_hash(DatasetSnapshot.model_validate(SNAPSHOT)),
                             base.id: content_hash(base)}  # fmt: skip


def _record_cited_and_uncited(ws: Workspace) -> None:
    assert "id" in record_hypothesis(ws, args(card_ids=["card-p-1"]))
    other = args(
        statement="Remote developers earn more.",
        outcome="pay",
        card_ids=[],
        prediction="!= 0",
        variables={"exposure": ["RemoteWork"], "outcome": ["Pay"], "covariates": []},
        confounders=[{"name": "age", "column": "Age"}],
        constructs=[],
    )
    assert "id" in record_hypothesis(ws, other, Actor.user)


def test_the_literature_summary_rests_on_the_cards_the_hypothesis_cites():
    ws = workspace()
    _record_cited_and_uncited(ws)
    result = build_hypothesis_set(ws)
    assert result is not None
    cited, uncited = result.hypotheses
    assert cited.literature_summary is not None
    # card-p-2 reports the same pair and is not cited, so it is not counted
    assert cited.literature_summary["card_ids"] == ["card-p-1"]
    assert cited.literature_summary["counts"]["negative"] == 0
    assert uncited.literature_summary is None


def test_the_literature_summary_reads_the_prediction_the_way_the_cell_of_the_hypothesis_does():
    ws = workspace()
    _record_cited_and_uncited(ws)
    share = "share_in_planned_direction"
    before = build_hypothesis_set(ws).hypotheses[0].literature_summary
    assert before[share] == 1.0  # control: where a rise is good, a predicted rise agrees
    evidence_map = ws.get("evidence_map")
    for cell in evidence_map["cells"]:
        cell["falling_is_good"] = True
    ws.put("evidence_map", evidence_map, Actor.code)
    assert build_hypothesis_set(ws).hypotheses[0].literature_summary[share] == 0.0


def test_an_entry_carries_the_prior_art_counted_from_its_cards_and_appraisals():
    ws = with_hypotheses(workspace())
    appraisals = ws.get("appraisals")
    ws.put("appraisals", [{**appraisals[0], "population_match": False}, appraisals[1]], Actor.code)
    result = build_hypothesis_set(selected(ws, ["H1", "H2"], "H2"))
    assert result is not None
    first, other = result.hypotheses
    assert first.prior_art_summary == {
        "studies": 2,
        "population_differs": 1,
        "measures": ["correlation"],
        "designs": ["cohort"],
    }
    assert other.prior_art_summary is None
    assert "prior_art_summary" not in other.model_dump(mode="json")


def test_the_prior_art_counts_no_study_whose_effect_the_support_check_judged_no():
    ws = with_hypotheses(workspace())
    judged = [
        {
            "card_id": c["card_id"],
            "checked": True,
            "effects": [
                {"effect": n, "verdict": "no", "reason": "x"}
                for n in range(1, len(c["effects"]) + 1)
            ],
        }
        for c in ws.get("cards")
    ]
    ws.put("quote_support", judged, Actor.code)
    result = build_hypothesis_set(selected(ws, ["H1", "H2"], "H2"))
    assert result is not None
    assert result.hypotheses[0].prior_art_summary is None


def test_an_entry_of_the_set_keeps_the_id_of_the_stored_hypothesis():
    ws = with_hypotheses(workspace())
    stored = ws.get("hypotheses")
    ws.put("hypotheses", [{**stored[0], "id": "H4"}, stored[1]], Actor.agent)
    result = build_hypothesis_set(selected(ws, ["H2", "H4"], "H2"))
    assert result is not None
    assert [h.id for h in result.hypotheses] == ["H2", "H4"]


# the stored ids that exist, then each proposed pair the floor of the selection still needs
@pytest.mark.parametrize(
    ("ids", "held"),
    [(None, ["H1", "H2"]), (["H1"], ["H1", "H2"]), (["H1", "H9"], ["H1", "H2"])],
)
def test_without_a_valid_selection_the_set_holds_the_stored_ids_that_exist(ids, held):
    ws = with_hypotheses(workspace())
    if ids is not None:
        ws.put("selected_set", {"ids": ids, "primary": ids[0]}, Actor.agent)
    result = build_hypothesis_set(ws)
    assert result is not None and [h.id for h in result.hypotheses] == held


def test_an_entry_of_the_set_has_no_accounting_of_the_other_columns():
    ws = selected(with_hypotheses(workspace()), ["H1", "H2"], "H1")
    result = build_hypothesis_set(ws)
    assert result is not None
    assert all(
        "covariates_set_aside" not in e for e in result.model_dump(mode="json")["hypotheses"]
    )
    assert "covariates_set_aside" not in HypothesisEntry.model_fields


def test_what_the_selection_did_not_study_travels_in_the_set_and_an_empty_one_is_unchanged():
    snapshot = {
        **SNAPSHOT,
        "dictionary": [{"column": c} for c in ("RemoteWork", "JobSat", "Pay")]
        + [{"column": "Age", "role": "covariate"}],
    }
    ws = with_hypotheses(workspace(snapshot))
    ws.put("selected_set", {"ids": ["H1", "H2"], "primary": "H1"}, Actor.agent)
    assert not check_selected_set(ws).ok, "Age is a target with no hypothesis and no reason"
    left = [{"target": "Age", "reason": "no card links it to an outcome"}]
    ws.put("selected_set", {"ids": ["H1", "H2"], "primary": "H1", "not_studied": left}, Actor.agent)
    result = build_hypothesis_set(ws)
    assert result is not None and result.not_studied == left
    assert result.model_dump(mode="json")["not_studied"] == left
    plain = result.model_copy(update={"not_studied": []})
    assert "not_studied" not in plain.model_dump(mode="json", by_alias=True)
    assert content_hash(plain) != content_hash(result)


def test_the_published_map_carries_the_listing_of_candidate_exposures():
    ws = workspace()
    ws.put(
        "exposure_listing",
        [
            {"column": "age", "state": "candidate", "why": ""},
            {"column": "pid", "state": "left_out", "why": "a key"},
        ],
        Actor.code,
    )
    text = " ".join(build_literature_base(ws).evidence_map["restrictions"])
    assert "Candidates no selected hypothesis names (1): age." in text
    assert "Left out by code (1): a key: pid." in text


def test_the_entry_carries_who_the_question_is_about_and_how_each_concept_is_measured():
    """The structured population of the question map and the fit of each concept travel with
    the hypothesis, so the design reads them instead of the statement's words."""
    row = {"column": "Country", "kind": "population", "requirement": "developers in US"}
    snapshot = {
        **SNAPSHOT,
        "question_map": [{**row, "levels": ["US"], "coverage_by": "researcher"}],
    }
    ws = selected(with_hypotheses(workspace(snapshot)), ["H1", "H2"], "H1")
    first, other = build_hypothesis_set(ws).hypotheses
    scope = [
        {
            "column": "Country",
            "requirement": "developers in US",
            "levels": ["US"],
            "confirmed": True,
        }
    ]
    assert [p.model_dump(mode="json") for p in first.population] == scope
    assert first.construct_fit == [
        {"concept": "work setting", "variable": "RemoteWork", "fit": "direct"}
    ]
    assert other.construct_fit is None and "construct_fit" not in other.model_dump(mode="json")
    (shown, _) = build_hypotheses(ws).hypotheses
    assert [p.model_dump(mode="json") for p in shown.population] == scope
    # positive control: a question that names no population leaves the field out, hash unchanged
    plain = build_hypothesis_set(selected(with_hypotheses(workspace()), ["H1", "H2"], "H1"))
    assert all("population" not in e for e in plain.model_dump(mode="json")["hypotheses"])
