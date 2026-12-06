"""The published artifacts built from a small review workspace."""

from types import SimpleNamespace
from typing import Any

import pytest
from logos_contract.artifacts.hypothesis import EvidenceArtifact, HypothesesArtifact
from logos_contract.handoff import (
    DatasetSnapshot,
    HypothesisSet,
    MapLabel,
    content_hash,
)
from logos_contract.handoff_decisions import role_subject
from logos_engine.answering import OptionSets
from logos_engine.context import Answer
from logos_engine.harness import Actor, Workspace, bound_workspace
from pydantic import ValidationError

from logos_hypothesis import gaps, ledger, question_pin
from logos_hypothesis.evidence.evidence_map import (
    BuildMapArgs,
    OutcomeSide,
    _build_map_tool,
    build_map,
    check_map,
    keep_partial_map,
)
from logos_hypothesis.evidence.models import (
    Appraisal,
    Card,
    Concept,
    Design,
    Effect,
    EvidenceMap,
    ExclusionReason,
    Peco,
    Protocol,
    Quoted,
    Record,
    Screening,
    ScreeningDecision,
    SearchEntry,
)
from logos_hypothesis.handoff import (
    build_evidence,
    build_hypotheses,
    build_hypothesis_set,
    build_literature_base,
)
from logos_hypothesis.hypotheses import (
    ProposeArgs,
    SelectArgs,
    SupportArgs,
    _judge_support,
    _select_set,
    _unstated_conditioning,
    approve_handed_set,
    check_selected_set,
    record_hypothesis,
)
from logos_hypothesis.settings import HypothesisSettings

_ADDED = Answer(option_id="add", label="add", text="", by="researcher", gate_id="added")
_SELECTION = Answer(
    option_id="pick",
    label="pick",
    text="",
    by="researcher",
    gate_id="selection",
    sets=[OptionSets(kind="covariate_role")],
)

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
    made = record_hypothesis(ws, other, Actor.user, answer=_ADDED)
    assert "id" in made, "the cell must be testable"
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


def _chosen_gap(ws: Workspace) -> Workspace:
    ranked = {
        "id": "G1",
        "exposure": "remote",
        "outcome": "satisfaction",
        "label": "Remote work and job satisfaction",
        "kind": "search_limited",
        "reasons": ["only cross-sectional"],
        "studies": 2,
        "card_ids": ["card-p-1", "card-p-2", "card-gone"],
        "certainty": None,
    }
    ws.put(gaps.CANDIDATES, {"ranked": [ranked]}, Actor.code)
    ws.put(gaps.SELECTED, {"ids": ["G1"], "by": "researcher", "confirmed": True}, Actor.code)
    sentences = ["Two studies relate remote work to satisfaction.", "None used a clean design."]
    ws.put(gaps.ANATOMY, [{"gap_id": "G1", "sentences": sentences, "tags": []}], Actor.code)
    return ws


def test_a_hypothesis_carries_the_margin_its_cards_suggest_and_the_gap_it_narrows():
    ws = _chosen_gap(with_hypotheses(workspace()))
    stored = ws.get("hypotheses")
    stored[0]["sesoi_suggestion"] = {
        "value": 0.1,
        "metric": "correlation",
        "source": "the smallest published effect, at most the conventional small effect",
        "card_ids": ["card-p-1"],
    }
    ws.put("hypotheses", stored, Actor.code)
    first, other = build_hypotheses(ws).hypotheses
    # named as a suggestion, never as the study's margin: the locked one is the researcher's
    (quantity,) = first.quantities
    assert (quantity.name, quantity.value, quantity.unit) == (
        "margin the cited studies suggest",
        "0.1",
        "correlation",
    )
    assert (quantity.provenance, quantity.ref) == ("source", "card-p-1")
    assert quantity.why
    assert first.gap_id == "G1"
    # a claim whose cards give no size has no margin to state, and one off the chosen cell no gap
    assert other.quantities == [] and other.gap_id is None


def test_a_claim_on_raw_columns_gets_the_gap_whose_columns_it_names():
    ws = _chosen_gap(with_hypotheses(workspace()))
    candidates = ws.get(gaps.CANDIDATES)
    candidates["ranked"][0].update(exposure_column="RemoteWork", outcome_column="JobSat")
    ws.put(gaps.CANDIDATES, candidates, Actor.code)
    stored = ws.get("hypotheses")
    # the student's claim fell back to raw columns: no concept key of the cell
    stored[0].update(exposure="RemoteWork", outcome="JobSat")
    stored[0]["variables"] = {"exposure": ["RemoteWork"], "outcome": ["JobSat"], "covariates": []}
    stored[1].update(exposure="RemoteWork", outcome="Pay")
    stored[1]["variables"] = {"exposure": ["RemoteWork"], "outcome": ["Pay"], "covariates": []}
    ws.put("hypotheses", stored, Actor.code)
    raw, control = build_hypotheses(ws).hypotheses
    assert (raw.gap_id, control.gap_id) == ("G1", None)


def test_the_evidence_states_each_gap_on_cards_it_holds():
    ws = _chosen_gap(with_hypotheses(workspace()))
    artifact = build_evidence(ws)
    EvidenceArtifact.model_validate(artifact.model_dump(mode="json"))
    (gap,) = artifact.gaps
    assert gap.model_dump() == {
        "gap_id": "G1",
        "text": "Two studies relate remote work to satisfaction. None used a clean design.",
        "card_ids": ["card-p-1", "card-p-2"],
        "hypothesis_ids": ["H1"],
    }
    assert [c.card_id for c in artifact.cards] == ["card-p-1", "card-p-2"]


def test_a_card_carries_the_records_url_and_an_arxiv_doi_only_from_a_stated_arxiv_id():
    ws = workspace()
    records = ws.get("records")
    records[0].update(doi="", url="https://arxiv.org/abs/2301.01234v2")
    records[1].update(doi="", url="")
    ws.put("records", records, Actor.code)
    first, neither = build_evidence(ws).cards
    assert first.doi == "10.48550/arXiv.2301.01234"
    assert first.url == "https://arxiv.org/abs/2301.01234v2"
    assert (neither.doi, neither.url) == (None, None)


def test_the_evidence_lists_what_each_paper_found_and_says_it_in_one_sentence():
    artifact = build_evidence(workspace())
    EvidenceArtifact.model_validate(artifact.model_dump(mode="json"))
    first, second = artifact.findings
    assert (first.card_id, first.quote, first.direction) == ("card-p-1", "were related", "positive")
    assert first.claim == "Remote work: goes with higher Job satisfaction"
    assert (first.population, second.direction) == ("developers", "negative")
    assert artifact.summary == (
        "Searched 4 records in 1 source (openalex); included 2 papers; what they found: "
        "1 positive, 1 negative."
    )


def test_an_evidence_card_carries_the_sample_size_and_setting_quotes_only_when_it_has_them():
    ws = workspace()
    cards = ws.get("cards")
    cards[0]["sample_size"] = {"value": "8000", "quote": "approx. 8000 students"}
    cards[0]["setting"] = {"value": "Jamaica", "quote": "in Jamaica"}
    ws.put("cards", cards, Actor.code)
    first, second = build_evidence(ws).cards
    assert first.quotes["sample_size"] == ["approx. 8000 students"]
    assert first.quotes["setting"] == ["in Jamaica"]
    # a card that quotes none states none: a reader finds no key, never an invented value
    assert "sample_size" not in second.quotes and "setting" not in second.quotes


def test_a_finding_whose_quote_is_not_in_the_abstract_is_refused_and_counted():
    ws = workspace()
    cards = ws.get("cards")
    cards[1]["effects"][0]["quote"] = "were never related"
    ws.put("cards", cards, Actor.code)
    artifact = build_evidence(ws)
    assert [f.card_id for f in artifact.findings] == ["card-p-1"]
    assert artifact.summary is not None and "1 finding was left out" in artifact.summary
    # the card itself stays: only its unbacked line is not a finding
    assert [c.card_id for c in artifact.cards] == ["card-p-1", "card-p-2"]


# -- literature_base.json -------------------------------------------------------------------------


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


def test_a_reference_keeps_what_its_source_gave_and_its_card_points_to_it():
    ws = workspace()
    full = _record("p-1", "Alpha").model_copy(
        update={
            "authors": ["Ada Lovelace", "Alan Turing"],
            "venue": "Journal of Work",
            "volume": "12",
            "issue": "3",
            "pages": "101-110",
            "type": "journal-article",
            "url": "https://doi.org/10.1/p-1",
        }
    )
    ws.put(
        "records",
        [full.model_dump(mode="json"), *[r.model_dump(mode="json") for r in RECORDS[1:]]],
        Actor.code,
    )
    base = build_literature_base(ws)
    first, second = base.references
    assert first == {
        "key": "p-1",
        "title": "Alpha",
        "card_id": "card-p-1",
        "authors": ["Ada Lovelace", "Alan Turing"],
        "year": 2020,
        "venue": "Journal of Work",
        "volume": "12",
        "issue": "3",
        "pages": "101-110",
        "type": "journal-article",
        "doi": "10.1/p-1",
        "url": "https://doi.org/10.1/p-1",
    }
    # a source that gave nothing more adds nothing: no author, venue or type is made up
    assert second == {"key": "p-2", "title": "Beta study", "card_id": "card-p-2", "doi": "10.1/p-2"}
    assert {c["card_id"]: c["reference_key"] for c in base.evidence_cards} == {
        "card-p-1": "p-1",
        "card-p-2": "p-2",
    }
    assert (
        "@article{p-1," in base.bibtex and "author = {Ada Lovelace and Alan Turing}" in base.bibtex
    )
    assert "pages = {101--110}" in base.bibtex and "@misc{p-2," in base.bibtex


# -- hypothesis_set.json --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "audit",
    [None, {"review_complete": False, "gaps": {"the Data Auditor": "temporary outage"}}],
)
def test_the_set_is_built_from_a_valid_selection_and_validates(audit):
    snapshot = {**SNAPSHOT, "dataset_review": audit} if audit else SNAPSHOT
    ws = selected(with_hypotheses(workspace(snapshot)), ["H1", "H2"], "H2")
    result = build_hypothesis_set(ws)
    assert result is not None
    body = result.model_dump(mode="json")
    HypothesisSet.model_validate(body)
    assert body.get("dataset_review") == audit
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
    # the cards the set cites travel with it, under their ids; a card no hypothesis cites does not
    held = ws.get("cards")
    assert "card-p-3" not in [c["card_id"] for c in result.evidence_cards]
    ws.put("cards", [*held, Card(card_id="card-p-3", record_id="p-3").model_dump(mode="json")],
           Actor.code)  # fmt: skip
    assert "card-p-3" in [c["card_id"] for c in ws.get("cards")]  # positive control
    result = build_hypothesis_set(ws)
    assert [(c["card_id"], c["title"], c["year"]) for c in result.evidence_cards] == [
        ("card-p-1", "Alpha {study}", 2020),
        ("card-p-2", "Beta study", 0),
    ]
    assert result.evidence_cards[0]["population"]["value"] == "developers"
    assert result.evidence_cards[0]["effects"][0]["quote"] == "were related"
    base = build_literature_base(ws)
    assert result.pinned == {"snap": content_hash(DatasetSnapshot.model_validate(snapshot)),
                             base.id: content_hash(base)}  # fmt: skip
    # a common cause that only the researcher's record names still reaches the hand-off
    assert [c["name"] for c in first.confounders] == ["age"]
    refused = ledger.note(
        ws,
        kind="covariate_role",
        subject=role_subject("RemoteWork", "JobSat", "Tenure"),
        value="common_cause",
        by="researcher",
        reason="said at the selection",
        answer=_SELECTION,
    )
    assert refused is None
    reached = build_hypothesis_set(ws).hypotheses[0].confounders
    assert [(c["name"], c["by"]) for c in reached] == [("age", "agent"), ("Tenure", "researcher")]


@pytest.mark.parametrize("refinement", [False, True])
def test_a_changed_question_reopens_the_existing_selection(refinement):
    ws = selected(with_hypotheses(workspace()), ["H1", "H2"], "H2")
    leads = [
        {
            "id": "lead:JobSat:Age",
            "target": "JobSat",
            "column": "Age",
            "p_value": 0.01,
            "noise_bar": 0.02,
            "n": 80,
            "candidates": 6,
        },
        {
            "id": "lead:JobSat:Tenure",
            "target": "JobSat",
            "column": "Tenure",
            "p_value": 0.02,
            "noise_bar": 0.02,
            "n": 80,
            "candidates": 6,
        },
    ]
    ws.put("snapshot", {**SNAPSHOT, "leads": leads}, Actor.code)
    original = "I am using our table to understand what drives satisfaction at work."
    if refinement:
        ws.put("entry", {"problem": original, "problem_by": "researcher"}, Actor.code)
    ws.put(
        question_pin.OBJECT,
        {"text": "How does working remotely relate to satisfaction?", "proposed_by": "agent"},
        Actor.agent,
    )
    approve_handed_set(ws, "first")
    assert check_selected_set(ws).ok
    changed = question_pin.PinQuestionArgs(
        question="How does age relate to job satisfaction?",
        refs=["lead:JobSat:Age", "lead:JobSat:Tenure"],
        reason="The survey reports age and satisfaction in the same population.",
    )
    with bound_workspace(ws):
        assert "error" in question_pin._pin(
            None, changed.model_copy(update={"question": " Why is BMI? "})
        )
        assert check_selected_set(ws).ok
        # a call put to the researcher under the first question, answered after the pin changed
        waiting = SelectArgs(ids=["H1", "H2"], primary="H2")
        reply = question_pin._pin(None, changed)
        assert "error" in _select_set(None, waiting)
    assert reply["ok"]
    assert not check_selected_set(ws).ok
    if refinement:
        assert build_hypothesis_set(ws).question.approval_gate_id is None
    with bound_workspace(ws):
        assert "error" not in _select_set(None, SelectArgs(ids=["H1", "H2"], primary="H2"))
    ws.put("selected_set", None, Actor.code)
    approve_handed_set(ws, "second")
    assert check_selected_set(ws).ok
    with bound_workspace(ws):  # the same sources in another order are the same question
        question_pin._pin(None, changed.model_copy(update={"refs": list(reversed(changed.refs))}))
    assert check_selected_set(ws).ok
    result = build_hypothesis_set(ws)
    assert result is not None and result.question is not None
    assert result.question.text == changed.question
    assert result.question.refs == changed.refs
    if refinement:
        assert result.question.refines == original
        assert result.question.reason == changed.reason
        assert result.question.approval_gate_id == "second"


def test_a_map_kept_after_a_cut_is_open_until_the_outcome_sides_are_given():
    ws = workspace()
    ws.put("evidence_map", None, Actor.code)
    keep_partial_map(ws)
    assert ws.get("evidence_map") is not None
    assert not check_map(ws).ok
    sides = [OutcomeSide(outcome="satisfaction", good="up"), OutcomeSide(outcome="pay", good="up")]
    with bound_workspace(ws):  # the positive control: a build that carries the sides is met
        built = _build_map_tool(
            SimpleNamespace(settings=HypothesisSettings()), BuildMapArgs(outcome_sides=sides)
        )
    assert "error" not in built
    assert check_map(ws).ok


def _agreeing_mismatched() -> Workspace:
    """One study, positive, of a population that is not the review's: the old count alone made
    this ``supported_prior``."""
    ws = workspace()
    cards, appraisals = (
        CARDS[:1],
        [a.model_copy(update={"population_match": False}) for a in APPRAISALS[:1]],
    )
    ws.put("cards", [c.model_dump(mode="json") for c in cards], Actor.code)
    ws.put("appraisals", [a.model_dump(mode="json") for a in appraisals], Actor.code)
    built = build_map(PROTOCOL, cards, appraisals, SNAPSHOT)
    ws.put("evidence_map", built.model_dump(mode="json"), Actor.code)
    assert "id" in record_hypothesis(ws, args(card_ids=["card-p-1"]))
    return ws


def _entry(ws: Workspace):
    return build_hypothesis_set(selected(ws, ["H1"], "H1")).hypotheses[0]


def test_prior_support_is_set_only_by_a_judgement_that_cites_stored_cards():
    ws = _agreeing_mismatched()
    entry = _entry(ws)
    assert entry.map_label is None  # the count alone never says supported
    facts = entry.prior_support.facts
    assert (facts.studies, facts.population_match, facts.population_differs) == (1, 0, 1)
    assert facts.card_ids == ["card-p-1"] and entry.prior_support.judgement is None
    with bound_workspace(ws):
        refused = _judge_support(None, SupportArgs(
            hypothesis_id="H1", judgement="supported", reason="the study fits the claim",
            card_ids=["card-none"]))  # fmt: skip
        assert "error" in refused and _entry(ws).map_label is None
        said = _judge_support(None, SupportArgs(
            hypothesis_id="H1", judgement="supported", reason="the study fits the claim",
            card_ids=["card-p-1"]))  # fmt: skip
    assert "error" not in said
    entry = _entry(ws)
    assert entry.map_label == MapLabel.supported_prior
    assert entry.prior_support.judgement == "supported"
    assert entry.prior_support.cited_card_ids == ["card-p-1"]


def test_a_hypothesis_with_only_related_cards_can_cite_them_as_prior_support():
    ws = _agreeing_mismatched()
    held = ws.get("evidence_map")
    for cell in held["cells"]:
        if cell["card_ids"]:
            cell.update(card_ids=[], study_count=0, related_card_ids=["card-p-1"], pairs=[])
    ws.put("evidence_map", held, Actor.code)
    with bound_workspace(ws):
        said = _judge_support(None, SupportArgs(
            hypothesis_id="H1", judgement="mixed", reason="a neighbouring construct only",
            card_ids=["card-p-1"]))  # fmt: skip
    assert "error" not in said
    support = _entry(ws).prior_support
    assert (support.facts.studies, support.facts.related_card_ids) == (0, ["card-p-1"])
    assert support.cited_card_ids == ["card-p-1"]
    # a cell with no study has none that disagree, so it is not called contested
    assert _entry(ws).map_label == MapLabel.no_prior


@pytest.mark.parametrize(
    ("judgement", "label"), [("unsupported", MapLabel.contested), ("mixed", MapLabel.contested)]
)
def test_a_judgement_cites_cards_of_the_cell_when_the_hypothesis_pair_holds_none(judgement, label):
    ws = _agreeing_mismatched()
    held = ws.get("evidence_map")
    for cell in held["cells"]:
        if cell["card_ids"]:  # the cell holds the card, its column pair for this claim holds none
            cell["pairs"] = [
                {"exposure_column": "RemoteWork", "outcome_column": "JobSat", "study_count": 0}
            ]
    ws.put("evidence_map", held, Actor.code)
    with bound_workspace(ws):
        said = _judge_support(None, SupportArgs(
            hypothesis_id="H1", judgement=judgement, reason="the cell studies bear on this claim",
            card_ids=["card-p-1"]))  # fmt: skip
        none_found = _judge_support(
            None,
            SupportArgs(
                hypothesis_id="H1", judgement="supported", reason="no study found for the claim"
            ),
        )
    assert "error" not in said and said["prior_study"] == "cited"
    assert none_found["prior_study"] == "none found" and "error" not in none_found
    support = _entry(ws).prior_support
    assert support.judgement is None and support.cited_card_ids == []
    assert _entry(ws).map_label == MapLabel.no_prior
    with bound_workspace(ws):
        _judge_support(None, SupportArgs(
            hypothesis_id="H1", judgement=judgement, reason="the cell studies bear on this claim",
            card_ids=["card-p-1"]))  # fmt: skip
    assert (_entry(ws).prior_support.judgement, _entry(ws).map_label) == (judgement, label)


def test_the_hand_off_carries_the_covariates_the_claim_states_and_a_named_column_left_out_is_told():
    ws = workspace()
    stated = args(statement="Remote work goes with satisfaction within Age groups.")
    assert record_hypothesis(ws, stated)["id"] == "H1"
    assert build_hypothesis_set(selected(ws, ["H1"], "H1")).hypotheses[0].covariates == ["Age"]
    left_out = args(
        statement="Remote work goes with satisfaction within Age groups.",
        variables={"exposure": ["RemoteWork"], "outcome": ["JobSat"], "covariates": []},
    )
    assert _unstated_conditioning(ws, left_out)  # the sentence names Age, the fields do not
    assert _unstated_conditioning(ws, stated) == ""  # positive control: the field holds it

    separate = workspace(
        {**SNAPSHOT, "dictionary": [*SNAPSHOT["dictionary"], {"column": "OrgSize"}]}
    )
    stratified = args(
        statement="The relationship of remote work and satisfaction varies across OrgSize.",
        variables={
            "exposure": ["RemoteWork"],
            "outcome": ["JobSat"],
            "covariates": ["Age"],
            "stratifiers": ["OrgSize"],
        },
    )
    made = record_hypothesis(separate, stratified)
    assert made.get("id") == "H1", made
    entry = build_hypothesis_set(selected(separate, ["H1"], "H1")).hypotheses[0]
    assert entry.model_dump()["stratifiers"] == ["OrgSize"]
    assert entry.covariates == ["Age"]


def test_a_round_says_per_hypothesis_which_cards_it_added_and_nothing_when_it_added_none():
    from logos_hypothesis.evidence.round_synthesis import round_synthesis

    ws = workspace()
    cards = ws.get("cards")
    ws.put("evidence_map", None, Actor.code)
    ws.put("cards", cards[:1], Actor.code)
    first = round_synthesis(ws, {}, set(), [])
    first_card = next(c["new_cards"][0]["card_id"] for c in first["cells"] if c.get("new_cards"))
    proposed = record_hypothesis(
        ws,
        args(basis="theory", mechanism="Autonomy improves satisfaction.", card_ids=[first_card]),
    )
    assert proposed["id"] == "H1"
    ws.put("cards", cards, Actor.code)
    added = round_synthesis(ws, {}, {first_card}, ["H1"])
    row = added["hypotheses"][0]
    assert (row["id"], row["named_by_this_round"], row["new_cards_on_its_cell"]) == (
        "H1",
        True,
        ["card-p-2"],
    )
    assert sum(row["new_directions"].values()) == 1
    assert {c["cell"] for c in added["cells"] if c.get("new_cards")} == {"remote x satisfaction"}
    quiet = round_synthesis(ws, {}, {"card-p-1", "card-p-2"}, [])["hypotheses"][0]
    assert (quiet["named_by_this_round"], quiet["new_cards_on_its_cell"]) == (False, [])  # control
    ws.put(
        "quote_support",
        [{"card_id": "card-p-1", "effects": [{"effect": 1, "verdict": "no"}]}],
        Actor.code,
    )
    checked = round_synthesis(ws, {}, {"card-p-2"}, ["H1"])
    assert checked["hypotheses"][0]["new_cards_on_its_cell"] == []
    assert [c["card_id"] for c in checked["new_cards_without_placed_effect"]] == ["card-p-1"]
    with bound_workspace(ws):
        judged = _judge_support(
            None,
            SupportArgs(
                hypothesis_id="H1",
                judgement="mixed",
                reason="The two readings do not establish the proposed mechanism.",
                card_ids=[first_card, "card-p-2"],
            ),
        )
    assert judged["prior_study"] == "cited"
    entry = _entry(ws)
    assert (entry.origin, entry.prediction) == ("literature", "> 0")
    assert (entry.prior_support.judgement, entry.prior_support.cited_card_ids) == (
        "mixed",
        [first_card, "card-p-2"],
    )


def test_a_second_hypothesis_on_one_pair_names_its_difference_and_the_first_stays():
    ws = workspace()
    assert "id" in record_hypothesis(ws, args(), Actor.user, answer=_ADDED)
    before = ws.get("hypotheses")[0]
    other = {"prediction": "< 0", "statement": "Remote developers report lower job satisfaction."}
    assert "error" in record_hypothesis(ws, args(**other), Actor.agent)  # no difference stated
    refused = args(**other, difference={"from_id": "H9", "kind": "direction", "reason": "opposite"})
    assert "error" in record_hypothesis(ws, refused, Actor.agent)  # positive control
    mechanism = {"from_id": "H1", "kind": "mechanism", "reason": "another path to the same sign"}
    same_key = args(
        statement="Remote work lifts satisfaction through autonomy.", difference=mechanism
    )
    refusal = record_hypothesis(ws, same_key, Actor.agent)
    assert refusal.get("error")
    assert len(ws.get("hypotheses")) == 1
    said = {"from_id": "H1", "kind": "direction", "reason": "the studies point both ways"}
    assert record_hypothesis(ws, args(**other, difference=said), Actor.agent)["id"] == "H2"
    first, second = ws.get("hypotheses")
    assert first == before and second["difference"]["from_id"] == "H1"
    result = build_hypothesis_set(selected(ws, ["H1", "H2"], "H1"))
    HypothesisSet.model_validate(result.model_dump(mode="json"))
    assert result.hypotheses[1].difference.kind == "direction"
    # a stated difference never makes one claim key distinct
    twin = result.model_dump(mode="json")
    twin["hypotheses"][1]["claim_key"] = twin["hypotheses"][0]["claim_key"]
    with pytest.raises(ValidationError):
        HypothesisSet.model_validate(twin)
    # without the difference the same two claims are not a valid set
    plain = result.model_dump(mode="json")
    del plain["hypotheses"][1]["difference"]
    with pytest.raises(ValidationError):
        HypothesisSet.model_validate(plain)


def test_a_card_that_states_a_theory_carries_it_and_the_hypotheses_drawn_on_it_name_it():
    ws = with_hypotheses(workspace())
    cards = ws.get("cards")
    cards[0]["theory"] = {"value": "integration", "quote": "were related"}
    ws.put("cards", cards, Actor.code)
    first, second = build_evidence(ws).cards
    assert first.theory == "were related." and second.theory is None
    assert first.quotes["theory"] == ["were related"]
    drawn = [h for h in build_hypotheses(ws).hypotheses if first.card_id in h.evidence_refs]
    assert drawn and all(h.theory_refs == [first.card_id] for h in drawn)
    others = [h for h in build_hypotheses(ws).hypotheses if first.card_id not in h.evidence_refs]
    assert all(h.theory_refs == [] for h in others)


class _Asked:
    """A run context that answers each check with ``answers`` in turn."""

    def __init__(self, *answers: Answer):
        self.settings = HypothesisSettings()
        self.request = None
        self.answers = list(answers)
        self.data: list[dict[str, Any]] = []

    async def ask_async(self, question, options, recommended, why, **kwargs):
        del question, options, recommended, why
        self.data.append(kwargs["data"])
        return self.answers.pop(0)


def _check(option: str, by: str, gate: str, text: str = "", **params: Any) -> Answer:
    return Answer(option_id=option, label=option, text=text, by=by, gate_id=gate, params=params)


@pytest.mark.parametrize("by", ["researcher", "agent"])
def test_only_the_researchers_checks_change_the_literature_base(by):
    """The literature base experiment design reads carries the researcher's checks: a record
    they kept against the screener, a card whose findings they set aside and a downgrade they
    lifted with a reason. The same marks in an answer that is not theirs change nothing."""
    import asyncio

    from logos_hypothesis.evidence import researcher_checks

    ws = workspace()
    ctx = _Asked(
        _check("change", by, "screen", reversed=["p-3", "p-unknown"]),
        _check("change", by, "findings", "the quote says the opposite", set_aside=["card-p-2"]),
        _check("change", by, "certainty", "one study is enough here", lifted=[]),
    )
    sides = [OutcomeSide(outcome="satisfaction", good="up"), OutcomeSide(outcome="pay", good="up")]
    with bound_workspace(ws):
        asyncio.run(researcher_checks.screening_check(ctx, ws, ["p-1", "p-2", "p-3"]))
        asyncio.run(researcher_checks.findings_check(ctx, ws, ["card-p-1", "card-p-2"]))
        _build_map_tool(
            SimpleNamespace(settings=HypothesisSettings()), BuildMapArgs(outcome_sides=sides)
        )
        rows = researcher_checks.certainty_rows(ws)
        imprecision = next(r["id"] for r in rows if r["domain"] == "imprecision")
        ctx.answers[0] = ctx.answers[0].model_copy(update={"params": {"lifted": [imprecision]}})
        asyncio.run(researcher_checks.certainty_check(ctx, ws))
        _build_map_tool(SimpleNamespace(settings=HypothesisSettings()), BuildMapArgs())
    base = build_literature_base(ws)
    screening = {s["record_id"]: s for s in base.screening}
    cards = {c["card_id"]: c for c in base.evidence_cards}
    cell = next(c for c in base.evidence_map["cells"] if c["outcome"] == "satisfaction")
    assert [r["id"] for r in ctx.data[0]["rows"]] == ["p-1", "p-2", "p-3"]
    if by == "agent":
        assert screening["p-3"]["include"] is False
        assert "included_by_researcher" not in base.prisma_flow
        assert "set_aside_by_researcher" not in cards["card-p-2"]
        assert cell["card_ids"] == ["card-p-1", "card-p-2"]
        assert "certainty_lifted" not in cell
        return
    assert screening["p-3"]["include"] is True
    assert screening["p-3"]["decisions"][-1]["screener"] == "user"
    assert base.prisma_flow["included_by_researcher"] == 1
    assert cards["card-p-2"]["set_aside_by_researcher"] == "the quote says the opposite"
    assert cell["card_ids"] == ["card-p-1"]
    assert cell["certainty_lifted"] == [
        {"reason": next(r["reason"] for r in rows if r["id"] == imprecision),
         "note": "one study is enough here"}
    ]  # fmt: skip
    assert not any(r.startswith("imprecision") for r in cell["certainty_reasons"])
