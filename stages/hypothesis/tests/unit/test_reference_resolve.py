"""Resolving every kind of reference of the research case, and showing the clarifications."""

from __future__ import annotations

import dataclasses
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from logos_contract.case import Amendment, Clarification, Reference

from logos_hypothesis.literature.models import (
    RESEARCHER_PROVIDER,
    Author,
    Paper,
    SearchReport,
    SourceRecord,
    SourceStats,
)
from logos_hypothesis.literature.providers.openalex import OpenAlexProvider
from logos_hypothesis.literature.providers.semantic_scholar import SemanticScholarProvider
from logos_hypothesis.literature.search import MultiSourceSearch
from logos_hypothesis.pipeline.contracts import check_screen
from logos_hypothesis.pipeline.models import CaseContext, StageContext, Step
from logos_hypothesis.prompts import PromptLoader
from logos_hypothesis.science import literature_collect, literature_screen, reference_resolve
from logos_hypothesis.science.base import case_block
from logos_hypothesis.settings import HypothesisSettings
from logos_hypothesis.storage.artifacts import ArtifactStore
from tests.fixtures import FixtureLiterature, FixtureLLM
from tests.fixtures.fixture_literature import make_fixture_papers

TITLE = "Sleep and exams: the study the researcher named"
SIX = "alpha beta gamma delta epsilon zeta"
SEVEN = f"{SIX} eta"


def _paper(title: str = TITLE, doi: str = "10.5555/given.1") -> Paper:
    return Paper(
        paper_id="",
        title=title,
        authors=(Author("Jane Smith"),),
        year=2020,
        abstract="We study sleep and exam results.",
        doi=doi,
        source_records=(SourceRecord("openalex", "W42", "https://openalex.org/W42"),),
    )


def _ctx(tmp_path: Path, literature: Any, *citations: str, **case: Any) -> StageContext:
    art = ArtifactStore(tmp_path / "run")
    art.write_json(3, "queries.json", {"year_min": 0, "queries": [{"text": "sleep exam scores"}]})
    return StageContext(
        run_id="r",
        attempt=1,
        stage=Step.LITERATURE_COLLECT,
        topic="Effect of sleep duration on exam performance in university students",
        domains=("education",),
        constraints=(),
        settings=HypothesisSettings(stage_max_retries=0, literature_inter_query_delay_sec=0),
        llm=FixtureLLM(),
        literature=literature,
        prompts=PromptLoader("ml"),
        artifacts=art,
        case=CaseContext(references=tuple(Reference(citation=c) for c in citations), **case),
    )


async def _one(tmp_path: Path, literature: Any, citation: str) -> dict[str, Any]:
    _, (record,) = await reference_resolve.resolve(_ctx(tmp_path, literature, citation))
    return record


# -- one test per way to name a paper ---------------------------------------------------------


@pytest.mark.parametrize(
    "citation",
    [
        "arXiv:2101.00001",
        "https://arxiv.org/abs/2101.00001v3",
        "https://arxiv.org/pdf/2101.00001.pdf",
    ],
)
async def test_an_arxiv_reference_is_looked_up_by_the_doi_arxiv_gives_it(
    tmp_path, citation
) -> None:
    key = "10.48550/arxiv.2101.00001"
    lit = FixtureLiterature(by_doi={key: _paper(doi="")})
    record = await _one(tmp_path, lit, citation)
    assert lit.looked_up == [key]
    assert (record["status"], record["via"], record["matched_title"]) == (
        "resolved",
        "arxiv",
        TITLE,
    )


async def test_an_old_style_arxiv_id_is_understood(tmp_path) -> None:
    lit = FixtureLiterature()
    record = await _one(tmp_path, lit, "arxiv.org/abs/hep-th/9901001")
    assert lit.looked_up == ["10.48550/arxiv.hep-th/9901001"]
    assert record["status"] == "not_found" and record["via"] == "arxiv"


async def test_an_openalex_url_is_looked_up_by_its_id(tmp_path) -> None:
    lit = FixtureLiterature(by_source_id={"W42": _paper()})
    record = await _one(tmp_path, lit, "https://openalex.org/works/w42")
    assert lit.looked_up_ids == [("openalex", "W42")] and lit.looked_up == []
    assert (record["status"], record["via"], record["matched_id"]) == (
        "resolved",
        "openalex",
        "10.5555/given.1",
    )


async def test_a_semantic_scholar_url_is_looked_up_by_its_id(tmp_path) -> None:
    paper_id = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"
    lit = FixtureLiterature(by_source_id={paper_id: _paper()})
    url = f"https://www.semanticscholar.org/paper/Sleep-and-exams/{paper_id}"
    record = await _one(tmp_path, lit, url)
    assert lit.looked_up_ids == [("semantic_scholar", paper_id)]
    assert record["status"] == "resolved" and record["via"] == "semantic_scholar"


async def test_an_id_no_source_knows_is_not_found(tmp_path) -> None:
    record = await _one(tmp_path, FixtureLiterature(), "https://openalex.org/W999")
    assert record["status"] == "not_found" and "HTTP 404" in record["reason"]


async def test_a_doi_wins_over_an_arxiv_id_in_the_same_citation(tmp_path) -> None:
    lit = FixtureLiterature(by_doi={"10.5555/given.1": _paper()})
    record = await _one(tmp_path, lit, "doi:10.5555/given.1 (arXiv:2101.00001)")
    assert lit.looked_up == ["10.5555/given.1"] and record["via"] == "doi"


# -- a DOI no source has: the title from the DOI registry ---------------------------------------

DPR_DOI = "10.18653/v1/2020.emnlp-main.550"
RATE_LIMITED = "HTTP 429 (rate limited)"


async def test_a_doi_whose_lookup_fails_is_resolved_by_the_title_the_registry_gives(
    tmp_path,
) -> None:
    lit = FixtureLiterature(
        by_query={TITLE: [_paper()]},
        doi_titles={DPR_DOI: TITLE},
        lookup_errors={DPR_DOI: RATE_LIMITED},
    )
    papers, (record,) = await reference_resolve.resolve(_ctx(tmp_path, lit, f"doi:{DPR_DOI}"))
    assert lit.looked_up == [DPR_DOI] and lit.calls == [[TITLE]]
    assert (record["status"], record["via"], record["doi"]) == ("resolved", "doi_title", DPR_DOI)
    assert record["citation"] == f"doi:{DPR_DOI}"
    (paper,) = papers
    assert RESEARCHER_PROVIDER in [r.provider for r in paper.source_records]


async def test_a_doi_paper_without_abstract_is_replaced_by_the_title_hit_with_one(tmp_path) -> None:
    bare = dataclasses.replace(_paper(), abstract="", source_records=())
    full = _paper(doi="10.5555/full")
    lit = FixtureLiterature(
        by_doi={DPR_DOI: bare}, by_query={TITLE: [full]}, doi_titles={DPR_DOI: TITLE}
    )
    papers, (record,) = await reference_resolve.resolve(_ctx(tmp_path, lit, f"doi:{DPR_DOI}"))
    assert record["via"] == "doi_title" and record["matched_id"] == "10.5555/full"
    assert papers[0].abstract


async def test_a_doi_paper_without_abstract_stays_when_the_title_search_finds_nothing(
    tmp_path,
) -> None:
    bare = dataclasses.replace(_paper(), abstract="")
    lit = FixtureLiterature(
        by_doi={DPR_DOI: bare}, by_query={TITLE: []}, doi_titles={DPR_DOI: TITLE}
    )
    papers, (record,) = await reference_resolve.resolve(_ctx(tmp_path, lit, f"doi:{DPR_DOI}"))
    assert record["via"] == "doi" and record["status"] == "resolved" and len(papers) == 1


async def test_a_doi_found_with_an_abstract_does_not_ask_the_registry(tmp_path) -> None:
    lit = FixtureLiterature(by_doi={DPR_DOI: _paper()}, doi_titles={})
    record = await _one(tmp_path, lit, f"doi:{DPR_DOI}")
    assert record["via"] == "doi" and lit.calls == []


async def test_a_registry_failure_keeps_the_failed_lookup_and_names_both_errors(tmp_path) -> None:
    lit = FixtureLiterature(doi_titles={}, lookup_errors={DPR_DOI: RATE_LIMITED})
    record = await _one(tmp_path, lit, f"doi:{DPR_DOI}")
    assert (record["status"], record["via"]) == ("lookup_failed", "doi")
    assert "429" in record["reason"] and "doi_registry: HTTP 404" in record["reason"]
    assert lit.calls == []


async def test_a_title_search_that_misses_keeps_the_doi_record_and_says_why(tmp_path) -> None:
    lit = FixtureLiterature(by_query={TITLE: []}, doi_titles={DPR_DOI: TITLE})
    record = await _one(tmp_path, lit, f"doi:{DPR_DOI}")
    assert (record["status"], record["via"]) == ("not_found", "doi")
    assert "HTTP 404" in record["reason"] and TITLE in record["reason"]


# -- title search: threshold and margin -------------------------------------------------------


async def test_a_title_resolves_when_it_clears_the_threshold_and_beats_the_runner_up(
    tmp_path,
) -> None:
    other = _paper("Napping and memory in university students", doi="10.5555/other")
    citation = f"Smith 2020. {TITLE}. Sleep Health"
    lit = FixtureLiterature(by_query={citation: [other, _paper()]})
    record = await _one(tmp_path, lit, citation)
    assert record["status"] == "resolved" and record["via"] == "title"
    assert record["matched_id"] == "10.5555/given.1" and record["matched_title"] == TITLE


async def test_a_paper_found_by_title_without_ids_is_still_marked_as_given(tmp_path) -> None:
    bare = dataclasses.replace(_paper(doi=""), source_records=())
    lit = FixtureLiterature(by_query={TITLE: [bare]})
    papers, (record,) = await reference_resolve.resolve(_ctx(tmp_path, lit, TITLE))
    assert record["status"] == "resolved" and record["matched_id"]
    (paper,) = papers
    assert [r.provider for r in paper.source_records] == [RESEARCHER_PROVIDER]
    assert paper.source_records[0].source_id == record["matched_id"]


def test_title_match_counts_the_titles_words_found_in_the_citation() -> None:
    match = reference_resolve.title_match
    assert match("Smith 2020: Deep sleep and exams, Nature", "Deep sleep and exams") == 1
    assert match("deep sleep exams", "Deep sleep, and the exams!") == 1
    assert match("deep sleep exams grades", "Deep sleep exams grades focus") == 0.8  # 4 of 5
    # a title of fewer than three words is too short to judge
    assert match("Sleep and memory", "Sleep memory") == 0.0


async def test_the_threshold_is_inclusive(tmp_path) -> None:
    assert reference_resolve.TITLE_THRESHOLD == 0.85
    words = [f"w{i}" for i in range(20)]
    title = " ".join(words)
    at_threshold = " ".join(words[:17])  # 17 of 20 title words: exactly 0.85
    assert reference_resolve.title_match(at_threshold, title) == 0.85
    lit = FixtureLiterature(by_query={at_threshold: [_paper(title)]})
    assert (await _one(tmp_path, lit, at_threshold))["status"] == "resolved"
    below = " ".join(words[:16])  # 0.80
    lit = FixtureLiterature(by_query={below: [_paper(title)]})
    record = await _one(tmp_path, lit, below)
    assert record["status"] == "not_found" and "0.80" in record["reason"]


async def test_the_margin_is_inclusive_and_a_closer_runner_up_makes_it_ambiguous(tmp_path) -> None:
    assert reference_resolve.TITLE_MARGIN == 0.15
    words = [f"w{i}" for i in range(20)]
    citation = " ".join(words)
    best = _paper(" ".join([*words[:19], "y1"]), doi="10.5555/best")  # 0.95
    # 16 of 20 title words are in the citation: 0.80, exactly 0.15 below the best
    edge = _paper(" ".join([*words[:16], "x1", "x2", "x3", "x4"]), doi="10.5555/edge")
    lit = FixtureLiterature(by_query={citation: [edge, best]})
    record = await _one(tmp_path, lit, citation)
    assert record["status"] == "resolved" and record["matched_id"] == "10.5555/best"
    # 17 of 20: 0.85, only 0.10 below
    near_title = " ".join([*words[:17], "x1", "x2", "x3"])
    lit = FixtureLiterature(by_query={citation: [_paper(near_title, doi="10.5555/near"), best]})
    record = await _one(tmp_path, lit, citation)
    assert record["status"] == "ambiguous" and "matched_id" not in record
    assert near_title in record["reason"]


async def test_the_only_title_fully_in_the_citation_wins_over_a_near_twin(tmp_path) -> None:
    # Live run 10-22: "Dense Passage Retrieval for Open-Domain Question Answering" next to
    # "Dense Hierarchical Retrieval for Open-domain Question Answering" (6 of 7 words: 0.857).
    lit = FixtureLiterature(by_query={SIX: [_paper(SEVEN, "10.5555/b"), _paper(SIX, "10.5555/a")]})
    record = await _one(tmp_path, lit, SIX)
    assert record["status"] == "resolved" and record["matched_id"] == "10.5555/a"


async def test_two_titles_fully_in_the_citation_are_ambiguous(tmp_path) -> None:
    twin = _paper(SIX + " revisited", "10.5555/b")  # every word of SIX is in the citation below
    citation = SIX + " revisited"
    lit = FixtureLiterature(by_query={citation: [_paper(SIX, "10.5555/a"), twin]})
    record = await _one(tmp_path, lit, citation)
    assert record["status"] == "ambiguous"


async def test_a_title_search_that_finds_nothing_is_not_found(tmp_path) -> None:
    record = await _one(tmp_path, FixtureLiterature(by_query={TITLE: []}), TITLE)
    assert record["status"] == "not_found" and record["via"] == "title"


async def test_a_title_search_with_a_source_down_and_no_results_is_a_failed_lookup(
    tmp_path,
) -> None:
    lit = FixtureLiterature(by_query={TITLE: []}, source_errors={"openalex": "HTTP 429"})
    record = await _one(tmp_path, lit, TITLE)
    assert record["status"] == "lookup_failed" and "429" in record["reason"]


def test_only_a_clean_404_means_not_found() -> None:
    def report(*errors: str) -> SearchReport:
        return SearchReport(per_source={"openalex": SourceStats(errors=list(errors))})

    key = "doi:10.1/x"
    failure = reference_resolve._failure
    assert failure(report(), key)[0] == "not_found"
    assert failure(report(f"'{key}': HTTP 404"), key)[0] == "not_found"
    mixed = report(f"'{key}': HTTP 404", f"'{key}': HTTP 429 (rate limited)")
    assert failure(mixed, key)[0] == "lookup_failed"
    # an error about another key says nothing about this one
    assert failure(report("'doi:10.9/y': HTTP 500"), key)[0] == "not_found"


async def test_a_search_that_raises_is_a_failed_lookup(tmp_path) -> None:
    lit = FixtureLiterature(by_query={TITLE: [_paper()]})

    async def boom(*_args: Any, **_kwargs: Any) -> SearchReport:
        raise RuntimeError("down")

    lit.search = boom  # type: ignore[method-assign]
    record = await _one(tmp_path, lit, TITLE)
    assert record["status"] == "lookup_failed" and "RuntimeError" in record["reason"]


# -- the collect step -------------------------------------------------------------------------


async def test_every_status_is_in_the_search_meta_and_only_resolved_ones_join_the_pool(
    tmp_path,
) -> None:
    again = SEVEN  # both titles below are fully in it: ambiguous
    lit = FixtureLiterature(
        by_doi={"10.5555/given.1": _paper()},
        by_query={again: [_paper(SEVEN, "10.5555/a"), _paper(f"{SIX} {SEVEN}", "10.5555/b")]},
    )
    ctx = _ctx(tmp_path, lit, "doi:10.5555/given.1", again, "arXiv:2101.00009", "Napping study")
    warnings = await literature_collect.run(ctx)
    meta = ctx.artifacts.read_json(4, "search_meta.json")
    assert [r["status"] for r in meta["references"]] == [
        "resolved",
        "ambiguous",
        "not_found",
        "not_found",
    ]
    rows = ctx.artifacts.read_jsonl(4, "candidates.jsonl")
    assert len(rows) == len(make_fixture_papers()) + 1
    assert meta["references"][0]["paper_id"] in {r["paper_id"] for r in rows}
    assert sum("was not added to the candidates" in w for w in warnings) == 3
    assert any("(ambiguous)" in w for w in warnings)


async def test_two_references_to_one_paper_both_get_its_paper_id(tmp_path) -> None:
    lit = FixtureLiterature(by_doi={"10.5555/given.1": _paper()}, by_query={TITLE: [_paper()]})
    ctx = _ctx(tmp_path, lit, "doi:10.5555/given.1", TITLE)
    await literature_collect.run(ctx)
    first, second = ctx.artifacts.read_json(4, "search_meta.json")["references"]
    assert first["paper_id"] and first["paper_id"] == second["paper_id"]


# -- screening says why a named paper is out --------------------------------------------------


def test_a_named_paper_that_is_screened_out_says_why() -> None:
    given = {"paper_id": "p-1", "source_records": [{"provider": RESEARCHER_PROVIDER}]}
    plain = {"paper_id": "p-2", "source_records": [{"provider": "openalex"}]}
    decisions = [
        {"paper_id": "p-1", "title": "Named", "decision": "rejected", "reason": "off topic"},
        {"paper_id": "p-2", "title": "Other", "decision": "rejected", "reason": "weak"},
        {"paper_id": "p-3", "title": "Kept", "decision": "kept", "reason": "good"},
    ]
    notes = literature_screen._given_outcomes([given, plain], decisions)
    assert notes == [
        "reference 'Named' (named by the researcher) is not on the shortlist (rejected): off topic"
    ]
    assert decisions[0]["given_by_researcher"] is True
    assert "given_by_researcher" not in decisions[1]


def test_a_named_paper_the_reviewer_left_unscored_stays_unscored_and_is_named_in_a_warning() -> (
    None
):
    given = {
        "paper_id": "p-1",
        "title": "Named",
        "source_records": [{"provider": RESEARCHER_PROVIDER}],
    }
    decisions = [
        {
            "paper_id": "p-1", "title": "Named", "decision": "unscored",
            "reason": "the reviewer left it out", "relevance_score": None, "quality_score": None,
        },
    ]  # fmt: skip
    shortlist: list[dict[str, Any]] = []
    assert literature_screen._keep_given([given], decisions, shortlist) == []
    assert decisions[0]["decision"] == "unscored"
    notes = literature_screen._given_outcomes([given], decisions)
    assert len(notes) == 1 and "'Named'" in notes[0] and "(unscored)" in notes[0]
    # the stage contract accepts it: no scores on an unscored paper, none on the shortlist
    kept = {"paper_id": "p-2", "title": "Kept", "decision": "kept", "reason": "good",
            "relevance_score": 0.9, "quality_score": 0.8}  # fmt: skip
    other = {"paper_id": "p-2", "source_records": [{"provider": "openalex"}]}
    row = {**other, "relevance_score": 0.9, "quality_score": 0.8, "keep_reason": "good"}
    findings = check_screen([given, other], [row], {"decisions": [*decisions, kept]})
    assert not findings.errors


def test_a_kept_named_paper_is_marked_and_needs_no_note() -> None:
    given = {"paper_id": "p-1", "source_records": [{"provider": RESEARCHER_PROVIDER}]}
    decisions = [{"paper_id": "p-1", "title": "Named", "decision": "kept", "reason": "good"}]
    assert literature_screen._given_outcomes([given], decisions) == []
    assert decisions[0]["given_by_researcher"] is True


# -- the prompt block -------------------------------------------------------------------------


def test_the_block_shows_clarifications_and_amendments(tmp_path) -> None:
    ctx = _ctx(
        tmp_path,
        FixtureLiterature(),
        intent_kind="test",
        intent_text="Decide whether to fund the pilot",
        clarifications=(
            Clarification(question="Which students?", answer="First-year undergraduates"),
            Clarification(question="Which outcome?", answer="Final exam grade"),
        ),
        amendments=(
            Amendment(
                version=2,
                fields=["problem"],
                reason="The pilot moved to graduate students",
                at=datetime(2026, 10, 1, tzinfo=UTC),
            ),
        ),
    )
    assert case_block(ctx).splitlines() == [
        "Research case:",
        "- Intent (check a claim the researcher already holds): Decide whether to fund the pilot",
        "- Clarification the researcher gave: asked 'Which students?'; "
        "answered 'First-year undergraduates'",
        "- Clarification the researcher gave: asked 'Which outcome?'; answered 'Final exam grade'",
        "- Amendment to the case (version 2): The pilot moved to graduate students",
    ]


def test_a_case_with_only_clarifications_still_gets_a_block(tmp_path) -> None:
    ctx = _ctx(
        tmp_path,
        FixtureLiterature(),
        clarifications=(Clarification(question="Why?", answer="Because"),),
    )
    assert case_block(ctx) == (
        "Research case:\n- Clarification the researcher gave: asked 'Why?'; answered 'Because'\n"
    )


# -- the id lookup of the real providers ------------------------------------------------------


def _providers(handler) -> MultiSourceSearch:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    async def no_sleep(_: float) -> None:
        return None

    common: dict[str, Any] = {"max_retries": 0, "sleep": no_sleep}
    return MultiSourceSearch(
        [
            OpenAlexProvider(client, min_interval=0, **common),
            SemanticScholarProvider(client, min_interval=0, **common),
        ],
        inter_query_delay=0,
        sleep=no_sleep,
    )


async def test_lookup_id_asks_only_the_named_provider() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url.path))
        body = {"paperId": "abc", "title": "Sleep and exams", "year": 2020, "externalIds": {}}
        return httpx.Response(200, json=body)

    report = await _providers(handler).lookup_id("semantic_scholar", "abc")
    assert seen == ["/graph/v1/paper/abc"]
    assert [p.title for p in report.papers] == ["Sleep and exams"] and report.skipped == []


async def test_lookup_id_reports_an_id_the_source_does_not_have() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={})

    report = await _providers(handler).lookup_id("openalex", "W1")
    assert report.papers == [] and report.skipped == ["W1"]
    assert len(report.errors) == 1 and "id:W1" in report.errors[0] and "404" in report.errors[0]


async def test_lookup_id_skips_a_provider_that_is_not_configured() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no request expected")

    report = await _providers(handler).lookup_id("arxiv", "2101.00001")
    assert report.papers == [] and report.skipped == ["2101.00001"]


# -- review fixes -----------------------------------------------------------------------------


def test_a_paper_only_the_researcher_names_has_no_known_citation_count() -> None:
    def row(*providers: str) -> dict[str, Any]:
        return {"source_records": [{"provider": p} for p in providers]}

    assert not literature_screen.citations_known(row(RESEARCHER_PROVIDER))
    assert not literature_screen.citations_known(row(RESEARCHER_PROVIDER, "arxiv"))
    assert literature_screen.citations_known(row(RESEARCHER_PROVIDER, "openalex"))
    assert literature_screen.citations_known({"source_records": []})


@pytest.mark.parametrize(
    ("provider", "marker"), [(OpenAlexProvider, "doi:"), (SemanticScholarProvider, "DOI:")]
)
async def test_a_doi_cannot_change_the_lookup_path(provider, marker) -> None:
    seen: list[httpx.URL] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url)
        return httpx.Response(404, json={})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    async def no_sleep(_: float) -> None:
        return None

    source = provider(client, max_retries=0, sleep=no_sleep, min_interval=0)
    with pytest.raises(Exception):  # noqa: B017 - a 404 is an error; only the URL matters here
        await source.lookup("10.1/x/../../authors?q=1")
    (url,) = seen
    assert url.raw_path.decode().startswith(("/works/", "/graph/v1/paper/"))
    assert f"{marker}10.1%2Fx%2F..%2F..%2Fauthors%3Fq%3D1" in url.raw_path.decode()
    assert "q=1" not in url.query.decode()


async def test_title_searches_wait_between_them_but_not_before_the_first(tmp_path) -> None:
    waits: list[float] = []

    async def record(delay: float) -> None:
        waits.append(delay)

    ctx = _ctx(tmp_path, FixtureLiterature(), "First paper title words", "Second one, other words")
    ctx = dataclasses.replace(
        ctx,
        sleep=record,
        settings=HypothesisSettings(stage_max_retries=0, literature_inter_query_delay_sec=2.5),
    )
    await reference_resolve.resolve(ctx)
    assert waits == [2.5]  # two title searches: one wait, none before the first


async def test_id_lookups_do_not_wait(tmp_path) -> None:
    waits: list[float] = []

    async def record(delay: float) -> None:
        waits.append(delay)

    ctx = _ctx(tmp_path, FixtureLiterature(), "arXiv:2101.00001", "doi:10.5555/a.1")
    ctx = dataclasses.replace(
        ctx,
        sleep=record,
        settings=HypothesisSettings(stage_max_retries=0, literature_inter_query_delay_sec=2.5),
    )
    await reference_resolve.resolve(ctx)
    assert waits == []
