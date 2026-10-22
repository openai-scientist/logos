"""The research case in the hypothesis stage: the prompt block and the references it names."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import httpx
from logos_contract.case import Reference

from logos_hypothesis.literature.models import RESEARCHER_PROVIDER, Paper, SourceRecord
from logos_hypothesis.literature.providers.openalex import OpenAlexProvider
from logos_hypothesis.literature.providers.semantic_scholar import SemanticScholarProvider
from logos_hypothesis.literature.search import MultiSourceSearch
from logos_hypothesis.pipeline.models import CaseContext, StageContext, Step
from logos_hypothesis.prompts import PromptLoader
from logos_hypothesis.science import literature_collect, literature_screen
from logos_hypothesis.science.base import case_block
from logos_hypothesis.settings import HypothesisSettings
from logos_hypothesis.storage.artifacts import ArtifactStore
from tests.fixtures import FixtureLiterature, FixtureLLM
from tests.fixtures.fixture_literature import make_fixture_papers

GIVEN_DOI = "10.5555/given.1"


def _ctx(tmp_path: Path, case: CaseContext, literature: Any = None, **settings: Any):
    art = ArtifactStore(tmp_path / "run")
    art.write_json(3, "queries.json", {"year_min": 0, "queries": [{"text": "sleep exam scores"}]})
    return StageContext(
        run_id="r",
        attempt=1,
        stage=Step.LITERATURE_COLLECT,
        topic="Effect of sleep duration on exam performance in university students",
        domains=("education",),
        constraints=(),
        settings=HypothesisSettings(
            **{"stage_max_retries": 0, "literature_inter_query_delay_sec": 0, **settings}
        ),
        llm=FixtureLLM(),
        literature=literature or FixtureLiterature(),
        prompts=PromptLoader("ml"),
        artifacts=art,
        case=case,
    )


def _given_paper(doi: str = GIVEN_DOI, **fields: Any) -> Paper:
    return Paper(
        paper_id="",
        title="Sleep and exams: the study the researcher named",
        year=2020,
        abstract="We study sleep and exam results.",
        doi=doi,
        citation_count=3,
        source_records=(SourceRecord("openalex", "W42", "https://openalex.org/W42"),),
        **fields,
    )


# -- the prompt block -----------------------------------------------------------------------


def test_the_block_is_absent_for_an_empty_case_and_prompts_render_as_before(tmp_path) -> None:
    ctx = _ctx(tmp_path, CaseContext())
    assert case_block(ctx) == ""
    prompt = ctx.prompts.render(
        "topic_init", topic="t", domains="d", constraints="c", feedback="", dataset_block="",
        case_block=case_block(ctx),
    )  # fmt: skip
    assert "Research case" not in prompt.user
    assert prompt.user.startswith("Topic: t\nDomains: d")


def test_the_block_shows_what_the_case_says_and_leaves_out_what_it_does_not(tmp_path) -> None:
    minimal = CaseContext(intent_kind="test", intent_text="Decide whether to fund the pilot")
    block = case_block(_ctx(tmp_path, minimal))
    assert block == (
        "Research case:\n- Intent (check a claim the researcher already holds): "
        "Decide whether to fund the pilot\n"
    )
    full = dataclasses.replace(
        minimal,
        context="A pilot at two universities",
        assumptions=("students are adults",),
        success_criteria=("one testable claim",),
        references=(
            Reference(citation=f"doi:{GIVEN_DOI}"),
            Reference(citation="Smith 2020, Sleep and exams", note="the key study"),
        ),
    )
    block = case_block(_ctx(tmp_path, full))
    for line in (
        "- Context: A pilot at two universities",
        "- Assumptions the research lead made: students are adults",
        "- Success criteria: one testable claim",
        "(looked up in the literature search): Smith 2020, Sleep and exams (the key study)",
    ):
        assert line in block
    # a reference with a DOI is retrieved, not described to the model
    assert GIVEN_DOI not in block


# -- references with a DOI --------------------------------------------------------------------


def _case_with(*citations: str) -> CaseContext:
    return CaseContext(
        intent_kind="explain",
        intent_text="Understand what drives exam performance",
        references=tuple(Reference(citation=c) for c in citations),
    )


async def test_a_reference_with_a_doi_reaches_the_candidate_pool_marked_as_given(tmp_path) -> None:
    lit = FixtureLiterature(by_doi={GIVEN_DOI: _given_paper()})
    ctx = _ctx(
        tmp_path, _case_with(f"https://doi.org/{GIVEN_DOI}", "A paper with no DOI at all"), lit
    )
    warnings = await literature_collect.run(ctx)

    assert lit.looked_up == [GIVEN_DOI]  # the DOI only, once; a title is searched, not looked up
    rows = ctx.artifacts.read_jsonl(4, "candidates.jsonl")
    (given,) = [r for r in rows if r["doi"] == GIVEN_DOI]
    assert RESEARCHER_PROVIDER in {s["provider"] for s in given["source_records"]}
    assert all(s["source_id"] and s["retrieved_at"] for s in given["source_records"])
    assert len(rows) == len(make_fixture_papers()) + 1
    assert literature_screen.is_given(given)
    assert not any(literature_screen.is_given(r) for r in rows if r is not given)
    meta = ctx.artifacts.read_json(4, "search_meta.json")
    first, second = meta["references"]
    assert first == {
        "citation": f"https://doi.org/{GIVEN_DOI}",
        "status": "resolved",
        "via": "doi",
        "matched_id": GIVEN_DOI,
        "matched_title": given["title"],
        "paper_id": given["paper_id"],
    }
    # the title-only reference was searched for; no fixture paper has that title
    assert (second["status"], second["via"]) == ("not_found", "title")
    assert [w for w in warnings if "reference" in w] == [
        f"reference 'A paper with no DOI at all' was not added to the candidates "
        f"(not_found): {second['reason']}"
    ]
    assert GIVEN_DOI in ctx.artifacts.read_text(4, "references.bib")


async def test_a_given_paper_the_search_also_found_is_one_candidate_with_the_mark(tmp_path) -> None:
    found = make_fixture_papers()[0]
    lit = FixtureLiterature(by_doi={found.doi: found})
    ctx = _ctx(tmp_path, _case_with(f"doi:{found.doi}"), lit)
    await literature_collect.run(ctx)
    rows = ctx.artifacts.read_jsonl(4, "candidates.jsonl")
    same = [r for r in rows if r["doi"] == found.doi]
    assert len(same) == 1 and len(rows) == len(make_fixture_papers())
    providers = [s["provider"] for s in same[0]["source_records"]]
    assert providers.count("openalex") == 1 and RESEARCHER_PROVIDER in providers


async def test_a_lookup_that_finds_nothing_is_a_gap_not_a_failure(tmp_path) -> None:
    lit = FixtureLiterature()  # no record of the DOI: a 404
    ctx = _ctx(tmp_path, _case_with(f"doi:{GIVEN_DOI}"), lit)
    warnings = await literature_collect.run(ctx)

    assert any(GIVEN_DOI in w and "HTTP 404" in w for w in warnings)
    meta = ctx.artifacts.read_json(4, "search_meta.json")
    (gap,) = meta["references"]
    assert gap["citation"] == f"doi:{GIVEN_DOI}" and gap["via"] == "doi"
    assert gap["status"] == "not_found" and "HTTP 404" in gap["reason"]
    assert "matched_id" not in gap
    rows = ctx.artifacts.read_jsonl(4, "candidates.jsonl")
    assert len(rows) == len(make_fixture_papers())  # the search results are untouched
    # a 404 on a lookup is not a search error of the source
    assert not any("doi:" in e for e in meta["errors"])


async def test_a_lookup_that_raises_fails_every_reference_and_not_the_stage(tmp_path) -> None:
    lit = FixtureLiterature(lookup_error=RuntimeError("source exploded"))
    other = "10.5555/given.2"
    ctx = _ctx(tmp_path, _case_with(f"doi:{GIVEN_DOI}", f"doi:{other}"), lit)
    warnings = await literature_collect.run(ctx)
    meta = ctx.artifacts.read_json(4, "search_meta.json")
    assert [g["citation"] for g in meta["references"]] == [f"doi:{GIVEN_DOI}", f"doi:{other}"]
    assert all(
        g["status"] == "lookup_failed" and "RuntimeError" in g["reason"] for g in meta["references"]
    )
    assert sum("was not added to the candidates" in w for w in warnings) == 2


async def test_a_case_without_references_adds_nothing(tmp_path) -> None:
    lit = FixtureLiterature()
    ctx = _ctx(tmp_path, _case_with(), lit)
    await literature_collect.run(ctx)
    assert lit.looked_up == []
    assert "references" not in ctx.artifacts.read_json(4, "search_meta.json")


def test_screening_sends_a_given_paper_even_when_it_shares_no_keyword() -> None:
    given = {
        "paper_id": "p-1",
        "title": "Unrelated words",
        "abstract": "Nothing in common here.",
        "source_records": [{"provider": RESEARCHER_PROVIDER, "source_id": "10.1/x"}],
    }
    plain = {**given, "paper_id": "p-2", "source_records": [{"provider": "openalex"}]}
    to_screen, dropped = literature_screen.prefilter([given, plain], ["sleep", "exam", "students"])
    assert [r["paper_id"] for r in to_screen] == ["p-1"] and dropped == [plain]
    assert literature_screen._prompt_view(given)["given_by_researcher"] is True
    assert "given_by_researcher" not in literature_screen._prompt_view(plain)


# -- the DOI lookup of the real providers ---------------------------------------------------------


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


async def test_lookup_asks_the_next_source_when_the_first_has_no_record() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.host)
        if request.url.host == "api.openalex.org":
            return httpx.Response(404, json={"error": "not found"})
        return httpx.Response(
            200,
            json={
                "paperId": "s2id",
                "title": "Sleep and exams",
                "year": 2020,
                "externalIds": {"DOI": GIVEN_DOI},
            },
        )

    report = await _providers(handler).lookup([GIVEN_DOI])
    assert seen == ["api.openalex.org", "api.semanticscholar.org"]
    assert [p.doi for p in report.papers] == [GIVEN_DOI] and report.skipped == []
    assert report.errors and "doi:" in report.errors[0]  # the 404 of the first source is kept


async def test_lookup_reports_a_doi_no_source_knows() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={})

    report = await _providers(handler).lookup([GIVEN_DOI])
    assert report.papers == [] and report.skipped == [GIVEN_DOI]
    assert len(report.errors) == 2
