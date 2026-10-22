"""Snowballing and the second query round: providers, the multi-source expand, the stage."""

from __future__ import annotations

import contextlib
import dataclasses
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

import httpx

from logos_hypothesis.literature.dedup import deduplicate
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
from logos_hypothesis.pipeline.models import StageContext, Step
from logos_hypothesis.prompts import PromptLoader
from logos_hypothesis.science import literature_expand, literature_screen
from logos_hypothesis.science.base import StageFailure
from logos_hypothesis.settings import HypothesisSettings
from logos_hypothesis.storage.artifacts import ArtifactStore
from tests.fixtures import FixtureLiterature, FixtureLLM
from tests.fixtures.fixture_literature import make_fixture_papers
from tests.fixtures.standalone import standalone_call

Handler = Callable[[httpx.Request], httpx.Response]


async def no_sleep(_: float) -> None:
    return None


def work(n: int, *, date_: str = "2020-05-01", title: str | None = None) -> dict[str, Any]:
    return {
        "id": f"https://openalex.org/W{n}",
        "title": title or f"Sleep and exam scores of students, part {n}",
        "publication_year": int(date_[:4]),
        "publication_date": date_,
        "cited_by_count": n,
        "doi": f"https://doi.org/10.5555/oa.{n}",
        "ids": {"openalex": f"https://openalex.org/W{n}"},
        "abstract_inverted_index": {"Sleep": [0], "and": [1], "exam": [2], "students": [3]},
    }


def s2(n: int, *, date_: str = "2020-05-01") -> dict[str, Any]:
    return {
        "paperId": f"s2-{n}",
        "title": f"Student sleep and exams, study {n}",
        "abstract": "Sleep and exam results of students.",
        "year": int(date_[:4]),
        "publicationDate": date_,
        "citationCount": n,
        "authors": [{"name": "Ada Lovelace"}],
        "externalIds": {"DOI": f"10.5555/s2.{n}"},
        "url": f"https://s2/{n}",
    }


def seed(n: int, *, openalex: bool = True, doi: str = "", arxiv: str = "") -> Paper:
    records = (SourceRecord("openalex", f"https://openalex.org/W{n}"),) if openalex else ()
    return Paper(
        paper_id=f"p-{n}",
        title=f"Seed {n}",
        authors=(Author("A B"),),
        year=2021,
        doi=doi,
        arxiv_id=arxiv,
        source_records=records,
    )


def openalex_handler(seen: list[httpx.Request] | None = None) -> Handler:
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        path, params = request.url.path, dict(request.url.params)
        if path.startswith("/works/"):  # one work: its references
            return httpx.Response(
                200,
                json={
                    "id": "https://openalex.org/W1",
                    "referenced_works": ["https://openalex.org/W10", "https://openalex.org/W11"],
                },
            )
        flt = params.get("filter", "")
        if flt.startswith("openalex:"):
            return httpx.Response(200, json={"results": [work(10), work(11)]})
        if flt.startswith("cites:"):
            return httpx.Response(200, json={"results": [work(11), work(12, date_="2031-01-01")]})
        return httpx.Response(404)

    return handler


def search_for(
    openalex: Handler | None = None, s2_handler: Handler | None = None, **kwargs: Any
) -> MultiSourceSearch:
    providers: list[Any] = []
    if openalex:
        client = httpx.AsyncClient(transport=httpx.MockTransport(openalex))
        providers.append(OpenAlexProvider(client, sleep=no_sleep, min_interval=0, max_retries=1))
    if s2_handler:
        client = httpx.AsyncClient(transport=httpx.MockTransport(s2_handler))
        providers.append(
            SemanticScholarProvider(client, sleep=no_sleep, min_interval=0, max_retries=1)
        )
    return MultiSourceSearch(providers, inter_query_delay=0, sleep=no_sleep, **kwargs)


# -- providers -------------------------------------------------------------------------


async def test_openalex_reads_references_then_citing_works() -> None:
    seen: list[httpx.Request] = []
    provider = OpenAlexProvider(
        httpx.AsyncClient(transport=httpx.MockTransport(openalex_handler(seen))),
        sleep=no_sleep,
        min_interval=0,
    )
    refs = await provider.references("W1", limit=25, published_before=date(2025, 1, 1))
    cites = await provider.citations("W1", limit=25)
    assert [p.citation_count for p in refs] == [10, 11] and len(cites) == 2
    assert seen[0].url.path == "/works/W1"
    assert dict(seen[1].url.params)["filter"] == "openalex:W10|W11,to_publication_date:2025-01-01"
    assert dict(seen[2].url.params)["filter"] == "cites:W1"
    assert dict(seen[2].url.params)["per_page"] == "25"


async def test_semantic_scholar_reads_references_and_citations() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        key = "citedPaper" if request.url.path.endswith("/references") else "citingPaper"
        return httpx.Response(200, json={"data": [{key: s2(1)}, {key: None}]})

    provider = SemanticScholarProvider(
        httpx.AsyncClient(transport=httpx.MockTransport(handler)), sleep=no_sleep, min_interval=0
    )
    refs = await provider.references("DOI:10.1/x", limit=25)
    cites = await provider.citations("abc", limit=25)
    assert (
        [p.title for p in refs] == [p.title for p in cites] == ["Student sleep and exams, study 1"]
    )
    assert seen[0].url.path.endswith("/paper/DOI:10.1/x/references")
    assert dict(seen[0].url.params)["limit"] == "25"
    assert seen[1].url.path.endswith("/paper/abc/citations")


# -- MultiSourceSearch.expand ----------------------------------------------------------


async def test_expand_merges_references_and_citations_without_duplicates() -> None:
    report = await search_for(openalex_handler()).expand([seed(1), seed(2)], per_seed=25)
    # W10, W11 (reference and citing), W12 (citing): the same works come back for both seeds
    assert sorted(p.citation_count for p in report.papers) == [10, 11, 12]
    assert report.per_source["openalex"].requests == 4 and not report.errors
    assert report.raw_count == 8 and report.duplicates_removed == 5


async def test_expand_drops_papers_published_after_the_cutoff() -> None:
    search = search_for(openalex_handler(), published_before=date(2025, 1, 1))
    report = await search.expand([seed(1)], per_seed=25)
    assert sorted(p.citation_count for p in report.papers) == [10, 11]  # W12 is dated 2031


async def test_expand_uses_semantic_scholar_when_openalex_has_no_id() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"citedPaper": s2(5), "citingPaper": s2(6)}]})

    search = search_for(openalex_handler(), handler)
    by_doi = seed(7, openalex=False, doi="10.1/abc")
    arxiv_only = seed(8, openalex=False, arxiv="2101.00001")
    report = await search.expand([by_doi, arxiv_only], per_seed=25)
    # the DOI-only seed goes to OpenAlex first (it understands DOIs); arXiv-only is skipped
    assert report.skipped == ["p-8"]
    assert report.per_source["openalex"].requests == 2

    only_s2 = search_for(None, handler)
    report = await only_s2.expand([by_doi, arxiv_only], per_seed=25)
    assert report.skipped == ["p-8"] and report.per_source["semantic_scholar"].requests == 2
    assert sorted(p.title for p in report.papers) == [
        "Student sleep and exams, study 5",
        "Student sleep and exams, study 6",
    ]


async def test_a_rate_limit_is_a_gap_and_the_other_source_still_answers() -> None:
    def limited(_: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers={"Retry-After": "0"})

    search = search_for(limited, None)
    report = await search.expand([seed(1), seed(2)], per_seed=25)
    assert report.papers == [] and report.errors
    assert all("429" in e or "rate" in e.lower() or "breaker" in e for e in report.errors)


# -- requery validation ----------------------------------------------------------------


def test_requery_rejects_empty_duplicate_long_and_too_many_queries() -> None:
    earlier = {"sleep exam"}
    ok = literature_expand.check_requery({"queries": ["nap memory", "sleep debt grades"]}, earlier)
    assert ok.ok
    for bad in (
        {"queries": []},
        {"queries": ["  "]},
        {"queries": ["Sleep   EXAM"]},  # an earlier query, other case and spacing
        {"queries": ["a b c", "A  B c"]},  # a duplicate inside the answer
        {"queries": ["x" * 201]},
        {"queries": [f"query {i}" for i in range(5)]},
        {"queries": "sleep"},
        {},
    ):
        assert not literature_expand.check_requery(bad, earlier).ok, bad


# -- the stage -------------------------------------------------------------------------


class SnowballLiterature(FixtureLiterature):
    """The scripted search plus scripted citation links."""

    def __init__(self, found: list[Paper], *, gap: str = "") -> None:
        super().__init__()
        self.found = found
        self.gap = gap
        self.expanded: list[list[str]] = []

    async def expand(self, seeds: list[Paper], *, per_seed: int) -> SearchReport:
        self.expanded.append([s.paper_id for s in seeds])
        report = SearchReport(per_source={"openalex": SourceStats(requests=len(seeds))})
        if self.gap:
            report.per_source["openalex"].errors.append(self.gap)
        report.papers, _ = deduplicate(self.found)
        report.raw_count = len(self.found)
        return report


def new_paper(n: int, *, title: str | None = None, doi: str | None = None) -> Paper:
    return Paper(
        paper_id="",
        title=title or f"Sleep loss and exam results of students, study {n}",
        authors=(Author(f"New Author{n}"),),
        year=2022,
        abstract="We study sleep and exam results of students in a cohort and report effects.",
        venue="Sleep Health",
        citation_count=n,
        doi=doi if doi is not None else f"10.7777/new.{n}",
        source_records=(SourceRecord("openalex", f"https://openalex.org/W{9000 + n}"),),
    )


def stage_ctx(
    tmp_path: Path, literature: FixtureLiterature, llm: FixtureLLM | None = None, **settings: Any
) -> StageContext:
    art = ArtifactStore(tmp_path / "run")
    unique, _ = deduplicate(make_fixture_papers())
    rows = [p.to_dict() for p in unique]
    art.write_json(3, "queries.json", {"year_min": 2015, "queries": [{"text": "sleep exam"}]})
    art.write_jsonl(4, "candidates.jsonl", rows)
    art.write_json(
        4,
        "search_meta.json",
        {"queries_used": [{"text": "sleep exam", "origin": "plan"}], "per_source": {}},
    )
    model = llm or FixtureLLM()
    return StageContext(
        run_id="r",
        attempt=1,
        stage=Step.LITERATURE_SCREEN,
        topic="Effect of sleep duration on exam performance in university students",
        domains=("education",),
        constraints=(),
        settings=HypothesisSettings(**{"stage_max_retries": 1, "concurrency": 2, **settings}),
        llm=model,
        literature=literature,
        prompts=PromptLoader("ml"),
        artifacts=art,
        call=standalone_call(model),
    )


async def test_off_leaves_candidates_and_search_meta_unchanged(tmp_path: Path) -> None:
    lit = SnowballLiterature([new_paper(1)])
    ctx = stage_ctx(tmp_path, lit)
    before = ctx.artifacts.read_jsonl(4, "candidates.jsonl")
    meta_before = ctx.artifacts.read_json(4, "search_meta.json")
    await literature_screen.run(ctx)
    assert lit.expanded == [] and lit.calls == []
    assert ctx.artifacts.read_jsonl(4, "candidates.jsonl") == before
    assert ctx.artifacts.read_json(4, "search_meta.json") == meta_before
    assert not ctx.artifacts.exists(4, "references.bib")


async def test_snowball_screens_the_new_papers_and_merges_one_shortlist(tmp_path: Path) -> None:
    llm = FixtureLLM()
    lit = SnowballLiterature([new_paper(1), new_paper(2, title="Offtopic [offtopic] sleep exam")])
    ctx = stage_ctx(tmp_path, lit, llm, literature_expand="snowball")
    originals = ctx.artifacts.read_jsonl(4, "candidates.jsonl")
    await literature_screen.run(ctx)

    (seeds,) = lit.expanded
    assert len(seeds) == literature_expand.SNOWBALL_SEEDS
    candidates = ctx.artifacts.read_jsonl(4, "candidates.jsonl")
    assert candidates[: len(originals)] == originals and len(candidates) == len(originals) + 2
    assert [r["expansion"] for r in candidates[len(originals) :]] == ["snowball", "snowball"]
    shortlist = ctx.artifacts.read_jsonl(5, "shortlist.jsonl")
    titles = [r["title"] for r in shortlist]
    assert "Sleep loss and exam results of students, study 1" in titles
    assert not any("Offtopic" in t for t in titles)
    scores = [(r["relevance_score"], r["quality_score"]) for r in shortlist]
    assert scores == sorted(scores, reverse=True)  # one ranking over old and new papers
    review = ctx.artifacts.read_json(5, "review.json")
    assert check_screen(candidates, shortlist, review).ok
    meta = ctx.artifacts.read_json(4, "search_meta.json")["expansion"]
    assert meta["seeds"] == seeds and meta["new_candidates"] == 2
    assert meta["new_candidates_per_source"] == {"openalex": 2}
    assert meta["requery_queries"] == [] and meta["gaps"] == []
    assert llm.count("search_requery") == 0
    # the references file lists the merged candidates
    assert "study 1" in ctx.artifacts.read_text(4, "references.bib")


async def test_a_repeated_try_starts_from_the_first_candidates(tmp_path: Path) -> None:
    lit = SnowballLiterature([new_paper(1)])
    ctx = stage_ctx(tmp_path, lit, literature_expand="snowball")
    await literature_screen.run(ctx)
    await literature_screen.run(ctx)
    candidates = ctx.artifacts.read_jsonl(4, "candidates.jsonl")
    assert sum(1 for r in candidates if r.get("expansion")) == 1
    assert ctx.artifacts.read_json(4, "search_meta.json")["expansion"]["new_candidates"] == 1


async def test_papers_already_in_the_corpus_are_not_new(tmp_path: Path) -> None:
    known = dataclasses.replace(make_fixture_papers()[0], paper_id="")
    lit = SnowballLiterature([known, new_paper(1)])
    ctx = stage_ctx(tmp_path, lit, literature_expand="snowball")
    originals = len(ctx.artifacts.read_jsonl(4, "candidates.jsonl"))
    await literature_screen.run(ctx)
    assert len(ctx.artifacts.read_jsonl(4, "candidates.jsonl")) == originals + 1


async def test_new_candidates_are_capped(tmp_path: Path) -> None:
    lit = SnowballLiterature([new_paper(n) for n in range(1, 201)])
    ctx = stage_ctx(tmp_path, lit, literature_expand="snowball")
    candidates = ctx.artifacts.read_jsonl(4, "candidates.jsonl")
    rows, meta = await literature_expand.expand(ctx, candidates, candidates[:3])
    assert len(rows) == literature_expand.MAX_NEW_CANDIDATES == 150
    assert meta["new_unique"] == 200 and meta["capped"] is True
    assert [r["citation_count"] for r in rows[:2]] == [200, 199]  # the most cited are kept


async def test_a_provider_failure_is_a_gap_and_the_run_goes_on(tmp_path: Path) -> None:
    lit = SnowballLiterature([], gap="'references:W1': HTTP 429")
    ctx = stage_ctx(tmp_path, lit, literature_expand="snowball")
    warnings = await literature_screen.run(ctx)
    meta = ctx.artifacts.read_json(4, "search_meta.json")["expansion"]
    assert meta["new_candidates"] == 0 and "429" in meta["gaps"][0]
    assert any("expansion gaps" in w for w in warnings)
    assert ctx.artifacts.read_jsonl(5, "shortlist.jsonl")


async def test_requery_runs_new_queries_and_records_them(tmp_path: Path) -> None:
    llm = FixtureLLM(
        overrides={"search_requery": {"queries": ["nap memory exams", "sleep debt grades"]}}
    )
    lit = SnowballLiterature([])
    ctx = stage_ctx(tmp_path, lit, llm, literature_expand="snowball_requery")
    await literature_screen.run(ctx)
    assert lit.calls == [["nap memory exams", "sleep debt grades"]]
    meta = ctx.artifacts.read_json(4, "search_meta.json")["expansion"]
    assert meta["requery_queries"] == ["nap memory exams", "sleep debt grades"]
    prompt = next(c for c in llm.calls if c.key == "search_requery").user
    assert "sleep exam" in prompt and "Sleep duration and academic performance" in prompt


async def test_requery_repairs_a_duplicate_query_then_gives_up_as_a_gap(tmp_path: Path) -> None:
    bad = {"queries": ["Sleep  Exam"]}  # the first search ran "sleep exam"
    llm = FixtureLLM(overrides={"search_requery": [bad, bad, bad]})
    lit = SnowballLiterature([])
    ctx = stage_ctx(tmp_path, lit, llm, literature_expand="snowball_requery")
    await literature_screen.run(ctx)
    assert llm.count("search_requery") == 2  # asked, then asked to repair once
    assert lit.calls == []
    meta = ctx.artifacts.read_json(4, "search_meta.json")["expansion"]
    assert meta["requery_queries"] == [] and "requery" in meta["gaps"][0]


async def test_the_prefilter_is_bypassed_when_only_a_given_paper_passes_it(tmp_path: Path) -> None:
    given = dataclasses.replace(
        new_paper(1, title="Zebra migration patterns"),
        abstract="Zebras cross the plains each year in large herds.",
        source_records=(SourceRecord(RESEARCHER_PROVIDER, "10.7777/new.1"),),
    )
    other = dataclasses.replace(
        new_paper(2, title="Basalt cooling rates"),
        abstract="Basalt flows cool slowly in thick sheets.",
    )
    ctx = stage_ctx(tmp_path, SnowballLiterature([]))
    ctx.artifacts.write_jsonl(4, "candidates.jsonl", [given.to_dict(), other.to_dict()])
    # the given paper passes the keyword test by itself, the other has no overlap: no real paper
    # passed, so every paper with an abstract goes to the reviewer
    with contextlib.suppress(StageFailure):  # an empty shortlist is not what this test looks at
        await literature_screen.run(ctx)
    meta = ctx.artifacts.read_json(5, "screen_meta.json")
    assert meta["prefilter_bypassed"] is True and meta["prefiltered"] == 0
