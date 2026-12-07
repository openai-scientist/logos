"""The ``published_before`` filter: provider request shape, post-filter and cache key."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import httpx

from logos_hypothesis.literature.models import Paper
from logos_hypothesis.literature.providers.arxiv import ArxivProvider
from logos_hypothesis.literature.providers.openalex import OpenAlexProvider
from logos_hypothesis.literature.providers.semantic_scholar import SemanticScholarProvider
from logos_hypothesis.literature.search import FileCache, MultiSourceSearch, build_literature
from logos_hypothesis.settings import HypothesisSettings

CUT = date(2026, 7, 9)


async def no_sleep(_: float) -> None:
    return None


def client(handler) -> httpx.AsyncClient:  # type: ignore[no-untyped-def]
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def dated(title: str, published: str = "", year: int = 0) -> Paper:
    return Paper(paper_id="", title=title, published=published, year=year)


def test_is_published_by_uses_the_date_then_the_year() -> None:
    assert dated("a", "2026-07-09").is_published_by(CUT)  # the cut day itself counts
    assert dated("b", "2026-07-08T10:00:00Z").is_published_by(CUT)
    assert not dated("c", "2026-07-10").is_published_by(CUT)
    assert dated("d", year=2026).is_published_by(CUT)  # year only: the cut year is kept
    assert not dated("e", year=2027).is_published_by(CUT)
    assert dated("f").is_published_by(CUT)  # no date at all is kept
    assert dated("g", "garbage", year=2020).is_published_by(CUT)


async def test_openalex_sends_the_date_filter_with_year_min() -> None:
    seen: list[httpx.Request] = []
    work = {"id": "https://openalex.org/W1", "title": "T", "publication_date": "2026-07-01"}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"results": [work]})

    provider = OpenAlexProvider(client(handler), sleep=no_sleep, min_interval=0)
    papers = await provider.search("q", limit=5, year_min=2020, published_before=CUT)
    assert dict(seen[0].url.params)["filter"] == (
        "from_publication_date:2020-01-01,to_publication_date:2026-07-09"
    )
    assert "publication_date" in dict(seen[0].url.params)["select"]
    assert papers[0].published == "2026-07-01"
    await provider.search("q", limit=5)
    assert "filter" not in dict(seen[1].url.params)


async def test_semantic_scholar_sends_publication_date_or_year() -> None:
    seen: list[httpx.Request] = []
    item = {"paperId": "x", "title": "T", "publicationDate": "2026-06-30"}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"data": [item]})

    provider = SemanticScholarProvider(client(handler), sleep=no_sleep, min_interval=0)
    papers = await provider.search("q", limit=5, published_before=CUT)
    params = dict(seen[0].url.params)
    assert params["publicationDateOrYear"] == ":2026-07-09"
    assert "publicationDate" in params["fields"]
    assert papers[0].published == "2026-06-30"


async def test_arxiv_sends_a_submitted_date_window() -> None:
    seen: list[httpx.Request] = []
    feed = (
        '<feed xmlns="http://www.w3.org/2005/Atom"><entry>'
        "<id>http://arxiv.org/abs/2606.00001v1</id><title>T</title><summary>S</summary>"
        "<published>2026-06-20T01:02:03Z</published></entry></feed>"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, text=feed)

    provider = ArxivProvider(client(handler), sleep=no_sleep, min_interval=0)
    papers = await provider.search("sleep learning", limit=5, published_before=CUT)
    query = dict(seen[0].url.params)["search_query"]
    assert query == "(all:sleep AND all:learning) AND submittedDate:[190001010000 TO 202607092359]"
    assert papers[0].published == "2026-06-20"


class Stub:
    name = "openalex"

    def __init__(self, papers: list[Paper]) -> None:
        self._papers = papers
        self.kwargs: list[dict[str, object]] = []

    async def search(self, query, *, limit, year_min=0, published_before=None):  # type: ignore[no-untyped-def]
        self.kwargs.append({"published_before": published_before})
        return self._papers


class OldStub:
    """A provider written before the filter: it must still be called without the argument."""

    name = "openalex"

    async def search(self, query, *, limit, year_min=0):  # type: ignore[no-untyped-def]
        return [dated("Old", "2026-01-01")]


async def test_multi_source_filters_papers_after_the_cut() -> None:
    stub = Stub([dated("Before", "2026-07-01"), dated("After", "2026-07-20"), dated("Undated")])
    search = MultiSourceSearch([stub], inter_query_delay=0, sleep=no_sleep)
    report = await search.search(["q"], limit=5, published_before=CUT)
    assert sorted(p.title for p in report.papers) == ["Before", "Undated"]
    assert stub.kwargs == [{"published_before": CUT}]
    unfiltered = await search.search(["q"], limit=5)
    assert len(unfiltered.papers) == 3
    assert stub.kwargs[1] == {"published_before": None}


async def test_the_search_default_applies_and_old_providers_work_without_a_cut() -> None:
    stub = Stub([dated("Old", "2026-01-01"), dated("New", "2026-03-01")])
    search = MultiSourceSearch(
        [stub], inter_query_delay=0, sleep=no_sleep, published_before=date(2026, 2, 1)
    )
    assert [p.title for p in (await search.search(["q"], limit=5)).papers] == ["Old"]
    assert stub.kwargs == [{"published_before": date(2026, 2, 1)}]
    plain = MultiSourceSearch([OldStub()], inter_query_delay=0, sleep=no_sleep)
    assert len((await plain.search(["q"], limit=5)).papers) == 1


def test_cache_key_includes_the_cut(tmp_path: Path) -> None:
    cache = FileCache(tmp_path)
    cache.put("openalex", "q", 5, 0, [dated("Cached")], CUT)
    hit = cache.get("openalex", "q", 5, 0, CUT)
    assert hit is not None and hit[0].title == "Cached"
    assert cache.get("openalex", "q", 5, 0) is None
    assert cache.get("openalex", "q", 5, 0, date(2026, 7, 8)) is None


def test_the_setting_reaches_the_search_and_a_paper_keeps_its_date() -> None:
    settings = HypothesisSettings.model_validate({"literature_published_before": "2026-07-09"})
    assert settings.literature_published_before == CUT
    assert HypothesisSettings().literature_published_before is None
    assert build_literature(settings)._published_before == CUT
    assert Paper.from_dict(dated("T", "2026-07-01").to_dict()).published == "2026-07-01"
