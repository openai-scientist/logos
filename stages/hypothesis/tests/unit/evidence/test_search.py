import asyncio
from typing import Any

from logos_contract.activity import ContentPayload
from logos_engine.budget import TokenBudget
from logos_engine.harness import (
    Actor,
    Workspace,
    bound_workspace,
)

from logos_hypothesis.evidence.models import ExclusionReason
from logos_hypothesis.evidence.search import (
    build_prisma,
    check_prisma,
    check_search_log,
    search_tools,
)
from logos_hypothesis.literature.models import Paper, SearchReport, SourceStats
from logos_hypothesis.settings import HypothesisSettings

PROTOCOL = {
    "version": 1,
    "locked": True,
    "year_min": 2010,
    "search_strings": ["q one", "q two"],
    "sources": ["openalex"],
}


class Ctx:
    def __init__(self, spent: int = 0, progress_seconds: float = 20.0) -> None:
        self.settings = HypothesisSettings(
            literature_max_results_per_query=7, progress_seconds=progress_seconds
        )
        self.writes: dict[str, Any] = {}
        self.events: list[tuple[str, dict[str, Any]]] = []
        self.budget = TokenBudget(1000, name="stage", used=spent)

    def write(self, name: str, value: Any) -> None:
        self.writes[name] = value

    def emit(self, kind: str, payload: dict[str, Any], **_: Any) -> None:
        self.events.append((kind, payload))

    def content(self, payload: ContentPayload) -> None:
        self.events.append((payload.KIND, payload.model_dump(mode="json", exclude_none=True)))


class FakeLiterature:
    def __init__(self, reports: list[SearchReport]):
        self.reports = reports
        self.calls: list[dict[str, Any]] = []

    async def search(
        self, queries: list[str], *, limit: int, year_min: int = 0, sources: Any = None
    ) -> SearchReport:
        self.calls.append(
            {"queries": queries, "limit": limit, "year_min": year_min, "sources": sources}
        )
        return self.reports[len(self.calls) - 1]


def _paper(title: str, doi: str = "") -> Paper:
    return Paper(paper_id="", title=title, doi=doi, abstract="abstract", year=2020)


def _setup(
    reports: list[SearchReport],
    protocol: dict[str, Any] | None = PROTOCOL,
    spent: int = 0,
    ctx: Ctx | None = None,
    literature: FakeLiterature | None = None,
):
    ctx = ctx or Ctx(spent)
    ws = Workspace(ctx)  # type: ignore[arg-type]
    if protocol is not None:
        ws.put("protocol", protocol, Actor.agent)
    literature = literature or FakeLiterature(reports)
    tool = search_tools(lambda _ctx: literature)[0].tool

    def call(**args: Any) -> dict[str, Any]:
        with bound_workspace(ws):
            return asyncio.run(tool.run(ctx, tool.args(**args)))

    return ws, literature, call


def _screen(record_id: str, include: bool, reason: ExclusionReason | None = None) -> dict:
    return {"record_id": record_id, "include": include, "reason": reason}


def test_build_prisma_counts_from_the_stored_objects() -> None:
    log = [
        {"round": 1, "query": "q", "source": "openalex", "hits": 4},
        {"round": 1, "query": "q", "source": "arxiv", "hits": 3},
    ]
    records = [{"record_id": f"r{i}"} for i in range(5)]
    screening = [
        _screen("r0", True),
        _screen("r1", False, ExclusionReason.wrong_design),
        _screen("r2", False, ExclusionReason.wrong_design),
        _screen("r3", False, ExclusionReason.language),
    ]
    prisma = build_prisma(log, records, screening)
    assert prisma.identified == 7
    assert prisma.identified_by_source == {"openalex": 4, "arxiv": 3}
    assert prisma.duplicates_removed == 2
    assert (prisma.screened, prisma.excluded, prisma.included) == (4, 3, 1)
    assert prisma.excluded_by_reason == {
        ExclusionReason.wrong_design: 2,
        ExclusionReason.language: 1,
    }
    assert check_prisma(prisma, 5) == []


# -- provider errors ------------------------------------------------------------------------------


def _failed_arxiv() -> SearchReport:

    return SearchReport(
        papers=[_paper("Alpha study")],
        per_query={"q one": {"openalex": 1, "arxiv": 0}},
        per_source={
            "openalex": SourceStats(),
            "arxiv": SourceStats(errors=["'q one': timeout"]),
        },
    )


def test_a_source_that_failed_makes_the_search_log_red_and_a_clean_rerun_clears_it() -> None:
    clean = SearchReport(
        papers=[_paper("Alpha study")], per_query={"q one": {"openalex": 1, "arxiv": 2}}
    )
    ws, _, call = _setup([_failed_arxiv(), clean], {**PROTOCOL, "sources": ["openalex", "arxiv"]})
    call(queries=["q one"])
    got = check_search_log(ws)
    assert got.ok is False and "arxiv failed for 1 query" in got.reason
    call(queries=["q one"])
    assert check_search_log(ws).ok


def test_search_activity_distinguishes_a_successful_zero_from_a_provider_failure() -> None:
    ctx = Ctx()
    report = SearchReport(
        per_query={"q one": {"openalex": 0, "arxiv": 0}},
        per_source={"arxiv": SourceStats(errors=["'q one': 429 secret request detail"])},
    )
    _, _, call = _setup([report], {**PROTOCOL, "sources": ["openalex", "arxiv"]}, ctx=ctx)
    call(queries=["q one"])
    batches = {p["source_id"]: p for kind, p in ctx.events if kind == "literature.batch"}
    assert batches["openalex"]["hits"] == 0 and "issue" not in batches["openalex"]
    assert batches["arxiv"]["issue"] == "Rate limited (429)"
    assert "secret request detail" not in repr(ctx.events)
    collected = next(p for kind, p in ctx.events if kind == "literature.collected")
    assert (collected["raw"], collected["unique"], collected["round_answered"]) == (0, 0, True)


def test_search_activity_reports_when_no_provider_answered() -> None:
    ctx = Ctx()
    report = SearchReport(
        per_query={"q one": {"openalex": 0}},
        per_source={"openalex": SourceStats(errors=["'q one': timeout"])},
    )
    _, _, call = _setup([report], ctx=ctx)
    call(queries=["q one"])
    collected = next(p for kind, p in ctx.events if kind == "literature.collected")
    assert collected["round_answered"] is False
