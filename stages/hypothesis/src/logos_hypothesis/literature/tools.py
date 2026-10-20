"""The literature actions an agent may take: search, read one abstract, follow links.

The class remembers every paper it returns, so the caller can check that an agent names only
papers it was shown. Results are compact and capped; a failed action raises ``ValueError`` with a
message the agent can act on.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterable
from typing import Any, Literal

from logos_hypothesis.literature.models import LiteraturePort, Paper, SearchReport

#: Papers returned by one call (the best cited first).
MAX_RESULTS = 15
#: Characters of the abstract in a result list and in ``inspect``.
LIST_ABSTRACT_CHARS = 300
INSPECT_ABSTRACT_CHARS = 1500
MAX_QUERY_CHARS = 200
_MAX_SOURCE_ERRORS = 3


def paper_view(paper: Paper, chars: int = LIST_ABSTRACT_CHARS) -> dict[str, Any]:
    return {
        "paper_id": paper.paper_id,
        "title": paper.title,
        "year": paper.year or None,
        "abstract_start": paper.abstract.strip()[:chars],
    }


class LiteratureTools:
    """Actions over one literature source. ``papers`` holds every paper known to the agent (the
    seeds and all returned); ``calls`` records what it did."""

    def __init__(
        self,
        literature: LiteraturePort,
        *,
        limit: int,
        year_min: int = 0,
        pause: Callable[[], Awaitable[None]] | None = None,
        seeds: Iterable[Paper] = (),
    ) -> None:
        self._literature = literature
        self._limit = limit
        self._year_min = year_min
        self._pause = pause
        self.papers: dict[str, Paper] = {p.paper_id: p for p in seeds}
        self.calls: list[dict[str, Any]] = []

    async def search(self, query: str) -> dict[str, Any]:
        query = " ".join(query.split())
        if not query:
            raise ValueError("the query is empty")
        if len(query) > MAX_QUERY_CHARS:
            raise ValueError(f"the query is over {MAX_QUERY_CHARS} characters; use keywords")
        if self._pause is not None:
            await self._pause()
        report = await self._literature.search([query], limit=self._limit, year_min=self._year_min)
        return self._returned("search", query, report)

    async def references(self, paper_id: str) -> dict[str, Any]:
        return await self._follow("references", paper_id)

    async def citations(self, paper_id: str) -> dict[str, Any]:
        return await self._follow("citations", paper_id)

    async def inspect(self, paper_id: str) -> dict[str, Any]:
        paper = self._known(paper_id)
        self.calls.append({"tool": "inspect", "argument": paper_id, "returned": []})
        return {
            **paper_view(paper, INSPECT_ABSTRACT_CHARS),
            "venue": paper.venue or None,
            "citation_count": paper.citation_count,
        }

    # -- helpers ------------------------------------------------------------------------

    def _known(self, paper_id: str) -> Paper:
        try:
            return self.papers[paper_id]
        except KeyError:
            raise ValueError(
                f"unknown paper_id {paper_id!r}: use an id from a search or link result"
            ) from None

    async def _follow(
        self, edge: Literal["references", "citations"], paper_id: str
    ) -> dict[str, Any]:
        seed = self._known(paper_id)
        follow = getattr(self._literature, "follow", None)
        if follow is None:
            raise ValueError("the literature source cannot follow citation links")
        if self._pause is not None:
            await self._pause()
        report: SearchReport = await follow(seed, edge, limit=self._limit)
        if report.skipped:
            raise ValueError("this paper has no OpenAlex or Semantic Scholar id; links unavailable")
        return self._returned(edge, paper_id, report)

    def _returned(self, tool: str, argument: str, report: SearchReport) -> dict[str, Any]:
        shown = report.papers[:MAX_RESULTS]
        for paper in shown:
            self.papers.setdefault(paper.paper_id, paper)
        self.calls.append(
            {
                "tool": tool,
                "argument": argument,
                "returned": [p.paper_id for p in shown],
                "source_errors": len(report.errors),
            }
        )
        result: dict[str, Any] = {"papers": [paper_view(p) for p in shown]}
        if len(report.papers) > len(shown):
            result["omitted"] = len(report.papers) - len(shown)
        if report.errors:
            result["source_errors"] = report.errors[:_MAX_SOURCE_ERRORS]
        return result
