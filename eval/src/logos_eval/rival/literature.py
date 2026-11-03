"""The literature tool of the rival: the search Logos uses, with the DOIs of the bench blocked.

The rival takes any object with the ``search`` of ``logos_hypothesis.literature.search``'s
``MultiSourceSearch`` (the caller builds it with ``build_literature``). A paper whose DOI is in
the blocked set is removed from every result, whatever the source, so the agent cannot read the
paper that holds the answer.
"""

from __future__ import annotations

from collections.abc import Collection
from typing import Protocol

from logos_hypothesis.literature.models import SearchReport, normalise_doi

ABSTRACT_LIMIT = 600


class Literature(Protocol):
    async def search(self, queries: list[str], *, limit: int) -> SearchReport: ...


def normalised(dois: Collection[str]) -> frozenset[str]:
    return frozenset(normalise_doi(d) for d in dois if d.strip())


async def lookup(
    literature: Literature, queries: list[str], limit: int, blocked: frozenset[str]
) -> str:
    """The observation for one literature call. A failed source is named, never hidden."""
    report = await literature.search(queries, limit=limit)
    papers = [p for p in report.papers if not (p.doi and normalise_doi(p.doi) in blocked)]
    lines = [
        f"{p.title} ({p.year}) doi:{p.doi or 'none'}\n  {p.abstract[:ABSTRACT_LIMIT]}"
        for p in papers
    ]
    if not lines:
        lines = ["no papers found"]
    if report.errors:
        lines.append("source errors: " + "; ".join(report.errors[:3]))
    return "\n".join(lines)
