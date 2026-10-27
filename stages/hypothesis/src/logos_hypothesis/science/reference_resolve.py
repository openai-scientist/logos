"""Resolve the references of the research case to papers (stage 4).

Each reference is tried in this order: a DOI; an arXiv id or URL (through the DOI arXiv gives
every paper); an OpenAlex or Semantic Scholar URL (through that source's own id); else a title
search. A DOI no source has (or only without an abstract) is resolved by its title, which the
DOI registry gives (``via`` is then ``doi_title``). The result is one record per reference
with a status:

* ``resolved``: one paper was found; it joins the candidates, marked as given by the researcher.
* ``ambiguous``: a title search found no single clear match (the reason names the best ones).
* ``not_found``: every source answered and none has the work.
* ``lookup_failed``: a source could not answer (outage, rate limit, error), so the work may exist.

A reference never fails the stage.
"""

from __future__ import annotations

import dataclasses
import logging
import re
from typing import Any

from logos_hypothesis.literature.models import (
    RESEARCHER_PROVIDER,
    Paper,
    SearchReport,
    SourceRecord,
    normalise_arxiv_id,
    normalise_doi,
    normalise_title,
)
from logos_hypothesis.literature.providers.http import ProviderError
from logos_hypothesis.pipeline.models import StageContext

logger = logging.getLogger(__name__)

#: A title search resolves only when the best paper has at least this share of its title words in
#: the citation, and beats the next paper by at least ``TITLE_MARGIN``; or when it is the only
#: paper whose every title word is in the citation (a near-twin title such as "Dense Hierarchical
#: Retrieval ..." next to "Dense Passage Retrieval ..." has a word the citation lacks).
TITLE_THRESHOLD = 0.85
TITLE_MARGIN = 0.15
#: A title of fewer words (after stop words) matches too many citations by chance.
TITLE_MIN_WORDS = 3
TITLE_SEARCH_LIMIT = 10
#: The DOI prefix arXiv registers for every paper: ``10.48550/arxiv.<id>``.
ARXIV_DOI_PREFIX = "10.48550/arxiv."

_ARXIV = re.compile(
    r"(?:arxiv\.org/(?:abs|pdf)/|\barxiv:\s*)"
    r"((?:\d{4}\.\d{4,5})|(?:[a-z-]+(?:\.[a-z]{2})?/\d{7}))(?:v\d+)?",
    re.IGNORECASE,
)
_OPENALEX = re.compile(r"openalex\.org/(?:works/)?(W\d+)", re.IGNORECASE)
_SEMANTIC_SCHOLAR = re.compile(r"semanticscholar\.org/paper/(?:[^/\s]+/)?([0-9a-f]{40})", re.I)
_STOP = frozenset(["a", "an", "and", "as", "at", "by", "for", "from", "in", "into", "of", "on"]) | {
    "or",
    "the",
    "to",
    "with",
}


def _words(text: str) -> set[str]:
    return {w for w in normalise_title(text).split() if w not in _STOP}


def title_match(citation: str, title: str) -> float:
    """The share of the title's words that the citation contains (0 for a title too short to
    judge). Author names, years and the venue in the citation do not lower it."""
    wanted = _words(title)
    if len(wanted) < TITLE_MIN_WORDS:
        return 0.0
    return round(len(wanted & _words(citation)) / len(wanted), 6)


def _record(citation: str, status: str, via: str, **fields: Any) -> dict[str, Any]:
    return {"citation": citation, "status": status, "via": via, **fields}


def _failure(report: SearchReport, key: str) -> tuple[str, str]:
    """``(status, reason)`` for a lookup that found nothing. Only a clean 404 from every source
    that answered says the work is unknown; any other error means it was not looked up."""
    errors = [e for e in report.errors if key in e]
    if not errors:
        return "not_found", "no source returned a record for it"
    clean = all("HTTP 404" in e for e in errors)
    return ("not_found" if clean else "lookup_failed"), errors[0]


def _paper_id(paper: Paper) -> str:
    if paper.doi:
        return normalise_doi(paper.doi)
    if paper.arxiv_id:
        return f"arxiv:{normalise_arxiv_id(paper.arxiv_id)}"
    own = next((r.source_id for r in paper.source_records if r.source_id), "")
    return own or paper.paper_id or normalise_title(paper.title)


def _resolved(citation: str, via: str, paper: Paper) -> tuple[dict[str, Any], Paper]:
    matched = _paper_id(paper)
    given = SourceRecord(
        provider=RESEARCHER_PROVIDER,
        source_id=matched,
        url=f"https://doi.org/{normalise_doi(paper.doi)}" if paper.doi else paper.url,
    )
    marked = dataclasses.replace(paper, source_records=(*paper.source_records, given))
    record = _record(citation, "resolved", via, matched_id=matched, matched_title=paper.title)
    return record, marked


async def _by_title(ctx: StageContext, citation: str) -> tuple[dict[str, Any], Paper | None]:
    report = await ctx.literature.search([citation], limit=TITLE_SEARCH_LIMIT)
    scored = sorted(
        ((title_match(citation, p.title), p) for p in report.papers),
        key=lambda item: item[0],
        reverse=True,
    )
    if not scored:
        if report.errors:
            return _record(citation, "lookup_failed", "title", reason=report.errors[0]), None
        return _record(citation, "not_found", "title", reason="the search found no paper"), None
    best_score, best = scored[0]
    if best_score < TITLE_THRESHOLD:
        reason = (
            f"the closest title ({best.title!r}) has {best_score:.2f} of its words in the "
            f"citation; {TITLE_THRESHOLD} is needed"
        )
        return _record(citation, "not_found", "title", reason=reason), None
    second = scored[1][0] if len(scored) > 1 else 0.0
    sole_full_match = best_score >= 1.0 > second  # scores are word fractions, at most 1
    if round(best_score - second, 6) < TITLE_MARGIN and not sole_full_match:
        close = [repr(p.title) for s, p in scored[:3] if best_score - s < TITLE_MARGIN]
        reason = f"several papers match the citation about equally: {'; '.join(close)}"
        return _record(citation, "ambiguous", "title", reason=reason), None
    return _resolved(citation, "title", best)


async def _resolve_one(
    ctx: StageContext, citation: str, doi: str | None
) -> tuple[dict[str, Any], Paper | None]:
    if doi:
        report = await ctx.literature.lookup([doi])
        return await _doi_with_title_fallback(ctx, citation, doi, report)
    arxiv = _ARXIV.search(citation)
    if arxiv:
        key = f"{ARXIV_DOI_PREFIX}{normalise_arxiv_id(arxiv[1]).lower()}"
        report = await ctx.literature.lookup([key])
        return _outcome(citation, "arxiv", report, f"doi:{key}")
    openalex = _OPENALEX.search(citation)
    if openalex:
        report = await ctx.literature.lookup_id("openalex", openalex[1].upper())
        return _outcome(citation, "openalex", report, f"id:{openalex[1].upper()}")
    s2 = _SEMANTIC_SCHOLAR.search(citation)
    if s2:
        report = await ctx.literature.lookup_id("semantic_scholar", s2[1].lower())
        return _outcome(citation, "semantic_scholar", report, f"id:{s2[1].lower()}")
    return await _by_title(ctx, citation)


def _outcome(
    citation: str, via: str, report: SearchReport, key: str
) -> tuple[dict[str, Any], Paper | None]:
    if report.papers:
        return _resolved(citation, via, report.papers[0])
    status, reason = _failure(report, key)
    return _record(citation, status, via, reason=reason), None


async def _doi_with_title_fallback(
    ctx: StageContext, citation: str, doi: str, report: SearchReport
) -> tuple[dict[str, Any], Paper | None]:
    """The DOI lookup's outcome; when it found no paper, or one without an abstract, the work is
    searched by the title the DOI registry gives."""
    record, paper = _outcome(citation, "doi", report, f"doi:{doi}")
    if paper is not None and paper.abstract.strip():
        return record, paper
    title_of_doi = getattr(ctx.literature, "title_of_doi", None)
    if title_of_doi is None:  # a literature double without a DOI registry
        return record, paper
    try:
        title = await title_of_doi(doi)
    except ProviderError as exc:
        if paper is None:
            record["reason"] = f"{record['reason']}; {exc}"
        return record, paper
    found, hit = await _by_title(ctx, title)
    if hit is not None and (paper is None or hit.abstract.strip()):
        found = {**found, "citation": citation, "via": "doi_title", "doi": doi}
        return found, hit
    if paper is None:
        record["reason"] = f"{record['reason']}; searching its title {title!r}: {found['reason']}"
    return record, paper


def _by_title_only(citation: str, doi: str | None) -> bool:
    """True when ``_resolve_one`` has no id to look up and falls back to a title search."""
    return not (
        doi
        or _ARXIV.search(citation)
        or _OPENALEX.search(citation)
        or _SEMANTIC_SCHOLAR.search(citation)
    )


async def resolve(ctx: StageContext) -> tuple[list[Paper], list[dict[str, Any]]]:
    """The papers behind the case's references, marked as given by the researcher, and one record
    per reference (in the case's order)."""
    papers: list[Paper] = []
    records: list[dict[str, Any]] = []
    searched = False
    for reference in ctx.case.references:
        await ctx.safe_point()
        citation = reference.citation.strip()
        if _by_title_only(citation, reference.doi):
            if searched:  # the search providers are rate limited: space the title searches
                await ctx.sleep(ctx.settings.literature_inter_query_delay_sec)
            searched = True
        try:
            record, paper = await _resolve_one(ctx, citation, reference.doi)
        except Exception as exc:  # noqa: BLE001 - a reference the researcher gave never fails the stage
            logger.warning("reference lookup failed", exc_info=True)
            via = "doi" if reference.doi else "title"
            record, paper = (
                _record(
                    citation,
                    "lookup_failed",
                    via,
                    reason=f"the lookup failed ({type(exc).__name__})",
                ),
                None,
            )
        records.append(record)
        if paper is not None:
            papers.append(paper)
    return papers, records


def attach_paper_ids(unique: list[Paper], records: list[dict[str, Any]]) -> None:
    """Note on each resolved record the ``paper_id`` the deduplicated candidate got."""
    by_marker = {
        r.source_id: p.paper_id
        for p in unique
        for r in p.source_records
        if r.provider == RESEARCHER_PROVIDER
    }
    for record in records:
        if record["status"] == "resolved":
            record["paper_id"] = by_marker.get(record["matched_id"])


def gaps(records: list[dict[str, Any]]) -> list[str]:
    """One advisory per reference that did not become a candidate."""
    return [
        f"reference {r['citation']!r} was not added to the candidates "
        f"({r['status']}): {r['reason']}"
        for r in records
        if r["status"] != "resolved"
    ]
