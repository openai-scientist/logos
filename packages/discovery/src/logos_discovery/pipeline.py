"""The search for public datasets: brief, search, filter, enrich, screen, rank, widen.

Code does everything that can be code: the search, the file choice, the dedupe, the coverage,
the order and the ids. The model writes the search brief and judges, for each hit, which column
measures each concept and how well the dataset fits.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import httpx
from logos_contract.artifacts.discovery import (
    Candidate,
    Candidates,
    Purpose,
    SearchBrief,
)
from logos_engine import Finish, RunContext, run_call_blocking
from logos_engine.structured import SUBMIT

from logos_discovery.prompts import (
    BRIEF_SYSTEM,
    MAX_COLUMNS_SENT,
    MAX_DESCRIPTION,
    SCREEN_SCHEMA,
    SCREEN_SYSTEM,
    Screened,
    check_brief,
    check_screen,
)
from logos_discovery.rank import coverage, rank
from logos_discovery.sources import OPEN_FORMATS, SEARCH_SOURCES, Hit, Source, resolve
from logos_discovery.sources.base import host_of

__all__ = ["MAX_ENRICHED", "MAX_WIDE_QUERIES", "DiscoveryError", "discover"]

MAX_ENRICHED = 40  # also the most hits one screen call reads
MAX_WIDE_QUERIES = 5
WIDENED = "widened: no strong match for the first queries"
_WORDS = re.compile(r"[\W_]+")


class DiscoveryError(RuntimeError):
    """The search cannot start: the model gave no usable search brief."""


@dataclass(frozen=True)
class _Found:
    hit: Hit
    origin: Source | None  # the source that can enrich the hit


def discover(
    ctx: RunContext,
    problem: Mapping[str, Any],
    *,
    purpose: Purpose = "primary",
    note: str | None = None,
    per_source: int,
    max_shown: int,
    max_bytes: int,
    sources: Sequence[Source] = SEARCH_SOURCES,
    client: httpx.Client | None = None,
) -> Candidates:
    """Find, screen and rank public datasets for ``problem``.

    A source that fails adds a gap and is skipped for the rest of the pass. When the first pass
    finds no strong match, a second pass searches the concepts' synonyms. Raises
    ``DiscoveryError`` when the search brief fails, and re-raises a provider error.
    """
    http = client or httpx.Client()
    try:
        brief = _brief(ctx, problem, note)
        gaps: list[str] = []
        known: set[str] = set()
        pool = _pass(
            ctx, 1, brief, brief.queries, sources, http, per_source, max_bytes, known, gaps
        )
        kept = rank(pool, max_shown)
        if not any(c.fit == "strong" for c in kept):
            _gap(gaps, WIDENED)
            queries = _wide_queries(brief)
            pool += _pass(ctx, 2, brief, queries, sources, http, per_source, max_bytes, known, gaps)
            kept = rank(pool, max_shown)
    finally:
        if client is None:
            http.close()
    return Candidates(purpose=purpose, brief=brief, candidates=kept, gaps=gaps)


def _gap(gaps: list[str], text: str) -> None:
    if text not in gaps:
        gaps.append(text)


def _brief(ctx: RunContext, problem: Mapping[str, Any], note: str | None) -> SearchBrief:
    result = run_call_blocking(
        ctx,
        "discover.brief",
        role="stage",
        system=BRIEF_SYSTEM,
        task={"problem": dict(problem), "note": note},
        finish=Finish(SearchBrief, check_brief),
        finish_name=SUBMIT,
        key="discover.brief",
    )
    if result.error is not None:
        raise result.error
    if result.output is None:
        raise DiscoveryError(f"the search brief failed: {result.reason}")
    return result.output


def _wide_queries(brief: SearchBrief) -> list[str]:
    firsts = [concept.synonyms[0] for concept in brief.concepts]
    rest = [s for concept in brief.concepts for s in concept.synonyms[1:]]
    queries: list[str] = []
    for query in [*firsts, *rest]:
        if query.strip() and query.lower() not in (q.lower() for q in queries):
            queries.append(query)
    return queries[:MAX_WIDE_QUERIES]


def _pass(
    ctx: RunContext,
    number: int,
    brief: SearchBrief,
    queries: Sequence[str],
    sources: Sequence[Source],
    client: httpx.Client,
    per_source: int,
    max_bytes: int,
    known: set[str],
    gaps: list[str],
) -> list[Candidate]:
    found = _search(queries, sources, client, per_source, gaps)
    found = _resolved(found, sources, client, gaps)
    usable = [f for f in (_usable(f, max_bytes) for f in found) if f is not None]
    unique = _dedupe(usable, known)
    if len(unique) > MAX_ENRICHED:
        gaps.append(f"screened the first {MAX_ENRICHED} of {len(unique)} hits")
    enriched = _enrich(unique[:MAX_ENRICHED], client, gaps)
    return _screen(ctx, number, brief, [f.hit for f in enriched], gaps)


def _search(
    queries: Sequence[str],
    sources: Sequence[Source],
    client: httpx.Client,
    per_source: int,
    gaps: list[str],
) -> list[_Found]:
    failed: set[str] = set()
    found: list[_Found] = []
    for query in queries:
        for source in sources:
            if source.key in failed:
                continue
            try:
                hits = source.search(client, query, per_source)
            except Exception as error:  # a source must never stop the pass
                failed.add(source.key)
                _gap(gaps, f"{source.key}: {type(error).__name__}")
                continue
            found += [_Found(hit, source) for hit in hits]
    return found


def _resolved(
    found: list[_Found], sources: Sequence[Source], client: httpx.Client, gaps: list[str]
) -> list[_Found]:
    out: list[_Found] = []
    for item in found:
        hit, origin = item.hit, item.origin
        if hit.source == "datacite":
            try:
                hit = resolve(client, hit)
            except Exception as error:  # the hit stays a manual one
                _gap(gaps, f"resolve: {type(error).__name__}")
            else:
                origin = _installation(sources, hit)
        out.append(_Found(hit, origin))
    return out


def _installation(sources: Sequence[Source], hit: Hit) -> Source | None:
    """The Dataverse client that holds a resolved hit, so it can read the hit's variables."""
    if hit.source != "dataverse":
        return None
    key = f"dataverse:{host_of(hit.source_url)}"
    return next((s for s in sources if s.key == key), None)


def _usable(item: _Found, max_bytes: int) -> _Found | None:
    """A manual hit as it is; an open hit with its one best file, or none when no file is left."""
    hit = item.hit
    if hit.access == "manual":
        return item
    files = [
        f
        for f in hit.files
        if f.format in OPEN_FORMATS and (f.size_bytes is None or f.size_bytes <= max_bytes)
    ]
    if not files:
        return None
    sized = [f for f in files if f.size_bytes is not None]
    chosen = max(sized, key=lambda f: f.size_bytes or 0) if sized else files[0]
    return _Found(replace(hit, files=(chosen,)), item.origin)


def _keys(hit: Hit) -> list[str]:
    keys = []
    if hit.doi:
        keys.append(f"doi:{hit.doi.strip().lower()}")
    if hit.source_url:
        keys.append(f"url:{hit.source_url.strip()}")
    title = _WORDS.sub(" ", hit.title.lower()).strip()
    if title:
        keys.append(f"title:{title}")
    return keys


def _dedupe(items: list[_Found], known: set[str]) -> list[_Found]:
    """Keep the first of the hits that share a DOI, a source URL or a title, preferring an open
    hit over a manual one. A hit already in ``known`` (an earlier pass) is dropped. ``known``
    gains the keys of every hit seen, so a duplicate of a dropped hit is dropped later too."""
    out: list[_Found] = []
    where: dict[str, int] = {}
    for item in items:
        keys = _keys(item.hit)
        if any(key in known for key in keys):
            continue
        index = next((where[key] for key in keys if key in where), None)
        if index is None:
            index = len(out)
            out.append(item)
        elif out[index].hit.access == "manual" and item.hit.access != "manual":
            out[index] = item
        for key in keys:
            where.setdefault(key, index)
    for item in items:
        known.update(_keys(item.hit))
    return out


def _enrich(items: list[_Found], client: httpx.Client, gaps: list[str]) -> list[_Found]:
    out = []
    for item in items:
        hit = item.hit
        if item.origin is not None:
            try:
                hit = item.origin.enrich(client, hit)
            except Exception as error:  # the hit stays as it is
                _gap(gaps, f"enrich {item.origin.key}: {type(error).__name__}")
        out.append(_Found(hit, item.origin))
    return out


def _view(hit_id: str, hit: Hit) -> dict[str, Any]:
    return {
        "id": hit_id,
        "title": hit.title,
        "description": hit.description[:MAX_DESCRIPTION],
        "repository": hit.repository,
        "access": hit.access,
        "license": hit.license,
        "n_rows": hit.n_rows,
        "n_columns": hit.n_columns,
        "columns": [{"name": c.name, "type": c.type} for c in hit.columns[:MAX_COLUMNS_SENT]],
    }


def _screen(
    ctx: RunContext, number: int, brief: SearchBrief, hits: list[Hit], gaps: list[str]
) -> list[Candidate]:
    if not hits:
        return []
    by_id = {f"H{i}": hit for i, hit in enumerate(hits, 1)}
    names = [concept.name for concept in brief.concepts]
    columns = {hit_id: hit.columns for hit_id, hit in by_id.items()}
    result = run_call_blocking(
        ctx,
        "discover.screen",
        role="stage",
        system=SCREEN_SYSTEM,
        task={
            "brief": brief.model_dump(mode="json"),
            "hits": [_view(hit_id, hit) for hit_id, hit in by_id.items()],
        },
        finish=Finish(
            Screened,
            lambda output, trace: [],
            validate=lambda args, trace: check_screen(args, trace, columns=columns, concepts=names),
            parameters=SCREEN_SCHEMA,
        ),
        finish_name=SUBMIT,
        key=f"discover.screen.{number}",
    )
    if result.error is not None:
        raise result.error
    screened = result.output
    if screened is None:
        _gap(gaps, f"screen: {result.reason}")
        return []
    for hit_id, reason in screened.dropped.items():
        _gap(gaps, f"screen: {by_id[hit_id].title}: {reason}")
    candidates = []
    for hit_id, item in screened.items.items():
        hit = by_id[hit_id]
        if item.fit != "weak":
            for text in screened.notes.get(hit_id, []):
                _gap(gaps, f"screen: {hit.title}: {text}")
        candidates.append(_candidate(hit, item, len(names)))
    return candidates


def _candidate(hit: Hit, item: Any, concepts: int) -> Candidate:
    return Candidate(
        candidate_id="",
        source=hit.source,
        repository=hit.repository,
        record_id=hit.record_id,
        doi=hit.doi,
        title=hit.title,
        source_url=hit.source_url,
        access=hit.access,
        access_note=hit.access_note,
        license=hit.license,
        file=hit.files[0] if hit.files and hit.access != "manual" else None,
        n_rows=hit.n_rows,
        n_columns=hit.n_columns if hit.n_columns is not None else (len(hit.columns) or None),
        columns=list(hit.columns),
        concept_columns=item.concept_columns,
        coverage=coverage(item.concept_columns, concepts, bool(hit.columns)),
        fit=item.fit,
        why=item.why,
        limits=item.limits,
    )
