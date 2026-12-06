"""The search for public datasets: brief, search, filter, enrich, screen, rank, widen.

Code does everything that can be code: the search, the file choice, the dedupe, the coverage,
the order and the ids. The model writes the search brief and judges, for each hit, which column
measures each concept and how well the dataset fits.
"""

import ipaddress
import re
import socket
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Any

import httpx
from logos_contract.artifacts.discovery import (
    Candidate,
    CandidateColumn,
    Candidates,
    Purpose,
    SearchBrief,
)
from logos_engine import Finish, RunContext
from logos_engine.framing import frame, nonce_for
from logos_engine.harness import call_blocking
from logos_engine.harness.calls import FALLBACK
from logos_engine.harness.rules import ACCEPTED
from logos_engine.harness.timing import emit_span
from logos_engine.structured import SUBMIT

from logos_discovery.prompts import (
    BRIEF_SYSTEM,
    MAX_COLUMNS_SENT,
    MAX_DESCRIPTION,
    SCREEN_CALL,
    SCREEN_SCHEMA,
    SCREEN_SYSTEM,
    Screened,
    brief_call,
    check_screen,
)
from logos_discovery.rank import coverage, rank
from logos_discovery.sources import OPEN_FORMATS, SEARCH_SOURCES, Hit, Source, resolve
from logos_discovery.sources.base import ZIP, host_of
from logos_discovery.sources.header import FileRefused, probe, read_header
from logos_discovery.sources.zipdir import ZipUnreadable, read_member_header, read_zip

__all__ = ["MAX_ENRICHED", "MAX_WIDE_QUERIES", "DiscoveryError", "discover"]

MAX_ENRICHED = 40  # also the most hits one screen call reads
MAX_WIDE_QUERIES = 5
#: Requests in flight at once: one per query and source while searching, one per hit after.
WORKERS = 8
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
    concepts: Sequence[str] | None = None,
    widen: bool = True,
    per_source: int,
    max_shown: int,
    max_bytes: int,
    sources: Sequence[Source] = SEARCH_SOURCES,
    client: httpx.Client | None = None,
) -> Candidates:
    """Find, screen and rank public datasets for ``problem``.

    A source that fails adds one gap; its other queries still run. When the first pass
    finds no strong match and ``widen`` is true, a second pass searches the concepts' synonyms.
    Fixed ``concepts`` are the names the brief must use, each once; the model still writes their
    synonyms and queries. Raises ``DiscoveryError`` when the search brief fails, and re-raises a
    provider error.
    """
    http = client or _public_client()
    try:
        brief = _brief(ctx, problem, note, purpose, concepts)
        gaps: list[str] = []
        known: set[str] = set()
        pool = _pass(
            ctx, purpose, 1, brief, brief.queries, sources, http, per_source, max_bytes, known, gaps
        )
        kept = rank(pool, max_shown)
        if widen and not any(c.fit == "strong" for c in kept):
            _gap(gaps, WIDENED)
            queries = _wide_queries(brief)
            pool += _pass(
                ctx, purpose, 2, brief, queries, sources, http, per_source, max_bytes, known, gaps
            )
            kept = rank(pool, max_shown)
    finally:
        if client is None:
            http.close()
    return Candidates(purpose=purpose, brief=brief, candidates=kept, gaps=gaps)


def public_client() -> httpx.Client:
    """The client for any request to a public service; see ``_public_client``."""
    return _public_client()


def _public_client() -> httpx.Client:
    """The client of a search: every request, each redirect included, goes over https to a host
    whose every address is a public one. A repository's file link may redirect anywhere. A name
    that resolves again to a private address when the connection is made (DNS rebinding) still
    fails there: the internal host cannot show a certificate for the public name."""

    def check(request: httpx.Request) -> None:
        host = request.url.host
        if request.url.scheme != "https" or not host:
            raise httpx.UnsupportedProtocol(f"not an https URL: {request.url}", request=request)
        try:
            addresses = {info[4][0] for info in socket.getaddrinfo(host, 443)}
        except OSError:
            raise httpx.ConnectError(f"cannot resolve {host}", request=request) from None
        if not addresses or not all(ipaddress.ip_address(a).is_global for a in addresses):
            raise httpx.ConnectError(f"{host} is not a public address", request=request)

    return httpx.Client(event_hooks={"request": [check]})


def _gap(gaps: list[str], text: str) -> None:
    if text not in gaps:
        gaps.append(text)


def _brief(
    ctx: RunContext,
    problem: Mapping[str, Any],
    note: str | None,
    purpose: Purpose,
    concepts: Sequence[str] | None,
) -> SearchBrief:
    task: dict[str, Any] = {"problem": dict(problem), "note": note}
    if concepts is not None:
        task["concepts"] = list(concepts)
    result = call_blocking(
        ctx,
        # the title of the dataset in hand, when there is one, stays out of what is searched
        brief_call(concepts, problem.get("dataset")),
        system=BRIEF_SYSTEM,
        whole=True,
        role="stage",
        task=task,
        finish=Finish(SearchBrief, lambda brief, trace: []),
        finish_name=SUBMIT,
        key=f"discover.{purpose}.brief",
    )
    if result is None:
        raise DiscoveryError("the search brief failed: the call ran out of time")
    if result.error is not None:
        raise result.error
    if result.output is None:
        raise DiscoveryError(f"the search brief failed: {result.reason}")
    return result.output


def _wide_queries(brief: SearchBrief) -> list[str]:
    firsts = [concept.synonyms[0] for concept in brief.concepts]
    rest = [s for concept in brief.concepts for s in concept.synonyms[1:]]
    queries: dict[str, str] = {}
    for query in [*firsts, *rest]:
        if query.strip():
            queries.setdefault(query.lower(), query)
    return list(queries.values())[:MAX_WIDE_QUERIES]


def _pass(
    ctx: RunContext,
    purpose: Purpose,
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
    found = _search(ctx, queries, sources, client, per_source, gaps)
    found = _resolved(ctx, found, sources, client, gaps)
    usable = [f for f in (_usable(f, max_bytes) for f in found) if f is not None]
    unique = _dedupe(usable, known)
    if len(unique) > MAX_ENRICHED:
        gaps.append(f"screened the first {MAX_ENRICHED} of {len(unique)} hits")
    enriched = _enrich(ctx, unique[:MAX_ENRICHED], client, max_bytes, gaps)
    return _screen(ctx, purpose, number, brief, [f.hit for f in enriched], gaps)


def _each[T, R](
    ctx: RunContext,
    name: str,
    items: Iterable[T],
    work: Callable[[T, list[str]], R],
    gaps: list[str],
) -> list[R]:
    """``work`` on every item at once (``WORKERS`` at a time), results and gaps in item order,
    so the outcome does not depend on which request answers first.

    The work is plain HTTP, not a model call, so it stays on a thread pool (``FanOut`` runs a
    declared model call). Each item ends in one span of kind ``fanout`` named ``<name>[<index>]``:
    how long it waited for a worker, how long it ran, and ``fallback`` when it noted a gap."""
    items = list(items)
    noted: list[list[str]] = [[] for _ in items]
    queued = time.monotonic()

    def timed(index: int, item: T, notes: list[str]) -> R:
        started = time.monotonic()
        waited = round((started - queued) * 1000)
        outcome = "error"
        try:
            found = work(item, notes)
            outcome = FALLBACK if notes else ACCEPTED
            return found
        finally:
            emit_span(
                ctx,
                "fanout",
                f"{name}[{index}]",
                round((time.monotonic() - started) * 1000),
                result=outcome,
                queued_ms=waited,
            )

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        results = list(pool.map(timed, range(len(items)), items, noted))
    for texts in noted:
        for text in texts:
            _gap(gaps, text)
    return results


def _search(
    ctx: RunContext,
    queries: Sequence[str],
    sources: Sequence[Source],
    client: httpx.Client,
    per_source: int,
    gaps: list[str],
) -> list[_Found]:
    """Every query on every source, all at once; the hits come query by query, source by source.
    A source that fails adds one gap and its hits for that query are missing."""

    def ask(pair: tuple[str, Source], noted: list[str]) -> list[_Found]:
        query, source = pair
        try:
            hits = source.search(client, query, per_source)
        except Exception as error:  # a source must never stop the pass
            noted.append(f"{source.key}: {type(error).__name__}")
            return []
        return [_Found(hit, source) for hit in hits]

    pairs = [(query, source) for query in queries for source in sources]
    return [item for answer in _each(ctx, "search", pairs, ask, gaps) for item in answer]


def _resolved(
    ctx: RunContext,
    found: list[_Found],
    sources: Sequence[Source],
    client: httpx.Client,
    gaps: list[str],
) -> list[_Found]:
    def one(item: _Found, noted: list[str]) -> _Found:
        if item.hit.source != "datacite":
            return item
        try:
            hit = resolve(client, item.hit)
        except Exception as error:  # the hit stays a manual one
            noted.append(f"resolve: {type(error).__name__}")
            return item
        return _Found(hit, _installation(sources, hit))

    return _each(ctx, "resolve", found, one, gaps)


def _installation(sources: Sequence[Source], hit: Hit) -> Source | None:
    """The Dataverse client that holds a resolved hit, so it can read the hit's variables."""
    if hit.source != "dataverse":
        return None
    key = f"dataverse:{host_of(hit.source_url)}"
    return next((s for s in sources if s.key == key), None)


def _usable(item: _Found, max_bytes: int) -> _Found | None:
    """A manual hit as it is; an open hit with its one best file, or none when no file is left.

    A table file beats a zip. A zip stays only until its listing is read (``_look_inside``).
    """
    hit = item.hit
    if hit.access == "manual":
        return item
    fitting = [f for f in hit.files if f.size_bytes is None or f.size_bytes <= max_bytes]
    files = [f for f in fitting if f.format in OPEN_FORMATS] or [
        f for f in fitting if f.format == ZIP
    ]
    if not files:
        return None
    # the largest file of known size; the first when no size is known
    chosen = max(files, key=lambda f: -1 if f.size_bytes is None else f.size_bytes)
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


def _enrich(
    ctx: RunContext, items: list[_Found], client: httpx.Client, max_bytes: int, gaps: list[str]
) -> list[_Found]:
    def one(item: _Found, noted: list[str]) -> _Found | None:
        hit = item.hit
        if item.origin is not None:
            try:
                hit = item.origin.enrich(client, hit)
            except Exception as error:  # the hit stays as it is
                noted.append(f"enrich {item.origin.key}: {type(error).__name__}")
        try:
            hit = _look_inside(client, hit, max_bytes)
        except ZipUnreadable as error:  # nothing is known of what the zip holds
            noted.append(f"left out {hit.title}: its zip could not be read ({error})")
            return None
        except Exception as error:  # the hit stays as it is
            noted.append(f"read file: {type(error).__name__}")
        return _Found(hit, item.origin)

    return [found for found in _each(ctx, "enrich", items, one, gaps) if found is not None]


def _look_inside(client: httpx.Client, hit: Hit, max_bytes: int) -> Hit:
    """Read what the file of an open hit holds, by ranged requests and never the whole file.

    A zip gets the name of the data file the Platform will read from it, or becomes a manual hit
    when the Platform would refuse it. A csv or tsv with no column list, or one inside a zip,
    gets the names of its header line. No byte past the header line is kept. A file the
    repository refuses to an anonymous reader makes the hit manual: the Platform could not
    import it either.
    """
    if hit.access == "manual" or not hit.files:
        return hit
    try:
        return _read_file(client, hit, max_bytes)
    except FileRefused:
        return replace(
            hit,
            access="manual",
            access_note=(
                f"{hit.repository} refuses an anonymous download of the file: it asks for a "
                "login, a registration or a form (such as a guestbook) first. Open the record, "
                "download the file and upload it."
            ),
            files=(),
        )


def _read_file(client: httpx.Client, hit: Hit, max_bytes: int) -> Hit:
    chosen = hit.files[0]
    names = None
    if chosen.format == ZIP:
        listing = read_zip(client, chosen.url, chosen.size_bytes, max_bytes)
        if listing is None:
            return replace(
                hit,
                access="manual",
                access_note=(
                    "The record's zip file holds no single data file the Platform can import "
                    "(csv, tsv, sav, zsav or dta, at most 20 files in the zip). Open the record, "
                    "take the table out of the zip and upload it."
                ),
                files=(),
            )
        member = listing.member.rsplit("/", 1)[-1]
        chosen = chosen.model_copy(update={"member": member, "member_size_bytes": listing.size})
        hit = replace(hit, files=(chosen,))
        if not hit.columns:
            fmt = member.rsplit(".", 1)[-1].lower()
            names = read_member_header(client, chosen.url, listing, fmt)
    elif chosen.format in ("csv", "tsv") and not hit.columns:
        names = read_header(client, chosen.url, chosen.format)
    else:
        probe(client, chosen.url)
    if not names:
        return hit
    return replace(
        hit,
        columns=tuple(CandidateColumn(name=name) for name in names[:MAX_COLUMNS_SENT]),
        n_columns=hit.n_columns or len(names),
    )


def _view(hit_id: str, hit: Hit, nonce: str) -> dict[str, Any]:
    """What the screen model sees of a hit. The title and the description are free text of the
    repository record, so they are framed; the column names stay as they are because the model
    answers with them by value and ``check_screen`` compares them with the listed columns."""
    return {
        "id": hit_id,
        "title": frame(hit.title, nonce),
        "description": frame(hit.description[:MAX_DESCRIPTION], nonce),
        "repository": hit.repository,
        "access": hit.access,
        "license": hit.license,
        "n_rows": hit.n_rows,
        "n_columns": hit.n_columns,
        "columns": [{"name": c.name, "type": c.type} for c in hit.columns[:MAX_COLUMNS_SENT]],
    }


def _screen(
    ctx: RunContext,
    purpose: Purpose,
    number: int,
    brief: SearchBrief,
    hits: list[Hit],
    gaps: list[str],
) -> list[Candidate]:
    if not hits:
        return []
    by_id = {f"H{i}": hit for i, hit in enumerate(hits, 1)}
    names = [concept.name for concept in brief.concepts]
    columns = {hit_id: hit.columns for hit_id, hit in by_id.items()}
    nonce = nonce_for(ctx, f"discover.{purpose}.screen.{number}")
    result = call_blocking(
        ctx,
        SCREEN_CALL,
        system=SCREEN_SYSTEM,
        whole=True,
        role="stage",
        task={
            "brief": brief.model_dump(mode="json"),
            "hits": [_view(hit_id, hit, nonce) for hit_id, hit in by_id.items()],
        },
        finish=Finish(
            Screened,
            lambda output, trace: [],
            validate=lambda args, trace: check_screen(args, trace, columns=columns, concepts=names),
            parameters=SCREEN_SCHEMA,
        ),
        finish_name=SUBMIT,
        key=f"discover.{purpose}.screen.{number}",
    )
    if result is None:
        _gap(gaps, "screen: the call ran out of time")
        return []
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
