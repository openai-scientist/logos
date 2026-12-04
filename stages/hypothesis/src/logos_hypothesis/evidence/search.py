"""The search rounds of the review: a search log of every query sent to every source, the unique
records found, and the PRISMA flow counted from them."""

from __future__ import annotations

import asyncio
import re
from collections import Counter
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any, Literal, TypeVar

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import Actor, CheckResult, HarnessTool, Workspace, current_workspace
from logos_engine.narrate import add as add_sentences
from logos_engine.narrate import narrate
from pydantic import BaseModel, Field

from logos_hypothesis.evidence.models import (
    Concept,
    ExclusionReason,
    NotScreenedReason,
    Prisma,
    Record,
    SearchEntry,
    kept_for,
)
from logos_hypothesis.evidence.protocol import names_cell
from logos_hypothesis.literature.models import (
    SKIPPED_NO_KEY,
    LiteraturePort,
    Paper,
    SearchReport,
    SourceStats,
    make_paper_id,
    normalise_doi,
    title_key,
)
from logos_hypothesis.literature.search import WAIT_SPENT
from logos_hypothesis.names import ENGINE_KEY

SEARCH = ActionType(name="hypothesis.search", group=ActionGroup.read_compute)
#: The activity event of a search round: one when it starts, then at least every
#: ``progress_seconds`` while the sources answer.
SEARCH_PROGRESS = f"{ENGINE_KEY}.search_progress"
add_sentences(
    {
        "en": {
            SEARCH_PROGRESS: "Searching the literature, round {round}: {queries} queries sent to "
            "{sources}; waiting for the answers."
        },
        "vi": {
            SEARCH_PROGRESS: "Đang tìm tài liệu, vòng {round}: đã gửi {queries} truy vấn tới "
            "{sources}, đang chờ kết quả."
        },
    }
)

T = TypeVar("T")


async def beating(ctx: Any, work: Awaitable[T], beat: Callable[[], None]) -> T:
    """Await ``work``, calling ``beat`` every ``progress_seconds`` while it runs: one search round,
    one lookup or one batch can take minutes, and the researcher hears that the work goes on. A
    cancelled wait cancels ``work``."""
    task = asyncio.ensure_future(work)
    try:
        while True:
            done, _ = await asyncio.wait({task}, timeout=ctx.settings.progress_seconds)
            if done:
                return task.result()
            beat()
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


class RunSearchArgs(BaseModel):
    queries: list[str] = Field(min_length=1)


def build_prisma(
    search_log: list[dict[str, Any]],
    records: list[dict[str, Any]],
    screening: list[dict[str, Any]],
    not_screened: list[dict[str, Any]] | None = None,
) -> Prisma:
    """The PRISMA counts of the run, all taken from the stored objects. ``not_screened`` holds the
    records code left out of the screening, each with its reason."""
    left_out = not_screened or []
    identified = sum(entry["hits"] for entry in search_log)
    by_source: dict[str, int] = {}
    for entry in search_log:
        by_source[entry["source"]] = by_source.get(entry["source"], 0) + entry["hits"]
    excluded = [s for s in screening if not s["include"]]
    no_cell = sum(1 for s in screening if s["include"] and not kept_for(s)[0])
    return Prisma(
        identified=identified,
        duplicates_removed=max(identified - len(records), 0),
        screened=len(screening),
        excluded=len(excluded),
        included=len(screening) - len(excluded),
        excluded_by_reason=dict(Counter(s["reason"] for s in excluded if s.get("reason"))),
        title_only=sum(1 for s in screening if s.get("title_only")),
        included_without_cell=no_cell,
        identified_by_source=by_source,
        not_screened=len(left_out),
        not_screened_by_reason=dict(Counter(NotScreenedReason(n["reason"]) for n in left_out)),
    )


#: The status a source answers when it limits the rate of requests. The failure is outside the
#: review, so a query that failed this way is asked again only ``source_retries`` times, after a
#: wait; a failure that remains is a gap of the search shown to the researcher.
RATE_LIMIT = "429"
#: What a source's error holds when the client stopped asking it.
_BREAKER = "circuit breaker"
#: What a source's error holds when it limits the rate, or when the client stopped asking it.
_EXTERNAL = (RATE_LIMIT, _BREAKER, WAIT_SPENT)


def _external(error: str) -> bool:
    return any(mark in error for mark in _EXTERNAL)


def _unsent(error: str) -> bool:
    """The client never sent the query. An error that also holds the rate limit was answered by
    the source, and that answer is what stopped the client."""
    return (_BREAKER in error and RATE_LIMIT not in error) or WAIT_SPENT in error


#: Why a source did not answer, by the words of its first error that is not the breaker's.
CAUSE_QUOTA = "quota used up"
CAUSE_RATE = "rate limited"
CAUSE_TIMEOUT = "timed out"
CAUSE_SLOW = "too slow for the round's wait"
CAUSE_UNREACHABLE = "unreachable"
CAUSE_NOT_CONFIGURED = "not configured"
CAUSE_UNKNOWN = "stopped after earlier failures"


def failure_cause(error: str) -> str:
    """The reason in one phrase of CAUSE_* (or ``refused (HTTP n)``), read from a provider's error.
    A breaker error says only that the client stopped asking, so it is a cause when nothing
    earlier says more."""
    if SKIPPED_NO_KEY in error:
        return SKIPPED_NO_KEY
    if "not configured" in error:
        return CAUSE_NOT_CONFIGURED
    if "too long" in error:
        return CAUSE_QUOTA
    if RATE_LIMIT in error:
        return CAUSE_RATE + (", no API key configured" if "no API key configured" in error else "")
    if WAIT_SPENT in error:
        return CAUSE_SLOW
    if "timeout" in error:
        return CAUSE_TIMEOUT
    if "transport error" in error:
        return CAUSE_UNREACHABLE
    if found := re.search(r"HTTP (\d{3})", error):
        return f"refused (HTTP {found[1]})"
    return CAUSE_UNKNOWN


def source_causes(search_log: list[dict[str, Any]]) -> dict[str, str]:
    """For each source that failed for a query, the cause of its first error that is not the
    breaker's (the breaker opens because of that one), or that it was stopped."""
    causes: dict[str, str] = {}
    for source in failed_sources(search_log):
        errors = [e["error"] for e in search_log if e["source"] == source and e.get("error")]
        root = next((e for e in errors if _BREAKER not in e or RATE_LIMIT in e), errors[0])
        causes[source] = failure_cause(root)
    return {**causes, **not_searched(search_log)}


def coverage_line(search_log: list[dict[str, Any]]) -> str:
    """How many sources answered every query, and why each of the others did not: a source that
    did not answer is never read as a source with no papers."""
    sources = sorted({e["source"] for e in search_log})
    causes = source_causes(search_log)
    answered = [s for s in sources if s not in causes]
    line = f"Coverage: {len(answered)} of {len(sources)} sources answered every query"
    line += f" ({', '.join(answered)})" if answered else ""
    line += "."
    if causes:
        line += " Not answered in full: " + "; ".join(f"{s} ({c})" for s, c in causes.items()) + "."
    return line


def cell_of(query: str, protocol: dict[str, Any]) -> str:
    """The cell (``exposure x outcome`` keys) a search string serves: the cell its lens names, else
    the first that its words fit; empty for a string that names none."""
    for lens in protocol.get("lenses") or []:
        if " ".join(lens["string"].split()) == query and lens.get("cell"):
            return str(lens["cell"])
    for exposure in protocol.get("exposures") or []:
        for outcome in protocol.get("outcomes") or []:
            if names_cell(query, Concept.model_validate(exposure), Concept.model_validate(outcome)):
                return f"{exposure['key']} x {outcome['key']}"
    return ""


def spread_over_cells(queries: list[str], protocol: dict[str, Any]) -> list[str]:
    """The strings in an order that takes one string of each cell before a second of any: a source
    that stops part-way (a rate limit, its breaker) then leaves every cell with some of its
    strings, not the last cells with none."""
    groups: dict[str, list[str]] = {}
    for query in queries:
        groups.setdefault(cell_of(query, protocol), []).append(query)
    lanes = list(groups.values())
    return [
        lane[i] for i in range(max(map(len, lanes), default=0)) for lane in lanes if i < len(lane)
    ]


def source_cost(protocol: dict[str, Any], search_log: list[dict[str, Any]]) -> list[str]:
    """What each source that did not answer cost the review, by cell: for every cell, how many of
    its search strings the source left unanswered (a failure, a breaker that stopped asking, or a
    source never asked). A cell with every string unanswered by a source has none of that source's
    literature, and the line says so."""
    strings = [q for q in protocol.get("search_strings") or [] if q]
    total: dict[str, int] = {}
    for query in strings:
        total[cell_of(query, protocol)] = total.get(cell_of(query, protocol), 0) + 1
    lost: dict[str, dict[str, int]] = {}  # a source never asked is stated once, not by cell
    for source, queries in failed_sources(search_log).items():
        counts: dict[str, int] = {}
        for query in queries:
            counts[cell_of(query, protocol)] = counts.get(cell_of(query, protocol), 0) + 1
        lost[source] = counts
    lines = []
    for source, counts in sorted(lost.items()):
        parts = [
            f"{n} of {total[cell]} strings of {cell or 'no cell'}"
            for cell, n in counts.items()
            if n and cell in total
        ]
        if parts:
            lines.append(f"{source} left unanswered: " + "; ".join(parts))
    return lines


def _latest(search_log: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    """The last log entry of each source and query."""
    return {(entry["source"], entry["query"]): entry for entry in search_log}


def not_searched(search_log: list[dict[str, Any]]) -> dict[str, str]:
    """The sources the search never asked, each with why: one that needs a key and has none. It is
    a limit of the whole review, stated once, and not a failure of each query. A source given a
    key later is asked with no change of code."""
    return {
        entry["source"]: NO_KEY_REASON
        for entry in search_log
        if SKIPPED_NO_KEY in (entry.get("error") or "")
    }


NO_KEY_REASON = "no API key configured"
_SOURCE_NAMES = {
    "semantic_scholar": "Semantic Scholar",
    "openalex": "OpenAlex",
    "crossref": "Crossref",
    "arxiv": "arXiv",
}


def not_searched_line(source: str, why: str) -> str:
    """The one sentence that states a source was never asked."""
    return f"{_SOURCE_NAMES.get(source, source)} not searched: {why}"


def failed_sources(
    search_log: list[dict[str, Any]], rate_limited: bool | None = None
) -> dict[str, list[str]]:
    """The sources that failed, with the queries they failed for. A query that a later round
    answered without an error is no longer failed. ``rate_limited`` keeps only the failures that
    are external (a rate limit; True) or only the others (False); None keeps all. A source that
    was never asked (``not_searched``) did not fail."""
    failed: dict[str, list[str]] = {}
    for (source, query), entry in _latest(search_log).items():
        error = entry.get("error")
        if (
            error
            and SKIPPED_NO_KEY not in error
            and (rate_limited is None or _external(error) == rate_limited)
        ):
            failed.setdefault(source, []).append(query)
    return failed


def unsent_sources(search_log: list[dict[str, Any]]) -> dict[str, list[str]]:
    """The sources the client stopped asking, with the queries it never sent them: a source that
    was not asked did not answer a rate limit."""
    unsent: dict[str, list[str]] = {}
    for (source, query), entry in _latest(search_log).items():
        if _unsent(entry.get("error") or ""):
            unsent.setdefault(source, []).append(query)
    return unsent


def retryable(search_log: list[dict[str, Any]], retries: int) -> dict[str, list[str]]:
    """The sources with the queries asking again can still mend: those whose latest answer failed
    for another reason than a rate limit, and those that failed by a rate limit or an open breaker
    and have been asked at most ``retries`` times since. A source never asked for want of a key is
    not a failure (``not_searched``), so it is never asked again: no later round gives it a key."""
    found = {
        source: list(queries)
        for source, queries in failed_sources(search_log, rate_limited=False).items()
    }
    for source, queries in failed_sources(search_log, rate_limited=True).items():
        for query in queries:
            asked = sum(1 for e in search_log if (e["source"], e["query"]) == (source, query))
            if asked <= retries:
                found.setdefault(source, []).append(query)
    return found


def _to_ask(
    queries: list[str],
    search_log: list[dict[str, Any]],
    sources: list[str],
    retries: int = 0,
) -> dict[str, list[str]]:
    """Each query with the sources of the protocol still to ask, which may be none: each query and
    source pair is asked once, and again only when its answer failed for a reason that asking again
    can mend (``retryable``)."""
    mendable = retryable(search_log, retries)
    repeat = {(source, query) for source, found in mendable.items() for query in found}
    settled = {(entry["source"], entry["query"]) for entry in search_log} - repeat
    never = not_searched(search_log)
    return {
        q: [s for s in sources if (s, q) not in settled and s not in never]
        for q in dict.fromkeys(queries)
    }


def check_prisma(prisma: Prisma, record_count: int) -> list[str]:
    """A problem for each PRISMA sum that does not add up."""
    problems: list[str] = []
    if prisma.identified - prisma.duplicates_removed != record_count:
        problems.append(
            f"identified {prisma.identified} minus duplicates removed "
            f"{prisma.duplicates_removed} is not the {record_count} records"
        )
    if prisma.screened + prisma.not_screened > record_count:
        left_out = f" plus not screened {prisma.not_screened}" if prisma.not_screened else ""
        problems.append(
            f"screened {prisma.screened}{left_out} is more than the {record_count} records"
        )
    if sum(prisma.not_screened_by_reason.values()) != prisma.not_screened:
        problems.append(
            f"the reasons for not screening add to {sum(prisma.not_screened_by_reason.values())}, "
            f"not to not screened {prisma.not_screened}"
        )
    if prisma.screened - prisma.excluded != prisma.included:
        problems.append(
            f"screened {prisma.screened} minus excluded {prisma.excluded} "
            f"is not included {prisma.included}"
        )
    reasons = sum(prisma.excluded_by_reason.values())
    if reasons != prisma.excluded:
        problems.append(
            f"the exclusion reasons add to {reasons}, not to excluded {prisma.excluded}"
        )
    return problems


def _prisma_from(ws: Workspace) -> Prisma:
    return build_prisma(
        ws.get("search_log") or [],
        ws.get("records") or [],
        ws.get("screening") or [],
        ws.get("not_screened") or [],
    )


def check_search_log(ws: Workspace) -> CheckResult:
    if not ws.get("search_log"):
        return CheckResult(False, "no search round has run yet")
    problems = check_prisma(_prisma_from(ws), len(ws.get("records") or []))
    if problems:
        return CheckResult(False, "the PRISMA counts do not add up: " + "; ".join(problems))
    retries = (ws.get("limits") or {}).get("source_retries", 0)
    failed = retryable(ws.get("search_log") or [], retries)
    if failed:
        named = "; ".join(
            f"{source} failed for {len(queries)} quer{'y' if len(queries) == 1 else 'ies'}"
            for source, queries in sorted(failed.items())
        )
        return CheckResult(
            False,
            f"a source did not answer ({named}), so its zero hits are not a finding; send the "
            "queries again with review_round, or call cannot_repair to keep the failure as a gap "
            "of the review",
        )
    return CheckResult(True)


def over_search_budget(ctx: Any, share: float) -> bool:
    """True when the stage has spent more than ``share`` of its token cap: no further search
    round starts, because the steps after the search need the rest."""
    budget = ctx.budget
    return budget.used > share * budget.limit


def search_limit(ws: Workspace, max_rounds: int | None, budget_share: float | None = None) -> str:
    """The limit that keeps any further search round from running, in plain words; empty while a
    round can still run. The search stops after ``max_rounds`` rounds, and a round after the
    first does not start once the stage has spent more than ``budget_share`` of its tokens."""
    rounds_run = max((entry["round"] for entry in ws.get("search_log") or []), default=0)
    if max_rounds is not None and rounds_run >= max_rounds:
        return f"the search ran its limit of {max_rounds} rounds"
    if rounds_run and budget_share is not None and over_search_budget(ws.ctx, budget_share):
        return f"the stage spent more than {budget_share:.0%} of its tokens, so no round runs"
    return ""


def check_stopping(
    ws: Workspace,
    k: int,
    min_screened: int = 0,
    max_rounds: int | None = None,
    budget_share: float | None = None,
) -> CheckResult:
    """Green when at least ``min_screened`` records are screened, at least two rounds were
    answered, and the last answered round added fewer than ``k`` records that were screened in.
    A round in which no source answered does not count: it found nothing, and its empty result
    is not a sign that the search is complete. After ``max_rounds`` rounds, or once the stage has
    spent ``budget_share`` of its tokens, no round can run, and an unmet rule says so: it is a gap
    of the review."""
    log = ws.get("search_log") or []
    if not log:
        return CheckResult(False, "no search round has run yet")
    rounds_run = max(entry["round"] for entry in log)
    reached = search_limit(ws, max_rounds, budget_share)
    capped = bool(reached)
    limit = f"; {reached}" if reached else ""
    answered = sorted({entry["round"] for entry in log if not entry.get("error")})
    if not answered:
        return CheckResult(
            False,
            "no source answered in any round, so the search found nothing yet"
            + (limit if capped else "; call review_round with a string that has not run"),
        )
    last = answered[-1]
    screened = {s["record_id"]: s["include"] for s in ws.get("screening") or []}
    # The rule reads the screened records: one code left out of the screening (beyond the round
    # cap, or after the budget stop) is a gap of the review, not a record still to screen.
    left_out = {n["record_id"] for n in ws.get("not_screened") or []}
    added = [
        r["record_id"]
        for r in ws.get("records") or []
        if r["found_in_round"] == last and r["record_id"] not in left_out
    ]
    if any(record_id not in screened for record_id in added):
        return CheckResult(
            False,
            f"the records of round {last} are not screened; call review_round with no queries",
        )
    if not any(screened.values()):
        return CheckResult(
            False,
            "no record is eligible yet, so the search has not found the evidence; amend the "
            "protocol (more terms for the concepts, or broader criteria), lock it, then call "
            "review_round",
        )
    read = sum(1 for s in ws.get("screening") or [] if not s.get("title_only"))
    if read < min_screened:
        return CheckResult(
            False,
            f"{read} records are screened and the review needs at least {min_screened}; a record "
            "read on its title alone does not count"
            + (
                limit
                if capped
                else "; amend the protocol with new terms for a concept or new sources, lock it, "
                "then call review_round"
            ),
        )
    if len(answered) < 2:
        return CheckResult(
            False,
            "only one round was answered, and one search cannot show that nothing is missed"
            + (
                limit
                if capped
                else "; a second round needs a search string that has not run: amend the "
                "protocol with a new term for a concept, lock it, then call review_round with "
                "the new strings"
            ),
        )
    eligible = sum(1 for record_id in added if screened[record_id])
    if eligible < k:
        return CheckResult(True)
    if capped:
        return CheckResult(
            False,
            f"the search is not saturated: the last round added {eligible} eligible papers{limit}",
        )
    left = (
        f" ({max_rounds - rounds_run} of {max_rounds} rounds left)"
        if max_rounds is not None
        else ""
    )
    return CheckResult(
        False,
        f"the last round added {eligible} eligible papers and the round limit is not reached"
        f"{left}; a round needs a search string that has not run: amend the protocol with a new "
        "term for a concept, lock it, then call review_round with the new strings",
    )


def check_one_round(ws: Workspace) -> CheckResult:
    """The search of a brief: a round that a source answered, with its records screened or counted
    as not screened. Whether another round runs is the protocol's stop rule, read from the map
    (``check_cell_support``). A brief does not search for saturation; the published method says
    so."""
    log = ws.get("search_log") or []
    if not log:
        return CheckResult(False, "no search round has run yet")
    if all(entry.get("error") for entry in log):
        return CheckResult(False, "no source answered the round, so the search found nothing")
    done = {s["record_id"] for s in ws.get("screening") or []}
    done |= {n["record_id"] for n in ws.get("not_screened") or []}
    if any(r["record_id"] not in done for r in ws.get("records") or []):
        return CheckResult(
            False, "the records of the round are not screened; call review_round with no queries"
        )
    return CheckResult(True)


def _keys(doi: str, title: str) -> list[str]:
    keys = []
    if normalise_doi(doi):
        keys.append("doi:" + normalise_doi(doi))
    if title_key(title):
        keys.append("title:" + title_key(title))
    return keys


def _new_records(
    papers: list[Paper], known: list[dict[str, Any]], round_number: int
) -> list[Record]:
    """The papers not yet in ``known`` (same DOI, else same title), as records of this round."""
    seen = {key for r in known for key in _keys(r["doi"], r["title"])}
    added: list[Record] = []
    for paper in papers:
        keys = _keys(paper.doi, paper.title)
        if not keys or any(key in seen for key in keys):
            continue
        seen.update(keys)
        added.append(
            Record(
                record_id=make_paper_id(paper.doi, paper.arxiv_id, paper.title),
                title=paper.title,
                abstract=paper.abstract,
                year=paper.year,
                doi=normalise_doi(paper.doi),
                is_retracted=paper.is_retracted,
                found_in_round=round_number,
                authors=[a.name for a in paper.authors],
                venue=paper.venue,
                volume=paper.volume,
                issue=paper.issue,
                pages=paper.pages,
                type=paper.pub_type,
                url=paper.url,
                oa_url=paper.oa_url,
            )
        )
    return added


def query_ranks(report: SearchReport, records: list[dict[str, Any]]) -> dict[str, list[str]]:
    """For each query, the ids of the records it found in the sources' rank order: the first hit
    of every source, then the second of every source, and so on, each record once."""
    by_key = {key: r["record_id"] for r in records for key in _keys(r["doi"], r["title"])}
    ranks: dict[str, list[str]] = {}
    for query, by_source in report.ranked.items():
        lists = list(by_source.values())
        order: list[str] = []
        for depth in range(max((len(papers) for papers in lists), default=0)):
            for papers in lists:
                if depth >= len(papers):
                    continue
                hit = papers[depth]
                found = next((by_key[k] for k in _keys(hit.doi, hit.title) if k in by_key), None)
                if found is not None and found not in order:
                    order.append(found)
        ranks[query] = order
    return ranks


def found_ids(
    report: SearchReport, records: list[dict[str, Any]]
) -> dict[tuple[str, str], list[str]]:
    """For each query and source, the ids of the stored records the source returned for it, in
    its rank order, each once."""
    by_key = {key: r["record_id"] for r in records for key in _keys(r["doi"], r["title"])}
    found: dict[tuple[str, str], list[str]] = {}
    for query, by_source in report.ranked.items():
        for source, papers in by_source.items():
            ids = (
                next((by_key[k] for k in _keys(p.doi, p.title) if k in by_key), None)
                for p in papers
            )
            found[(query, source)] = list(dict.fromkeys(i for i in ids if i is not None))
    return found


def _flag_retracted(
    papers: list[Paper], records: list[dict[str, Any]], screening: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The records and screenings after a source reported a known record as retracted: the record
    is marked and its screening becomes an exclusion for that reason. A source that reports
    nothing, or fails, changes nothing: a stored retraction is never withdrawn."""
    retracted = {key for p in papers if p.is_retracted for key in _keys(p.doi, p.title)}
    if not retracted:
        return records, screening
    hit = {r["record_id"] for r in records if retracted & set(_keys(r["doi"], r["title"]))}
    marked = [{**r, "is_retracted": True} if r["record_id"] in hit else r for r in records]
    excluded = [
        {**s, "include": False, "reason": ExclusionReason.retracted.value}
        if s["record_id"] in hit
        else s
        for s in screening
    ]
    return marked, excluded


def _entries(
    report: SearchReport,
    round_number: int,
    today: str,
    limit: int,
    found: dict[tuple[str, str], list[str]],
) -> list[dict[str, Any]]:
    """One log entry per query and source with its returned hits, the records they are and its
    error. A provider error names its query in front (``'query': reason``); one that names none is
    kept on its own entry so no failure is lost."""
    unmatched = {(name, err) for name, stats in report.per_source.items() for err in stats.errors}
    entries: list[SearchEntry] = []
    for query, by_source in report.per_query.items():
        for source, hits in by_source.items():
            prefix = f"{query!r}: "
            mine = [
                err
                for err in report.per_source.get(source, SourceStats()).errors
                if err.startswith(prefix)
            ]
            unmatched -= {(source, err) for err in mine}
            entries.append(
                SearchEntry(
                    round=round_number,
                    query=query,
                    source=source,
                    date=today,
                    hits=hits,
                    limit=limit,
                    error="; ".join(mine),
                    record_ids=found.get((query, source), []),
                )
            )
    entries.extend(
        SearchEntry(
            round=round_number,
            query="",
            source=source,
            date=today,
            hits=0,
            limit=limit,
            error=err,
        )
        for source, err in sorted(unmatched)
    )
    return [e.model_dump(mode="json") for e in entries]


#: The source of a paper the researcher named in the case: it is looked up by its DOI and comes
#: first among the records of the first round.
RESEARCHER = "researcher"
#: The workspace object of that lookup: the DOIs asked and the ones no provider could give.
LOOKUP = "reference_lookup"


async def _seeded(
    ctx: RunContext,
    ws: Workspace,
    port: LiteraturePort,
    report: SearchReport,
    beat: Callable[[], None],
) -> SearchReport:
    """``report`` with the papers of the DOIs in the case in front, each found by the source
    ``researcher``. A DOI no provider gives is kept in ``LOOKUP`` and becomes a stated limit; it
    never fails the round."""
    dois = list(dict.fromkeys(normalise_doi(d) for d in (ws.get("entry") or {}).get("dois") or []))
    if not dois or ws.get(LOOKUP) is not None:
        return report
    looked = await beating(ctx, port.lookup(dois), beat)
    by_doi = {normalise_doi(p.doi): p for p in looked.papers if p.doi}
    ws.put(
        LOOKUP,
        {"asked": dois, "missing": [d for d in dois if d not in by_doi]},
        Actor.code,
    )
    seeds = [by_doi[d] for d in dois if d in by_doi]
    if not seeds:
        return report
    asked = {f"doi:{normalise_doi(p.doi)}": p for p in seeds}
    return SearchReport(
        papers=[*seeds, *report.papers],
        per_source=report.per_source,
        per_query={**{q: {RESEARCHER: 1} for q in asked}, **report.per_query},
        ranked={**{q: {RESEARCHER: [p]} for q, p in asked.items()}, **report.ranked},
    )


def _run_search(
    literature: Callable[[RunContext], LiteraturePort],
) -> Callable[[RunContext, RunSearchArgs], Awaitable[dict[str, Any]]]:
    async def run(ctx: RunContext, args: RunSearchArgs) -> dict[str, Any]:
        ws = current_workspace()
        protocol = ws.get("protocol")
        if protocol is None or not protocol.get("locked"):
            return {"error": "lock the protocol before searching"}
        outside = [q for q in args.queries if q not in protocol["search_strings"]]
        if outside:
            return {
                "error": "these queries are not search strings of the protocol: "
                + "; ".join(outside)
                + ". Write a new protocol version first."
            }
        log = ws.get("search_log") or []
        round_number = max((entry["round"] for entry in log), default=0) + 1
        retries = ctx.settings.source_retries
        asked = {
            q: s
            for q, s in _to_ask(
                spread_over_cells(args.queries, protocol), log, protocol["sources"], retries
            ).items()
            if s
        }
        if not asked:
            return {
                "error": "every one of these queries already ran in an earlier round; a round "
                "that repeats strings finds nothing new. Write a protocol version with a new term "
                "for a concept of the evidence map, lock it, then search with it"
            }
        limits = ws.get("limits") or {}
        cap = limits.get("max_search_rounds", ctx.settings.search_rounds())
        # A brief asks a source again once for the queries it failed for a reason asking again
        # can mend: that round finds no new string, it fills the hole of the first.
        mendable = retryable(log, retries)
        retry = limits.get("review_depth", ctx.settings.review_depth) == "brief" and all(
            q in mendable.get(s, []) for q, named in asked.items() for s in named
        )
        if round_number > cap + (1 if retry else 0):
            return {
                "error": f"the search has run its limit of {cap} rounds; code records the "
                "stopping item as a gap of the review, so go on with the records you have"
            }
        share = ctx.settings.search_budget_share
        if round_number > 1 and over_search_budget(ctx, share):
            return {
                "error": f"the stage has spent more than {share:.0%} of its tokens, so no further "
                "search round starts: the steps after the search need the rest. Code records the "
                "stopping item as a gap of the review, so go on with the records you have"
            }
        sources = sorted({s for named in asked.values() for s in named})

        def searching() -> None:
            ctx.emit(
                SEARCH_PROGRESS,
                {"round": round_number, "queries": len(asked), "sources": sources},
                summary=narrate(
                    ctx,
                    SEARCH_PROGRESS,
                    f"search round {round_number}: {len(asked)} queries sent to "
                    f"{', '.join(sources)}, waiting for the answers",
                    round=round_number,
                    queries=len(asked),
                    sources=", ".join(sources),
                ),
            )

        searching()
        limited = failed_sources(log, rate_limited=True)
        again = max(
            (
                sum(1 for e in log if (e["source"], e["query"]) == (s, q))
                for q, named in asked.items()
                for s in named
                if q in limited.get(s, [])
            ),
            default=0,
        )
        if again:
            # a source that limited the rate is asked again after a wait that doubles each time
            wait = ctx.settings.source_retry_wait_seconds * 2 ** (again - 1)
            await beating(ctx, asyncio.sleep(wait), searching)
        search = literature(ctx).search(
            list(asked),
            limit=ctx.settings.literature_max_results_per_query,
            year_min=protocol["year_min"],
            sources=asked,
        )
        report = await beating(ctx, search, searching)
        if round_number == 1:
            report = await _seeded(ctx, ws, literature(ctx), report, searching)
        entries, added = _store_round(ctx, ws, report, round_number)
        cost = source_cost(protocol, ws.get("search_log") or [])
        return {
            "round": round_number,
            "hits": sum(e["hits"] for e in entries),
            "new_records": len(added),
            "hits_by_source": _prisma_from(ws).identified_by_source,
            "provider_errors": report.errors,
            **({"source_cost_by_cell": cost} if cost else {}),
        }

    return run


def _store_round(
    ctx: RunContext, ws: Workspace, report: SearchReport, round_number: int
) -> tuple[list[dict[str, Any]], list[Record]]:
    """Store what a round of searching found: the new records, the search log, the rank of each
    record in each query and the PRISMA counts. Returns the log entries and the new records."""
    log = ws.get("search_log") or []
    records = ws.get("records") or []
    today = datetime.now(UTC).date().isoformat()
    limit = ctx.settings.literature_max_results_per_query
    added = _new_records(report.papers, records, round_number)
    marked, screening = _flag_retracted(report.papers, records, ws.get("screening") or [])
    stored = [*marked, *(r.model_dump(mode="json") for r in added)]
    entries = _entries(report, round_number, today, limit, found_ids(report, stored))
    ws.put("search_log", [*log, *entries], Actor.agent)
    ws.put("records", stored, Actor.agent)
    # The rank of each record in each query: screening reaches the top hits of every query.
    ranks = {**(ws.get("search_ranks") or {}), **query_ranks(report, stored)}
    ws.put("search_ranks", ranks, Actor.code)
    if screening != (ws.get("screening") or []):
        ws.put("screening", screening, Actor.code)
    ws.put("prisma", _prisma_from(ws).model_dump(mode="json"), Actor.agent)
    return entries, added


class ChaseArgs(BaseModel):
    record_ids: list[str] = Field(min_length=1, max_length=25)
    direction: Literal["references", "cited_by", "both"] = "both"
    reason: str = Field(
        min_length=1,
        description="What you hope the chase opens (a thin cell, a mechanism, a rival), in a "
        "plain sentence with no number.",
    )


def _chase_citations(
    literature: Callable[[RunContext], LiteraturePort],
) -> Callable[[RunContext, ChaseArgs], Awaitable[dict[str, Any]]]:
    async def run(ctx: RunContext, args: ChaseArgs) -> dict[str, Any]:
        ws = current_workspace()
        protocol = ws.get("protocol")
        if protocol is None or not protocol.get("locked"):
            return {"error": "lock the protocol before searching"}
        port = literature(ctx)
        if not hasattr(port, "chase"):
            return {"error": "no source of this review can follow citations"}
        included = {s["record_id"] for s in ws.get("screening") or [] if s["include"]}
        by_id = {r["record_id"]: r for r in ws.get("records") or []}
        seeds, skipped = [], []
        for record_id in dict.fromkeys(args.record_ids):
            record = by_id.get(record_id)
            if record is None or record_id not in included:
                skipped.append({"record_id": record_id, "why": "not an included record"})
            elif not record.get("doi"):
                skipped.append({"record_id": record_id, "why": "no DOI to follow"})
            else:
                seeds.append((record_id, record["doi"]))
        if not seeds:
            return {"error": "no record can be followed", "skipped": skipped}
        round_number = max((e["round"] for e in ws.get("search_log") or []), default=0) + 1
        directions = ("references", "cited_by") if args.direction == "both" else (args.direction,)

        def chasing() -> None:
            ctx.emit(
                SEARCH_PROGRESS,
                {"round": round_number, "queries": len(seeds) * len(directions), "sources": []},
                summary=f"following the citations of {len(seeds)} papers",
            )

        report = await beating(
            ctx,
            port.chase(  # type: ignore[attr-defined]
                seeds, directions, limit=ctx.settings.literature_max_results_per_query
            ),
            chasing,
        )
        entries, added = _store_round(ctx, ws, report, round_number)
        return {
            "round": round_number,
            "followed": len(seeds),
            "hits": sum(e["hits"] for e in entries),
            "new_records": len(added),
            "provider_errors": report.errors,
            **({"skipped": skipped} if skipped else {}),
            "next": "call review_round with no queries: it screens the new records, so each is "
            "kept for a cell or a stated purpose, or left out",
        }

    return run


def search_tools(literature: Callable[[RunContext], LiteraturePort]) -> list[HarnessTool]:
    tool = Tool(
        "run_search",
        "Run one search round with search strings of the locked protocol. Code asks only the "
        "sources the protocol names, and asks a source again only when its answer failed: a rate "
        "limit is asked again a bounded number of times, after a wait. New papers become "
        "records; the search log and the PRISMA counts are updated.",
        RunSearchArgs,
        _run_search(literature),
        mutates=True,
    )
    return [HarnessTool(tool, SEARCH.name)]


def chase_tools(
    literature: Callable[[RunContext], LiteraturePort], action: ActionType
) -> list[HarnessTool]:
    chase = Tool(
        "chase_citations",
        "Follow the citations of included records (their references, the papers that cite them, "
        "or both) in the sources that hold them. The papers found become records of a new round "
        "and are screened by review_round like any other: a paper is kept for a cell or a stated "
        "purpose, or left out. Use it when you judge a thin cell or a mechanism may open through "
        "the papers that are already in; a search by terms stays the way to start.",
        ChaseArgs,
        _chase_citations(literature),
        mutates=True,
    )
    return [HarnessTool(chase, action.name)]
