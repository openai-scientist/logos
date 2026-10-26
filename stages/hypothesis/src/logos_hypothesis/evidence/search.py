"""The search rounds of the review: a search log of every query sent to every source, the unique
records found, and the PRISMA flow counted from them."""

from __future__ import annotations

from collections import Counter
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import Actor, CheckResult, HarnessTool, Workspace, current_workspace
from pydantic import BaseModel, Field

from logos_hypothesis.evidence.models import Prisma, Record, SearchEntry
from logos_hypothesis.literature.models import (
    LiteraturePort,
    Paper,
    make_paper_id,
    normalise_doi,
    title_key,
)

SEARCH = ActionType(name="hypothesis.search", group=ActionGroup.read_compute)


class RunSearchArgs(BaseModel):
    queries: list[str] = Field(min_length=1)


def build_prisma(
    search_log: list[dict[str, Any]],
    records: list[dict[str, Any]],
    screening: list[dict[str, Any]],
) -> Prisma:
    """The PRISMA counts of the run, all taken from the stored objects."""
    identified = sum(entry["hits"] for entry in search_log)
    excluded = [s for s in screening if not s["include"]]
    return Prisma(
        identified=identified,
        duplicates_removed=max(identified - len(records), 0),
        screened=len(screening),
        excluded=len(excluded),
        included=len(screening) - len(excluded),
        excluded_by_reason=dict(Counter(s["reason"] for s in excluded if s.get("reason"))),
    )


def check_prisma(prisma: Prisma, record_count: int) -> list[str]:
    """A problem for each PRISMA sum that does not add up."""
    problems: list[str] = []
    if prisma.identified - prisma.duplicates_removed != record_count:
        problems.append(
            f"identified {prisma.identified} minus duplicates removed "
            f"{prisma.duplicates_removed} is not the {record_count} records"
        )
    if prisma.screened > record_count:
        problems.append(f"screened {prisma.screened} is more than the {record_count} records")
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
        ws.get("search_log") or [], ws.get("records") or [], ws.get("screening") or []
    )


def check_search_log(ws: Workspace) -> CheckResult:
    if not ws.get("search_log"):
        return CheckResult(False, "no search round has run yet")
    problems = check_prisma(_prisma_from(ws), len(ws.get("records") or []))
    if problems:
        return CheckResult(False, "the PRISMA counts do not add up: " + "; ".join(problems))
    return CheckResult(True)


def check_stopping(
    ws: Workspace, k: int, min_screened: int = 0, max_rounds: int | None = None
) -> CheckResult:
    """Green when at least ``min_screened`` records are screened and the last round added fewer
    than ``k`` records that were screened in. After ``max_rounds`` rounds no round can run, and
    an unmet rule says so: it is a gap of the review."""
    log = ws.get("search_log") or []
    if not log:
        return CheckResult(False, "no search round has run yet")
    last = max(entry["round"] for entry in log)
    screened = {s["record_id"]: s["include"] for s in ws.get("screening") or []}
    added = [r["record_id"] for r in ws.get("records") or [] if r["found_in_round"] == last]
    if any(record_id not in screened for record_id in added):
        return CheckResult(False, f"screen the records of round {last} first")
    if not any(screened.values()):
        return CheckResult(
            False,
            "no record is eligible yet, so the search has not found the evidence; amend the "
            "protocol (broader search strings or criteria), lock it, search and screen again",
        )
    capped = max_rounds is not None and last >= max_rounds
    limit = f"; the search ran its limit of {max_rounds} rounds" if capped else ""
    if len(screened) < min_screened:
        return CheckResult(
            False,
            f"{len(screened)} records are screened and the review needs at least {min_screened}"
            + (
                limit
                if capped
                else "; amend the protocol with new search strings or sources, lock it, search "
                "and screen"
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
    return CheckResult(
        False,
        f"the last round added {eligible} eligible papers; run another round with new search "
        "strings or accept the budget gap",
    )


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
                found_in_round=round_number,
            )
        )
    return added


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
        records = ws.get("records") or []
        round_number = max((entry["round"] for entry in log), default=0) + 1
        cap = ctx.settings.max_search_rounds
        if round_number > cap:
            return {
                "error": f"the search has run its limit of {cap} rounds; the stopping item stays "
                "a gap of the review, so call cannot_repair on it"
            }
        report = await literature(ctx).search(
            list(args.queries),
            limit=ctx.settings.literature_max_results_per_query,
            year_min=protocol["year_min"],
        )
        today = datetime.now(UTC).date().isoformat()
        entries = [
            SearchEntry(
                round=round_number, query=query, source=source, date=today, hits=hits
            ).model_dump(mode="json")
            for query, by_source in report.per_query.items()
            for source, hits in by_source.items()
        ]
        added = _new_records(report.papers, records, round_number)
        ws.put("search_log", [*log, *entries], Actor.agent)
        ws.put("records", [*records, *(r.model_dump(mode="json") for r in added)], Actor.agent)
        ws.put("prisma", _prisma_from(ws).model_dump(mode="json"), Actor.agent)
        return {
            "round": round_number,
            "hits": sum(e["hits"] for e in entries),
            "new_records": len(added),
            "provider_errors": report.errors,
        }

    return run


def search_tools(literature: Callable[[RunContext], LiteraturePort]) -> list[HarnessTool]:
    tool = Tool(
        "run_search",
        "Run one search round with search strings of the locked protocol. New papers become "
        "records; the search log and the PRISMA counts are updated.",
        RunSearchArgs,
        _run_search(literature),
        mutates=True,
    )
    return [HarnessTool(tool, SEARCH.name)]
