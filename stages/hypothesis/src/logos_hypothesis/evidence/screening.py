"""Screening of the records against the protocol's eligibility criteria.

The first screener decides every record that has an abstract. In a review of at most
``screening_dual_limit`` records a second, independent screener decides every one of them too (the
Cochrane rapid-review guidance asks for dual screening when a search yields a few hundred
records); in a larger review it decides every fifth record, and every other record of the call
when kappa is below the target of the settings. When the two disagree a third screener settles it.
Code computes Cohen's kappa over the pairs and publishes it with the target and the 2x2 counts, so
the reader sees how far the screeners agreed. A brief (``review_depth``) has the first screener
alone, so it measures no agreement and its published method says so. A record with no abstract is
looked up by DOI in the other sources; one still without an abstract is read on its title alone,
is never included, and is kept as not read in full.

Code picks the records a search round screens: at most ``max_screened_per_round``, taken in turn
from the queries, each in its sources' rank order, so every exposure x outcome pair gets its top
hits. Screening stops by code when the run's token budget leaves no room for another batch; what
is screened stays. Every record left out is counted in the PRISMA flow as not screened, with its
reason, and is a gap of the review. Published stopping rules for prioritised screening (the SAFE
procedure, Boetje and van de Schoot 2024, and the heuristics ASReview users apply: a fixed number
of records, a time budget, a run of irrelevant records) stop on a rule fixed before screening and
report how many records were screened and how many were not; SAFE warns that one heuristic alone
can miss relevant records, so the count left out is published, never hidden."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Callable
from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Finish, Tool, run_call
from logos_engine.agent import Trace
from logos_engine.harness import (
    Actor,
    CheckResult,
    HarnessTool,
    Workspace,
    current_workspace,
)
from logos_engine.harness.clock import remaining_repair_reason
from logos_engine.i18n import add_templates
from logos_engine.narrate import add as add_sentences
from logos_engine.narrate import narrate
from pydantic import BaseModel, Field

from logos_hypothesis import live_events
from logos_hypothesis.evidence.reading import reading_options
from logos_hypothesis.framing import RULE, frame, nonce_for
from logos_hypothesis.literature.models import LiteraturePort
from logos_hypothesis.names import ENGINE_KEY

from . import construct, prescreen
from .models import (
    ExclusionReason,
    NotScreened,
    NotScreenedReason,
    Protocol,
    Record,
    Screener,
    Screening,
    ScreeningDecision,
    overruled,
    researcher_decision,
)
from .search import beating as _beating
from .search import build_prisma

SCREEN = ActionType(name="hypothesis.screen", group=ActionGroup.content_judgment)
#: The activity event of the screening's progress: one each time a batch of records is stored, and
#: at least every ``progress_seconds`` while the abstracts are looked up or a batch is out.
SCREEN_PROGRESS = f"{ENGINE_KEY}.screen_progress"
_LOOKUP = f"{SCREEN_PROGRESS}.lookup"
add_sentences(
    {
        "en": {
            SCREEN_PROGRESS: "Reading {total} papers to keep the ones that fit: {done} done.",
            _LOOKUP: "Looking up the abstracts of {count} papers by their DOI.",
        },
        "vi": {
            SCREEN_PROGRESS: "Đang đọc {total} bài để giữ những bài phù hợp: xong {done} bài.",
            _LOOKUP: "Đang tìm tóm tắt của {count} bài theo mã DOI.",
        },
    }
)


#: The reasons a screener may give. Code alone excludes a retracted record, and code alone gives
#: ``no_abstract``: to a record read on its title alone whose title fits. ``researcher`` is the
#: researcher's own decision at a screening check.
REASONS = [
    reason.value
    for reason in ExclusionReason
    if reason
    not in (ExclusionReason.retracted, ExclusionReason.no_abstract, ExclusionReason.researcher)
]

#: The limit lines of the screening, each as ``(English source, Vietnamese)``. A slot is filled by
#: code; the Vietnamese form is registered with the catalog, so the gate and the package show it
#: translated whatever number it holds.
LIMIT_TEMPLATES: dict[str, tuple[str, str]] = {
    "unscreened_round_cap": (
        "{n} records were not screened (round cap)",
        "{n} tài liệu chưa được sàng lọc (giới hạn mỗi vòng)",
    ),
    "unscreened_budget": (
        "{n} records were not screened (token budget)",
        "{n} tài liệu chưa được sàng lọc (hết ngân sách token)",
    ),
    "unscreened_deferred": (
        "{n} records were left outside the screening scope and remain available",
        "{n} tài liệu nằm ngoài phạm vi sàng lọc đã chọn và vẫn có thể được xem xét",
    ),
    "one_screener": (
        "one screener, no agreement check",
        "một người sàng lọc, không kiểm tra đồng thuận",
    ),
}
add_templates("vi", LIMIT_TEMPLATES.values())


def limit_line(key: str, **slots: object) -> str:
    """The English limit line ``key`` with its slots filled."""
    return LIMIT_TEMPLATES[key][0].format(**slots)


def unscreened_lines(reasons: list[NotScreenedReason]) -> list[str]:
    """One limit line for each reason code left records out of the screening, with its count."""
    return [
        limit_line(key, n=count)
        for key, reason in (
            ("unscreened_round_cap", NotScreenedReason.round_cap),
            ("unscreened_budget", NotScreenedReason.budget),
            ("unscreened_deferred", NotScreenedReason.deferred),
        )
        if (count := reasons.count(reason))
    ]


def backlog_hint(left_over: int, cap: int) -> str:
    """What the review round tells the agent when the round cap left records unscreened."""
    return (
        f"{left_over} records remain unscreened after a batch of up to {cap}. If more screening "
        "could change a hypothesis or how to test it, review_round with backlog true is available. "
        "The rest are recorded as a limit of the review."
    )


_RULES = (
    "Answer with one decision for every record shown, and no other record: record_id, include "
    "(true or false), score (0 to 1, your confidence in your own decision) and reason. Apply "
    "every criterion as written, the study design included: a design that the inclusion criteria "
    "do not name does not meet them, and is excluded as wrong_design. For wrong_population read "
    "only peco.kind_of_person: a paper about the same kind of people in any school, city, "
    "country or course meets it, and a paper about another kind of people is wrong_population "
    "only when its findings cannot bear on the question. stratum_comment, when shown, says where "
    "the researcher's own table sits; it is a comment and never a reason to exclude, and where an "
    "inclusion criterion also names that place or course, apply the criterion to the kind of "
    "person alone. For each included paper, explain its relevance in purpose. cells holds the ids "
    "of the task's cells "
    "whose exposure and outcome the paper reports on, directly or through a neighbouring measure "
    "or population (the appraisal labels that indirect). A paper that bears on no cell is "
    "still included when it can open something the question needs: how an exposure acts "
    "(a mechanism), an explanation that competes with the pair (a confounder, a collider, a "
    "reverse path, a way the data came to be recorded), a method the analysis needs, or a new "
    "hypothesis. Then cells is empty and purpose is one sentence that names which of these it is "
    "and why. A paper with neither a cell nor such a purpose, for example the same words in "
    "another field or a product or process that shares no mechanism with the question, is "
    "excluded for the exposure or the outcome. When include is false, cells is empty and purpose "
    "is null. "
    "The constructs of the task say what the exposure and the outcome mean in this review: judge "
    "against them. "
    "When include is false, reason is required and is exactly one of: " + ", ".join(REASONS) + ". "
    "When include is true, reason must be null. Judge from the title, year and abstract only. A "
    "record whose abstract is empty is judged from its title alone, and you exclude only on what "
    "the record itself shows: when a criterion (the study design above all) cannot be judged "
    "from the title, the record is unclear, never excluded for that criterion. Answer include "
    "true with a low score (below 0.5) for an unclear record, and false only when the title "
    "itself shows a criterion is not met; code keeps such a record as not read in full and "
    "never includes it. " + RULE
)
FIRST_SYSTEM = (
    "You are the first screener of a rapid review. You decide, record by record, whether a paper "
    "meets the protocol's eligibility criteria. " + _RULES
)
SECOND_SYSTEM = (
    "You are an independent second screener of a rapid review. You decide, record by record, "
    "whether a paper meets the protocol's eligibility criteria. You have not seen any other "
    "screener's decision. " + _RULES
)
THIRD_SYSTEM = (
    "You settle a disagreement in a rapid review. Two screeners decided differently on whether "
    "one paper meets the protocol's eligibility criteria. You see both decisions. Weigh them "
    "against the criteria and the abstract, then decide; your decision is final. " + _RULES
)


class _Decision(BaseModel):
    record_id: str
    include: bool
    score: float = Field(ge=0, le=1)
    reason: str | None = None
    cells: list[str] = Field(default_factory=list)
    purpose: str | None = None


class _Answer(BaseModel):
    decisions: list[_Decision]


class ScreenArgs(BaseModel):
    record_ids: list[str] = []
    #: Screen the records the round cap left over, up to one more cap of them, in the order the
    #: round would have picked them; the rest stay counted as not screened.
    backlog: bool = False


def cohen_kappa(pairs: list[tuple[bool, bool]]) -> float | None:
    """Agreement of two screeners beyond chance; None for fewer than two pairs or when chance
    agreement is complete."""
    n = len(pairs)
    if n < 2:
        return None
    observed = sum(1 for a, b in pairs if a == b) / n
    first_yes = sum(1 for a, _ in pairs if a) / n
    second_yes = sum(1 for _, b in pairs if b) / n
    expected = first_yes * second_yes + (1 - first_yes) * (1 - second_yes)
    if expected == 1:
        return None
    return (observed - expected) / (1 - expected)


def cell_ids(protocol: Protocol) -> list[str]:
    """The cells of the question as a screener names them: every exposure with every outcome."""
    return [f"{e.key} x {o.key}" for e in protocol.exposures for o in protocol.outcomes]


def _problems(answer: _Answer, expected: list[str], cells: list[str]) -> list[str]:
    problems: list[str] = []
    seen = [d.record_id for d in answer.decisions]
    missing = [i for i in expected if i not in seen]
    extra = sorted({i for i in seen if i not in expected})
    repeated = sorted({i for i in seen if seen.count(i) > 1})
    if missing:
        problems.append(f"no decision for record(s): {', '.join(missing)}")
    if extra:
        problems.append(f"decision for record(s) that were not shown: {', '.join(extra)}")
    if repeated:
        problems.append(f"more than one decision for record(s): {', '.join(repeated)}")
    for d in answer.decisions:
        if d.include and d.reason is not None:
            problems.append(f"record {d.record_id} is included, so its reason must be null")
        elif not d.include and d.reason is None:
            problems.append(f"record {d.record_id} is excluded, so it needs a reason")
        elif d.reason is not None and d.reason not in REASONS:
            problems.append(
                f"record {d.record_id}: reason {d.reason!r} is not one of {', '.join(REASONS)}"
            )
        if outside := [c for c in d.cells if c not in cells]:
            problems.append(
                f"record {d.record_id}: cells {outside} are not cells of the task "
                f"({'; '.join(cells)})"
            )
        if d.include and not (d.purpose or "").strip():
            problems.append(
                f"record {d.record_id} is included, so explain why it bears on the named cells "
                "or what mechanism, rival, method or hypothesis it could open"
            )
        if not d.include and (d.cells or d.purpose):
            problems.append(f"record {d.record_id} is excluded, so its cells and purpose are empty")
    return problems


def _finish(expected: list[str], cells: list[str]) -> Finish[_Answer]:
    def check(answer: _Answer, trace: Trace) -> list[str]:
        return _problems(answer, expected, cells)

    return Finish(_Answer, check)


def _task(
    protocol: Protocol,
    records: list[Record],
    nonce: str,
    earlier: dict[str, list[dict]] | None = None,
):
    items = []
    for record in records:
        item: dict[str, Any] = {
            "record_id": record.record_id,
            "title": frame(record.title, nonce),
            "year": record.year,
            "abstract": frame(record.abstract, nonce),
        }
        if earlier is not None:
            item["earlier_decisions"] = earlier[record.record_id]
        items.append(item)
    peco = protocol.peco.model_dump(mode="json", exclude={"stratum", "population"})
    task: dict[str, Any] = {
        "question": protocol.question,
        "peco": peco,
        "constructs": construct.definition(protocol),
        "inclusion": protocol.inclusion,
        "exclusion": protocol.exclusion,
        "exclusion_reasons": REASONS,
        "cells": [
            {"id": cell, "exposure": e.label, "outcome": o.label}
            for cell, (e, o) in zip(
                cell_ids(protocol),
                ((e, o) for e in protocol.exposures for o in protocol.outcomes),
                strict=True,
            )
        ],
        "records": items,
    }
    if protocol.peco.stratum:
        task["stratum_comment"] = protocol.peco.stratum
    return task


async def _decide(
    ctx: Any,
    name: str,
    role: str,
    system: str,
    protocol: Protocol,
    records: list[Record],
    screener: Screener,
    earlier: dict[str, list[dict]] | None = None,
) -> list[ScreeningDecision] | str:
    """The decisions of one screener on ``records``, or the plain reason the call gave none."""
    ids = [r.record_id for r in records]
    result = await run_call(
        ctx,
        name,
        role=role,
        system=system,
        task=_task(protocol, records, nonce_for(ctx, name), earlier),
        finish=_finish(ids, cell_ids(protocol)),
        call_options=reading_options(ctx),
    )
    if result.output is None:
        return f"the {screener} screener gave no valid answer: {'; '.join(result.problems)}"
    by_id = {d.record_id: d for d in result.output.decisions}
    return [
        ScreeningDecision(
            record_id=i,
            screener=screener,
            include=by_id[i].include,
            score=by_id[i].score,
            reason=ExclusionReason(by_id[i].reason) if by_id[i].reason else None,
            cells=by_id[i].cells,
            purpose=(by_id[i].purpose or "").strip(),
        )
        for i in ids
    ]


def _batches(items: list[Record], size: int) -> list[list[Record]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def _shown(decision: ScreeningDecision) -> dict[str, Any]:
    return {
        "include": decision.include,
        "score": decision.score,
        "reason": decision.reason.value if decision.reason else None,
    }


# The fields that decide whether a record is eligible: what the screener is shown, and the
# earliest year. An amendment of any other field (where to search, the concepts that name the
# cells, why it changed) leaves every screening valid.
_ELIGIBILITY_FIELDS = {"question", "peco", "inclusion", "exclusion", "year_min"}


def _criteria(protocol: Protocol) -> dict[str, Any]:
    return protocol.model_dump(mode="json", include=_ELIGIBILITY_FIELDS)


def valid_versions(ws: Workspace, protocol: Protocol) -> set[int]:
    """The protocol versions a screening may come from: those with the eligibility criteria of
    ``protocol``. A record screened against one of them is not screened again."""
    criteria = _criteria(protocol)
    same = {
        p.version
        for p in (Protocol.model_validate(raw) for raw in ws.versions("protocol"))
        if _criteria(p) == criteria
    }
    return same | {protocol.version}


#: Every this-many-th record of a large review is screened by two screeners: a fifth, the least
#: share the Cochrane rapid-review guidance (recommendation 8) names.
DUAL_EVERY = 5


def _pairs(decision_lists: list[list[ScreeningDecision]]) -> list[tuple[bool, bool]]:
    pairs = []
    for decisions in decision_lists:
        first = next((d for d in decisions if d.screener == "first"), None)
        second = next((d for d in decisions if d.screener == "second"), None)
        if first and second:
            pairs.append((first.include, second.include))
    return pairs


def _kappa_of(screenings: list[Screening]) -> float | None:
    return cohen_kappa(_pairs([s.decisions for s in screenings]))


def _abstracts_by_doi(records: list[Record], papers: list[Any]) -> dict[str, str]:
    """The abstract that another source gave for each record, by record id."""
    by_doi = {p.doi.lower(): p.abstract for p in papers if p.doi and p.abstract.strip()}
    return {r.record_id: by_doi[r.doi.lower()] for r in records if r.doi.lower() in by_doi}


def round_robin(ranks: dict[str, list[str]], pool: list[str]) -> list[str]:
    """``pool`` in the order a round screens it: the first hit of every query that is in the pool,
    then the second hit of every query, and so on, each record once. A record no query ranks
    comes last, in its stored order."""
    wanted = set(pool)
    lists = [[i for i in ids if i in wanted] for ids in ranks.values()]
    order: list[str] = []
    seen: set[str] = set()
    for depth in range(max((len(ids) for ids in lists), default=0)):
        for ids in lists:
            if depth < len(ids) and ids[depth] not in seen:
                seen.add(ids[depth])
                order.append(ids[depth])
    return [*order, *(i for i in pool if i not in seen)]


def _left_out(ws: Workspace) -> dict[str, NotScreenedReason]:
    return {
        n.record_id: n.reason
        for n in (NotScreened.model_validate(raw) for raw in ws.get("not_screened") or [])
    }


def _leave_out(ws: Workspace, ids: list[str], reason: NotScreenedReason) -> None:
    if not ids:
        return
    added = [NotScreened(record_id=i, reason=reason).model_dump(mode="json") for i in ids]
    ws.put("not_screened", [*(ws.get("not_screened") or []), *added], Actor.code)


def round_room(
    records: list[Record],
    screened: list[Screening],
    left_out: set[str],
    ranks: dict[str, list[str]],
    cap: int,
) -> dict[int, tuple[list[str], list[str]]]:
    """For each search round, the records it has never screened, split into those it may still
    screen (the room left under ``cap``, in round-robin order) and those beyond the cap."""
    ever = {s.record_id for s in screened}
    rooms: dict[int, tuple[list[str], list[str]]] = {}
    for number in sorted({r.found_in_round for r in records}):
        mine = [r for r in records if r.found_in_round == number and r.record_id not in left_out]
        room = max(cap - sum(1 for r in mine if r.record_id in ever), 0)
        order = round_robin(ranks, [r.record_id for r in mine if r.record_id not in ever])
        rooms[number] = (order[:room], order[room:])
    return rooms


async def _screen(
    ctx: Any,
    args: ScreenArgs,
    literature: Callable[[Any], LiteraturePort],
    *,
    selected: list[str] | None = None,
) -> dict[str, Any]:
    ws = current_workspace()
    raw = ws.get("protocol")
    if raw is None:
        return {"error": "There is no protocol yet. Write and lock the protocol first."}
    protocol = Protocol.model_validate(raw)
    if not protocol.locked:
        return {"error": "The protocol is not locked. Lock it before screening."}
    records = [Record.model_validate(r) for r in ws.get("records") or []]
    screened = [Screening.model_validate(s) for s in ws.get("screening") or []]
    # A record screened against a version with other eligibility criteria is screened again.
    valid = valid_versions(ws, protocol)
    done = {s.record_id for s in screened if s.protocol_version in valid}
    ever = {s.record_id for s in screened}
    known = {r.record_id for r in records}
    left_out = _left_out(ws)
    cap = ctx.settings.max_screened_per_round
    ws.put("max_screened_per_round", cap, Actor.code)
    rooms = round_room(records, screened, set(left_out), ws.get("search_ranks") or {}, cap)
    round_of = {r.record_id: r.found_in_round for r in records}

    if selected is not None:
        wanted = set(selected)
        if unknown := sorted(wanted - known):
            return {"error": f"Unknown record id(s): {', '.join(unknown)}."}
        todo = [r for r in records if r.record_id in wanted and r.record_id not in done]
        reopening = {r.record_id for r in todo} & left_out.keys()
        if reopening:
            ws.put(
                "not_screened",
                [row for row in ws.get("not_screened") or [] if row["record_id"] not in reopening],
                Actor.code,
            )
        _leave_out(
            ws,
            sorted(known - ever - left_out.keys() - wanted),
            NotScreenedReason.deferred,
        )
        if not todo:
            ws.put("prisma", _flow(ws), Actor.code)
            live_events.emit_screen_flow(ctx, ws)
            return {"screened": 0, "included": 0}
    elif args.record_ids:
        unknown = [i for i in args.record_ids if i not in known]
        if unknown:
            return {"error": f"Unknown record id(s): {', '.join(unknown)}."}
        again = [i for i in args.record_ids if i in done]
        if again:
            return {"error": f"Record(s) already screened: {', '.join(again)}."}
        out = [i for i in args.record_ids if i in left_out]
        if out:
            return {
                "error": f"Record(s) left out of the screening by code: {', '.join(out)}. They "
                "are counted as not screened, a gap of the review."
            }
        for number, (room, _) in rooms.items():
            fresh = [i for i in dict.fromkeys(args.record_ids) if round_of[i] == number]
            fresh = [i for i in fresh if i not in ever]
            if len(fresh) > len(room):
                return {
                    "error": f"Round {number} may screen {len(room)} more records (at most {cap} "
                    f"a round) and {len(fresh)} were asked. Call screen with no record ids: code "
                    "picks the top hits of every query."
                }
        wanted = set(args.record_ids)
        todo = [r for r in records if r.record_id in wanted]
    elif args.backlog:
        over = [i for i, why in left_out.items() if why is NotScreenedReason.round_cap]
        if not over:
            return {"error": "No record is left over by the round cap."}
        now = round_robin(ws.get("search_ranks") or {}, over)[:cap]
        ws.put(
            "not_screened",
            [n for n in ws.get("not_screened") or [] if n["record_id"] not in set(now)],
            Actor.code,
        )
        by_record = {r.record_id: r for r in records}
        todo = [by_record[i] for i in now]
    else:
        beyond = [i for _, (_, over) in sorted(rooms.items()) for i in over]
        _leave_out(ws, beyond, NotScreenedReason.round_cap)
        # A record screened against older criteria is screened again; it already holds a place
        # under its round's cap.
        stale = [r for r in records if r.record_id in ever and r.record_id not in done]
        order = [i for _, (room, _) in sorted(rooms.items()) for i in room]
        by_id = {r.record_id: r for r in records}
        todo = [*(r for r in stale if r.record_id not in left_out), *(by_id[i] for i in order)]
        if beyond and not todo:
            # Nothing is left to screen; the records beyond the cap still count in the flow.
            ws.put("prisma", _flow(ws), Actor.code)
            live_events.emit_screen_flow(ctx, ws)
            return {
                "screened": 0,
                "not_screened_beyond_round_cap": len(beyond),
                "next": backlog_hint(len(beyond), cap),
            }
    if not todo:
        return {"error": "Every record already has a screening."}

    size = ctx.settings.screening_batch
    decisions: dict[str, list[ScreeningDecision]] = {}

    # Code excludes a retracted record; no screener reads it.
    live = [r for r in todo if not r.is_retracted]
    for record in todo:
        if record.is_retracted:
            decisions[record.record_id] = [
                ScreeningDecision(
                    record_id=record.record_id,
                    screener="first",
                    include=False,
                    score=0,
                    reason=ExclusionReason.retracted,
                )
            ]

    # A record with no abstract is asked of the other sources by DOI before it is read.
    blank = [r for r in live if not r.abstract.strip() and r.doi]
    found: dict[str, str] = {}
    if blank:

        def looking_up() -> None:
            ctx.emit(
                SCREEN_PROGRESS,
                {"done": 0, "total": len(todo), "running": 0, "looking_up": len(blank)},
                summary=narrate(
                    ctx,
                    _LOOKUP,
                    f"screening: looking up the abstracts of {len(blank)} records by DOI",
                    count=len(blank),
                ),
            )

        looking_up()
        lookup = literature(ctx).lookup([r.doi for r in blank])
        report = await _beating(ctx, lookup, looking_up)
        found = _abstracts_by_doi(blank, report.papers)
    if found:
        todo = [
            r.model_copy(update={"abstract": found[r.record_id]}) if r.record_id in found else r
            for r in todo
        ]
        live = [r for r in todo if not r.is_retracted]
        updated = {r.record_id: r for r in todo}
        ws.put(
            "records",
            [updated.get(r.record_id, r).model_dump(mode="json") for r in records],
            Actor.code,
        )
    judged = [r for r in live if r.abstract.strip()]
    titled = [r for r in live if not r.abstract.strip()]
    early_first = prescreen.cached(ws, protocol, valid, judged)

    by_id = {r.record_id: r for r in judged}
    title_ids = {r.record_id for r in titled}
    target = ctx.settings.screening_kappa_target
    limit = ctx.settings.screening_dual_limit
    single = (ws.get("limits") or {}).get("review_depth", ctx.settings.review_depth) == "brief"
    ws.put("screening_kappa_target", target, Actor.code)
    ws.put("screening_dual_limit", limit, Actor.code)
    ws.put("screening_screeners", 1 if single else 2, Actor.code)
    live_events.emit_screen_criteria(ctx, protocol, len(todo))
    # A small review has every record screened twice; a large one every fifth, picked by position,
    # so the share is exact and no hash decides it. A brief has one screener.
    checked = (
        set()
        if single
        else {r.record_id for r in (judged if len(records) <= limit else judged[::DUAL_EVERY])}
    )
    redone = {r.record_id for r in todo}
    position = {r.record_id: n for n, r in enumerate(todo)}
    kept = [s for s in screened if s.record_id not in redone]
    # a record screened again against amended criteria keeps the researcher's own decision on it
    # where the screeners now decide otherwise
    theirs = {
        s.record_id: d
        for s in screened
        if s.record_id in redone and (d := researcher_decision(s)) is not None
    }
    added: list[Screening] = []
    kappa: float | None = None
    escalated = False

    def store(batch: list[Record]) -> None:
        """Store the screenings of a finished batch with the kappa and PRISMA counts over every
        screening stored so far. A new screening of a record replaces the one made against an
        older protocol version; the older one stays in the workspace history."""
        nonlocal kappa
        for record in batch:
            ds = decisions[record.record_id]
            last = ds[-1]
            unread = record.record_id in title_ids
            made = Screening(
                protocol_version=protocol.version,
                record_id=record.record_id,
                title=record.title,
                decisions=ds,
                title_only=unread,
                include=last.include and not unread,
                reason=ExclusionReason.no_abstract if unread and last.include else last.reason,
            )
            if record.record_id in theirs:
                made = overruled(made, theirs[record.record_id])
            added.append(made)
        # Batches finish in any order; the stored order is the order code picked them in.
        added.sort(key=lambda s: position[s.record_id])
        everything = [*kept, *added]
        kappa = _kappa_of(everything)
        stored = [s.model_dump(mode="json") for s in everything]
        ws.put("screening", stored, Actor.agent)
        ws.put("kappa", kappa, Actor.agent)
        ws.put("prisma", _flow(ws), Actor.agent)
        # the screen shows each record's final decision, the researcher's where it stands
        final = {s.record_id: s.decisions for s in added if s.decisions[-1].screener == "user"}
        live_events.emit_screen_batch(ctx, batch, {**decisions, **final}, title_ids)
        live_events.emit_screen_flow(ctx, ws)

    def ended(reason: str) -> dict[str, Any]:
        return {
            "error": f"{reason}. {len(added)} of {len(todo)} records are screened and stored; "
            f"{len(todo) - len(added)} are left: call review_round with no queries to go on.",
            "screened": len(added),
            "left": len(todo) - len(added),
        }

    async def second_screen(batch: list[Record], name: str) -> str | None:
        if not batch:
            return None
        got = await _decide(ctx, name, "review", SECOND_SYSTEM, protocol, batch, "second")
        if isinstance(got, str):
            return got
        for d in got:
            decisions[d.record_id].append(d)
        return None

    async def screen_batch(stem: str, n: int, batch: list[Record]) -> str | None:
        """The decisions on one batch: the first screener, the second on the sampled records
        (on every record of the batch when the agreement so far is low) and the third on a
        disagreement. The plain reason when a screener gave no valid answer."""
        nonlocal escalated
        # a first decision made while the search was still running stands: the same screener read
        # the same words against the same criteria, so it is not asked again
        early = early_first if stem == "screen-first" else {}
        unread = [r for r in batch if r.record_id not in early]
        got: list[ScreeningDecision] | str = []
        if unread:
            got = await _decide(
                ctx,
                f"{stem}-{n}" if len(unread) == len(batch) else f"{stem}-{n}-rest",
                "stage",
                FIRST_SYSTEM,
                protocol,
                unread,
                "first",
            )
        if isinstance(got, str):
            return got
        for d in [*got, *(early[r.record_id] for r in batch if r.record_id in early)]:
            decisions[d.record_id] = [d]
        if stem != "screen-first" or single:
            return None
        failure = await second_screen(
            [r for r in batch if r.record_id in checked], f"screen-second-{n}"
        )
        if failure:
            return failure
        # Low agreement: the guidance asks for dual screening until the agreement is good, so the
        # second screener decides every other record of the batch too.
        so_far = [s.decisions for s in [*kept, *added]]
        pairs = _pairs([*so_far, *(decisions[r.record_id] for r in batch)])
        agreement = cohen_kappa(pairs)
        if agreement is not None and agreement < target:
            rest = [r for r in batch if r.record_id not in checked]
            failure = await second_screen(rest, f"screen-second-{n}-rest")
            if failure:
                return failure
            checked.update(r.record_id for r in rest)
            escalated = escalated or bool(rest)
        for record in batch:
            if record.record_id not in checked:
                continue
            first, second = decisions[record.record_id][:2]
            if first.include == second.include:
                continue
            earlier = {record.record_id: [_shown(first), _shown(second)]}
            third = await _decide(
                ctx,
                f"screen-third-{record.record_id}",
                "review",
                THIRD_SYSTEM,
                protocol,
                [by_id[record.record_id]],
                "third",
                earlier,
            )
            if isinstance(third, str):
                return third
            decisions[record.record_id].append(third[0])
        return None

    retracted = [r for r in todo if r.is_retracted]
    if retracted:
        store(retracted)

    # Report the peak alongside the current count. Completion events occur just after a slot
    # frees, so the current count alone understates batch concurrency.
    gate = asyncio.Semaphore(ctx.settings.screening_concurrency)
    failures: list[str] = []
    over_budget = False
    running = 0
    peak_running = 0

    def progress() -> None:
        ctx.emit(
            SCREEN_PROGRESS,
            {
                "done": len(added),
                "total": len(todo),
                "running": running,
                "peak_running": peak_running,
            },
            summary=narrate(
                ctx,
                SCREEN_PROGRESS,
                f"screening: {len(added)} of {len(todo)} records, {running} batches running",
                done=len(added),
                total=len(todo),
            ),
        )

    async def worker(stem: str, n: int, batch: list[Record]) -> None:
        nonlocal over_budget, running, peak_running
        async with gate:
            if over_budget:
                return
            if remaining_repair_reason():
                over_budget = True
                return
            running += 1
            peak_running = max(peak_running, running)
            try:
                failure = await screen_batch(stem, n, batch)
            finally:
                running -= 1
            if failure:
                failures.append(failure)
                return
            store(batch)
            progress()

    def beat() -> None:
        # one batch is two or three screeners in a row
        if running:
            progress()

    jobs = [
        asyncio.ensure_future(worker(stem, n, batch))
        for stem, group in (("screen-first", judged), ("screen-title", titled))
        for n, batch in enumerate(_batches(group, size), start=1)
    ]
    try:
        await _beating(ctx, asyncio.gather(*jobs), beat)
    except BaseException:
        for job in jobs:
            job.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)
        raise
    if failures and not added:
        return ended(failures[0])

    stopped: list[str] = []
    if over_budget:
        finished = {s.record_id for s in added}
        stopped = [r.record_id for r in todo if r.record_id not in finished]
        _leave_out(ws, stopped, NotScreenedReason.budget)
        store([])

    left = _left_out(ws)
    result: dict[str, Any] = {
        "screened": len(added),
        "included": sum(s.include for s in added),
        "excluded": sum(not s.include for s in added),
        "abstracts_found_by_doi": len(found),
        "title_only": len(titled),
        "third_screener": sum(1 for s in added if len(s.decisions) == 3),
        "kappa": kappa,
        "kappa_target": target,
        "dual_screened_all": not single and (escalated or len(records) <= limit),
        "not_screened_beyond_round_cap": sum(
            1 for r in left.values() if r is NotScreenedReason.round_cap
        ),
    }
    if failures:
        # a batch that gave no answer stays unscreened and pending; the screened batches are kept
        result["failed_batches"] = len(failures)
        result["failed_reason"] = failures[0]
        result["left"] = len(todo) - len(added)
        result["next"] = "call review_round with no queries to screen the records that are left"
    if result["not_screened_beyond_round_cap"] and not stopped and not failures:
        result["next"] = backlog_hint(result["not_screened_beyond_round_cap"], cap)
    if stopped:
        result["stopped"] = (
            "the run's token budget left no room for another batch, so screening stopped: "
            f"{len(added)} records are screened and kept, {len(stopped)} are counted as not "
            "screened, a gap of the review. Go on to the cards with the screened records."
        )
    return result


def _flow(ws: Workspace) -> dict[str, Any]:
    return build_prisma(
        ws.get("search_log") or [],
        ws.get("records") or [],
        ws.get("screening") or [],
        ws.get("not_screened") or [],
    ).model_dump(mode="json")


def screening_tools(literature: Callable[[Any], LiteraturePort]) -> list[HarnessTool]:
    async def run(ctx: Any, args: ScreenArgs) -> dict[str, Any]:
        return await _screen(ctx, args, literature)

    screen = Tool(
        "screen",
        "Screen records against the locked protocol's eligibility criteria. record_ids lists "
        "the records to screen; empty means every record not yet screened against the current "
        "protocol's eligibility criteria (after an amendment of the criteria, all of them). "
        "backlog true screens the records the round cap left over, up to one more cap of them.",
        ScreenArgs,
        run,
    )
    return [HarnessTool(screen, SCREEN.name)]


def screening_pending(ws: Workspace) -> bool:
    """Whether a record is not yet screened against the criteria of the locked protocol (or left
    out of the screening by code)."""
    raw = ws.get("protocol")
    if raw is None:
        return False
    protocol = Protocol.model_validate(raw)
    if not protocol.locked:
        return False
    valid = valid_versions(ws, protocol)
    done = {s["record_id"] for s in ws.get("screening") or [] if s["protocol_version"] in valid}
    done |= set(_left_out(ws))
    return any(r["record_id"] not in done for r in ws.get("records") or [])


def check_screening(ws: Workspace) -> CheckResult:
    records = [Record.model_validate(r) for r in ws.get("records") or []]
    screenings = [Screening.model_validate(s) for s in ws.get("screening") or []]
    by_id = {s.record_id: s for s in screenings}
    # A record code left out of the screening is counted as not screened: a gap, not a miss.
    covered = {*by_id, *_left_out(ws)}
    missing = [r.record_id for r in records if r.record_id not in covered]
    if missing:
        return CheckResult(
            False,
            f"these records have no screening: {', '.join(missing)}; review_round with no "
            "queries screens them",
        )
    raw = ws.get("protocol")
    if raw is not None:
        protocol = Protocol.model_validate(raw)
        if not protocol.locked:
            return CheckResult(False, "the protocol was amended; lock it, then call review_round")
        valid = valid_versions(ws, protocol)
        old = [s.record_id for s in screenings if s.protocol_version not in valid]
        if old:
            return CheckResult(
                False,
                f"{len(old)} records were screened against older eligibility criteria; "
                "review_round with no queries screens them again against version "
                f"{protocol.version}",
            )
    unreasoned = [s.record_id for s in screenings if not s.include and s.reason is None]
    if unreasoned:
        return CheckResult(False, f"these excluded records have no reason: {', '.join(unreasoned)}")
    read = [s for s in screenings if not s.title_only and s.reason is not ExclusionReason.retracted]
    # the researcher's own decision at a check is not a second screener
    single = [s.record_id for s in read if sum(d.screener != "user" for d in s.decisions) < 2]
    limit = ws.get("screening_dual_limit") or 0
    if ws.get("screening_screeners") == 1:
        pass  # a brief: one screener decides each record, and the published method says so
    elif len(records) <= limit:
        if single:
            return CheckResult(
                False,
                f"the review has {len(records)} records, at most {limit}, so every record with an "
                f"abstract needs two screeners; these have one: {', '.join(single)}",
            )
    elif len(read) - len(single) < math.ceil(len(read) / DUAL_EVERY):
        return CheckResult(
            False,
            f"{len(read) - len(single)} of {len(read)} records with an abstract have two "
            "screeners; at least a fifth of them need two",
        )
    if "kappa" not in ws.names():
        return CheckResult(False, "the agreement between the screeners (kappa) is not computed")
    if ws.get("kappa") is None and _kappa_of(screenings) is not None:
        return CheckResult(False, "kappa is empty although at least two records have two decisions")
    return CheckResult(True)


def agreement_restrictions(ws: Workspace) -> list[str]:
    """What the screening leaves open, in words written by code: the agreement of the two
    screeners with its 2x2 counts and target, and the records read on a title alone."""
    screenings = [Screening.model_validate(s) for s in ws.get("screening") or []]
    lines: list[str] = []
    read = [s for s in screenings if not s.title_only]
    pairs = _pairs([s.decisions for s in read])
    if read and not pairs:
        lines.append("Screening agreement: no record was screened by two screeners.")
    elif pairs:
        both_yes = sum(1 for a, b in pairs if a and b)
        only_first = sum(1 for a, b in pairs if a and not b)
        only_second = sum(1 for a, b in pairs if b and not a)
        both_no = len(pairs) - both_yes - only_first - only_second
        kappa = cohen_kappa(pairs)
        target = ws.get("screening_kappa_target")
        line = (
            f"Screening agreement: {len(pairs)} of {len(read)} records with an abstract had two "
            f"independent screeners (both included {both_yes}; only the first included "
            f"{only_first}; only the second included {only_second}; both excluded {both_no}); "
            "Cohen's kappa "
        )
        line += "is not defined for these counts" if kappa is None else f"{kappa:.2f}"
        if target is not None:
            line += f", target {target:.2f}"
            if kappa is not None and kappa < target:
                line += ", below the target"
        lines.append(line + ".")
    unread = [s.record_id for s in screenings if s.title_only]
    if unread:
        titles = {r["record_id"]: r["title"] for r in ws.get("records") or []}
        kept = [
            s.record_id
            for s in screenings
            if s.title_only and s.reason is ExclusionReason.no_abstract
        ]
        lines.append(
            f"No source gave an abstract for {len(unread)} records, so they were read on their "
            f"title alone and none was included: {len(kept)} of them have a title that fits the "
            "criteria and are kept as not read in full (reason no_abstract), the other "
            f"{len(unread) - len(kept)} were excluded on their title for another reason. None "
            "counts toward the records read with an abstract: "
            + "; ".join(titles.get(i, i) for i in unread)
            + "."
        )
    return [*lines, *not_screened_gaps(ws)]


def not_screened_gaps(ws: Workspace) -> list[str]:
    """The records code left out of the screening, as a gap of the review in words written by
    code; empty when every record found was screened."""
    left = _left_out(ws)
    reasons = list(left.values())
    screened = {s["record_id"] for s in ws.get("screening") or []}
    pending = sum(
        r["record_id"] not in screened and r["record_id"] not in left
        for r in ws.get("records") or []
    )
    cap = ws.get("max_screened_per_round")
    over_cap = reasons.count(NotScreenedReason.round_cap)
    over_budget = reasons.count(NotScreenedReason.budget)
    deferred = reasons.count(NotScreenedReason.deferred)
    parts = []
    if over_cap:
        parts.append(
            f"{over_cap} beyond the round cap of {cap} screened records a search round (the top "
            "hits of every query were screened first)"
        )
    if over_budget:
        parts.append(
            f"{over_budget} because the run's token budget left no room for more, so screening "
            "stopped and kept what it had screened"
        )
    if deferred:
        parts.append(f"{deferred} outside the scope of the screening the agent chose")
    if pending:
        parts.append(f"{pending} found but still unscreened")
    total = len(ws.get("records") or [])
    if not parts:
        return []
    return [
        f"Not screened: {len(reasons) + pending} of the {total} unique records found, "
        + " and ".join(parts)
        + "; these records did not contribute evidence to the map."
    ]
