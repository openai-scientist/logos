"""One round of the literature review in one call. Code sends the queries to the sources, screens
the new records, fills the cards of the included ones, appraises them and counts the flow; the
agent chooses the queries of each round and whether another round is worth it. The result holds
counts and what the stopping rule says, all computed: no step of it is a model's number."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import BudgetExhausted, StageCapReached, Tool
from logos_engine.context import RunContext
from logos_engine.harness import Actor, CheckResult, HarnessTool, Workspace, current_workspace
from logos_engine.harness.clock import remaining_repair_reason
from pydantic import BaseModel, Field

from logos_hypothesis.evidence import brief
from logos_hypothesis.evidence.appraisal import (
    AppraiseArgs,
    _appraise,
    appraisal_pending,
    cards_without_appraisal,
    check_appraisal,
)
from logos_hypothesis.evidence.cards import (
    DeepRead,
    ExtractArgs,
    _extract,
    cards_pending,
    check_cards,
    included_records,
    records_without_card,
)
from logos_hypothesis.evidence.concept import CONCEPT_MATCH
from logos_hypothesis.evidence.evidence_map import (
    BuildMapArgs,
    _build_map_tool,
    check_map,
    keep_partial_map,
)
from logos_hypothesis.evidence.models import REVIEW_LIMIT, kept_for
from logos_hypothesis.evidence.screening import ScreenArgs, _screen, screening_pending
from logos_hypothesis.evidence.search import RunSearchArgs, _run_search
from logos_hypothesis.literature.models import LiteraturePort

REVIEW_ROUND = ActionType(name="hypothesis.review_round", group=ActionGroup.content_judgment)

#: What the screening reports that the round passes on to the agent.
_SCREENING_KEYS = (
    "screened",
    "included",
    "excluded",
    "title_only",
    "kappa",
    "not_screened_beyond_round_cap",
    "failed_batches",
    "failed_reason",
    "left",
    "next",
    "stopped",
)
_SHOWN_FAILURES = 5
_SHOWN_UNREAD = 40


class ReviewRoundArgs(BaseModel):
    queries: list[str] = Field(
        default_factory=list,
        description="Search strings of the locked protocol to send in this round. Empty on the "
        "first round sends every string of the protocol; on a later round it only finishes what "
        "an earlier call left (screening, cards, appraisal), sending nothing.",
    )
    reason: str = Field(
        min_length=1,
        description="Why this round: what the last round or the evidence map showed, in a plain "
        "sentence with no number.",
    )
    priority: list[str] = Field(
        default_factory=list,
        description="Record ids to read first. You may put first the records that bear on the "
        "researcher's hypothesis and those likely to report an effect, judged from their titles "
        "and the reasons they were included. The others keep their order after them. When the "
        "stage budget cuts the reading short, what you listed is what was read first; the "
        "result says how many of them were read.",
    )
    deep: list[DeepRead] = Field(
        default_factory=list,
        description="Records whose cards are read deeply (open-access methods and results), each "
        "with kind and reason. Every other record gets its card from the title and abstract, "
        "and the review states how many. A cell is one reason among a mechanism, a rival "
        "explanation, a method and a new hypothesis; having a cell does not decide it.",
    )
    backlog: bool = Field(
        False,
        description="Also screen up to one more round cap of the records the cap left over.",
    )


def _failed(failures: list[Any]) -> list[Any]:
    return failures[:_SHOWN_FAILURES]


def _room(first: bool = False) -> str:
    """Why no further batch may start now, or an empty string when one may. The sub-calls of a
    round draw on the run's budget like every other call; the round has no ceiling of its own,
    and the budget the task has left is what stops it."""
    return remaining_repair_reason(within_share=not first) or ""


def review_limit_gaps(ws: Workspace) -> list[str]:
    """The reading the stage budget left undone, as a gap of the stage; empty when nothing is
    pending or no round was cut short."""
    why = (ws.get(REVIEW_LIMIT) or {}).get("reason")
    cards, appraisals = len(records_without_card(ws)), len(cards_without_appraisal(ws))
    if not why or not (cards or appraisals):
        return []
    return [
        f"literature review cut short ({why}): {cards} included records have no card and "
        f"{appraisals} cards have no appraisal"
    ]


def _cut_short(ws: Workspace, done: dict[str, Any], why: str) -> dict[str, Any]:
    """The result of a round that stopped before its cards and appraisals were done: what is
    stored stays, and the limit is recorded for the stage to state."""
    waiting_cards = len(records_without_card(ws))
    waiting_appraisals = len(cards_without_appraisal(ws))
    if ws.get("appraisals") is None:
        # the map is built from the cards that were read, so the appraisals exist, empty if need be
        ws.put("appraisals", [], Actor.code)
    # a later cut keeps the order of an earlier one: the cards that call read first are still there
    chosen = done.get("priority") or (ws.get(REVIEW_LIMIT) or {}).get("priority")
    ws.put(
        REVIEW_LIMIT,
        {
            "reason": why,
            "cards_pending": waiting_cards,
            "appraisals_pending": waiting_appraisals,
            # which records were read first: the agent's choice or the order of the screening
            "order": "agent" if chosen else "screening",
            "priority": chosen,
        },
        Actor.code,
    )
    keep_partial_map(ws)
    titles = {r["record_id"]: r.get("title", "") for r in ws.get("records") or []}
    unread = [{"record_id": r, "title": titles.get(r, "")} for r in records_without_card(ws)][
        :_SHOWN_UNREAD
    ]
    return {
        **done,
        "prisma": ws.get("prisma"),
        "stopped": {
            "reason": why,
            "cards_pending": waiting_cards,
            "appraisals_pending": waiting_appraisals,
            "unread_records": unread,
        },
        "next": "call review_round with no queries to read more while the stage has room, "
        "naming first (priority) the unread records that bear most on the researcher's "
        "hypothesis, or go "
        "on with what is read: the unread cards and appraisals are recorded as a limit of the "
        "review, and the hypotheses and their set do not wait for them",
    }


def cell_yield(ws: Workspace) -> list[dict[str, Any]]:
    """What each round added to each cell of the question, from the screening: for a cell, the
    records kept for it by the round that found them, the studies placed in the map so far, and
    its last round's addition. A final row holds the records kept for a purpose with no cell and
    the ones excluded as outside the question. Counts only: whether a cell is thin, or the search
    has enough, is the agent's judgement."""
    protocol = ws.get("protocol") or {}
    round_of = {r["record_id"]: r["found_in_round"] for r in ws.get("records") or []}
    by_cell: dict[str, dict[int, int]] = {}
    no_cell: dict[int, int] = {}
    outside = 0
    for screened in ws.get("screening") or []:
        if not screened["include"]:
            outside += screened.get("reason") in ("wrong_exposure", "wrong_outcome")
            continue
        cells, _ = kept_for(screened)
        found = round_of.get(screened["record_id"], 1)
        for cell in cells or [""]:
            target = by_cell.setdefault(cell, {}) if cell else no_cell
            target[found] = target.get(found, 0) + 1
    placed = {
        f"{c['exposure']} x {c['outcome']}": c["study_count"]
        for c in (ws.get("evidence_map") or {}).get("cells") or []
    }
    last = max((r for r in round_of.values()), default=1)
    rows = [
        {
            "cell": f"{e['key']} x {o['key']}",
            "kept_by_round": dict(sorted(by_cell.get(f"{e['key']} x {o['key']}", {}).items())),
            "added_last_round": by_cell.get(f"{e['key']} x {o['key']}", {}).get(last, 0),
            **({"studies_placed": placed[f"{e['key']} x {o['key']}"]} if placed else {}),
        }
        for e in protocol.get("exposures") or []
        for o in protocol.get("outcomes") or []
    ]
    rows.append(
        {
            "cell": "kept for a purpose, no cell",
            "kept_by_round": dict(sorted(no_cell.items())),
            "excluded_as_outside_the_question": outside,
        }
    )
    return rows


_SHOWN_REASONS = 3


def _map_mismatch(ws: Workspace) -> dict[str, Any] | None:
    """The fact that no cell of the map holds a study while cards report effects the concept
    check judged to be another construct: how many, and the judge's own reasons. It is given with
    the result of the round, before the agent decides to read more records of the same search."""
    cells = (ws.get("evidence_map") or {}).get("cells") or []
    if not cells or any(c["study_count"] for c in cells):
        return None
    related = sorted({i for c in cells for i in c.get("related_card_ids") or []})
    if not related:
        return None
    reasons = [
        {"card_id": s["card_id"], "reason": e["reason"]}
        for s in ws.get(CONCEPT_MATCH) or []
        if s["card_id"] in related
        for e in s.get("effects") or []
        if e["verdict"] == "different"
    ]
    return {
        "empty_cells": len(cells),
        "related_cards": len(related),
        "judged_different": reasons[:_SHOWN_REASONS],
        "note": "no study is placed in any cell, and these cards report effects the concept check "
        "judged to measure another construct; the concepts and their terms decide what a cell "
        "holds",
    }


def _review_round(
    literature: Callable[[RunContext], LiteraturePort],
    stopping: Callable[[Workspace], CheckResult],
    limit: Callable[[Workspace], str],
) -> Callable[[RunContext, ReviewRoundArgs], Any]:
    search = _run_search(literature)

    async def run(ctx: RunContext, args: ReviewRoundArgs) -> dict[str, Any]:
        try:
            return await review(ctx, args)
        except (BudgetExhausted, StageCapReached) as stop:
            # the run's token budget ended the round: what it stored stays, and the stage states
            # that the reading was cut short, so the limit is not lost when the stage ends
            ws = current_workspace()
            if ws.get("protocol") is not None:
                included = included_records(ws)
                listed = [r for r in dict.fromkeys(args.priority) if r in included]
                have = {c["record_id"] for c in ws.get("cards") or []}
                done = (
                    {"priority": {"listed": len(listed), "read": sum(r in have for r in listed)}}
                    if listed
                    else {}
                )
                _cut_short(ws, done, f"the token budget ran out ({type(stop).__name__})")
            raise

    async def review(ctx: RunContext, args: ReviewRoundArgs) -> dict[str, Any]:
        ws = current_workspace()
        protocol = ws.get("protocol")
        if protocol is None or not protocol.get("locked"):
            return {"error": "lock the protocol before a round"}
        done: dict[str, Any] = {}

        def halted(step: str, found: dict[str, Any]) -> dict[str, Any] | None:
            """The stop of a round at a step that failed: what ran before it stays stored."""
            if "error" not in found:
                return None
            return {
                "error": f"{step}: {found['error']}",
                "done": done,
                "next": "call review_round with no queries to go on from this step",
            }

        # Every step of the round draws on the stage cap, and the agent's task budget is read only
        # when the tool returns, so the round counts its own spend from here. No step starts once
        # the call has used its share of the cap or the stage is down to the reserve the
        # hypotheses need. What is left stays pending and stated.
        if args.queries or not ws.get("search_log"):
            if why := _room():
                return _cut_short(ws, done, why)
            found = await search(
                ctx, RunSearchArgs(queries=args.queries or protocol["search_strings"])
            )
            if "error" in found:
                return found
            done["search"] = found
        elif not (
            args.backlog or screening_pending(ws) or cards_pending(ws) or appraisal_pending(ws)
        ):
            return {"error": "no round is unfinished: name the search strings of a new round"}

        if (screening_pending(ws) or args.backlog) and (why := _room()):
            return _cut_short(ws, done, why)
        if screening_pending(ws):
            found = await _screen(ctx, ScreenArgs(), literature)
            if stop := halted("screening", found):
                return stop
            done["screening"] = {k: found[k] for k in _SCREENING_KEYS if k in found}
        if args.backlog:
            found = await _screen(ctx, ScreenArgs(backlog=True), literature)
            if stop := halted("screening the backlog", found):
                return stop
            done["backlog"] = {k: found[k] for k in _SCREENING_KEYS if k in found}

        # The cards go in parts, and the cards of each part are appraised before the next part
        # starts, so a cut always leaves appraisals for the cards that were read and the map can
        # be built from them.
        cut = ""
        extracted: list[str] = []
        failed_cards: list[Any] = []
        appraised: list[str] = []
        failed_batches: list[Any] = []
        tried: set[str] = set()
        tried_cards: set[str] = set()
        included = included_records(ws)

        async def appraise_waiting() -> tuple[str, dict[str, Any] | None]:
            """Appraise the cards without an appraisal, a step of side-by-side batches at a time:
            the reason it stopped for room, or the stop of a failed step."""
            while True:
                part = [c for c in cards_without_appraisal(ws) if c not in tried_cards]
                if not part:
                    if appraisal_pending(ws) and not cards_without_appraisal(ws):
                        # no card to appraise: the call only settles an appraisal that lost its card
                        found = await _appraise(ctx, AppraiseArgs())
                        return "", halted("appraisal", found)
                    return "", None
                if why := _room(first=not ws.get("appraisals")):
                    return why, None
                # the batches of one step run side by side, so a step holds as many as may run
                part = part[: ctx.settings.screening_batch * ctx.settings.screening_concurrency]
                tried_cards.update(part)
                found = await _appraise(ctx, AppraiseArgs(card_ids=part))
                if stop := halted("appraisal", found):
                    return "", stop
                appraised.extend(found["appraised"])
                failed_batches.extend(found["failed"])

        while cards_pending(ws):
            part = [r for r in records_without_card(ws) if r not in tried]
            # the agent's priority goes first; the rest keep the order of the screening
            rank = {r: n for n, r in reversed(list(enumerate(args.priority)))}
            part.sort(key=lambda r: rank.get(r, len(rank)))
            if part and (cut := _room(first=not ws.get("cards"))):
                break
            part = part[: ctx.settings.card_concurrency * 2]
            if not part and tried:
                break  # what is left failed in this call
            tried.update(part)
            # with no record to read, the call only settles the cards the review dropped
            found = await _extract(ctx, ExtractArgs(record_ids=part, deep=args.deep))
            if stop := halted("cards", found):
                return stop
            extracted += found["extracted"]
            failed_cards += found["failed"]
            cut, stop = await appraise_waiting()
            if stop:
                return stop
            if cut or not part:
                break
        if not cut:
            cut, stop = await appraise_waiting()
            if stop:
                return stop
        listed = [r for r in dict.fromkeys(args.priority) if r in included]
        if listed:
            made = {c.removeprefix("card-") for c in extracted}  # the cards of this call only
            done["priority"] = {"listed": len(listed), "read": sum(r in made for r in listed)}
        if extracted or failed_cards:
            done["cards"] = {"extracted": len(extracted), "failed": _failed(failed_cards)}
        if appraised or failed_batches:
            done["appraisal"] = {
                "saved": len(appraised),
                "failed": _failed(failed_batches),
                "failed_cards": sum(len(f["card_ids"]) for f in failed_batches),
            }
        if cut:
            return _cut_short(ws, done, cut)
        if ws.get(REVIEW_LIMIT):
            ws.put(REVIEW_LIMIT, {}, Actor.code)

        # The map is rebuilt only when the agent has given its sides: the stopping rule of a brief
        # reads the stored map, so a stale map would give the rule a wrong answer.
        if check_cards(ws).ok and check_appraisal(ws).ok and not check_map(ws).ok:
            _build_map_tool(ctx, BuildMapArgs())
        current = check_map(ws).ok
        mismatch = _map_mismatch(ws) if current else None
        result: dict[str, Any] = {
            **({"map_mismatch": mismatch} if mismatch else {}),
            **done,
            "prisma": ws.get("prisma"),
            "cell_yield": cell_yield(ws),
        }
        if current:
            result["map"] = [
                {"exposure": c["exposure"], "outcome": c["outcome"], "studies": c["study_count"]}
                for c in (ws.get("evidence_map") or {}).get("cells") or []
            ]
        if brief.depth(ws) == "brief" and not current:
            result["stopping_rule"] = {
                "read": False,
                "why": "a brief's rule reads the evidence map, which is not built from these "
                "cards: call build_map with outcome_sides, then read contract_status",
            }
        else:
            verdict = stopping(ws)
            result["stopping_rule"] = {
                "met": verdict.ok,
                # an unmet rule that only informs opens no repair task: another round, or
                # going on to the hypotheses, is the agent's judgement
                "informs_only": verdict.not_applicable,
                "reason": verdict.reason,
                "another_round_possible": not limit(ws),
            }
        return result

    return run


def review_tools(
    literature: Callable[[RunContext], LiteraturePort],
    stopping: Callable[[Workspace], CheckResult],
    limit: Callable[[Workspace], str],
) -> list[HarnessTool]:
    tool = Tool(
        "review_round",
        "Run one round of the literature review in code: send the queries to the sources of the "
        "locked protocol, screen the new records, fill the cards of the included ones, appraise "
        "them and update the PRISMA counts. Queries are search strings of the protocol: a new "
        "term for a concept is a protocol amendment you write and lock first, and each query "
        "runs once per source. The result holds counts and what the stopping rule says; it "
        "never leaves a round half done without saying where it stopped. Once the evidence map "
        "has its outcome_sides, the round rebuilds the map, so the stopping rule reads current "
        "cells. You choose the queries of the next round, and when the review has enough or "
        "cannot get more. Give priority, record ids you choose, to have those records read first "
        "when the stage budget may cut the reading short. Give deep, record ids each with a kind "
        "and a reason, for the records whose open-access methods and results you want read; "
        "the others are read from the title and abstract, and the review states how many.",
        ReviewRoundArgs,
        _review_round(literature, stopping, limit),
        mutates=True,
    )
    return [HarnessTool(tool, REVIEW_ROUND.name)]
