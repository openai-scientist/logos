"""Search, screen and extract evidence selected for a scientific purpose. The result gives
the agent the documented coverage and the gaps it can investigate or carry forward."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import BudgetExhausted, StageCapReached, Tool
from logos_engine.context import RunContext
from logos_engine.harness import Actor, CheckResult, HarnessTool, Workspace, current_workspace
from logos_engine.harness.clock import remaining_repair_reason
from pydantic import BaseModel, Field

from logos_hypothesis.evidence import brief, prescreen, researcher_checks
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
    thin_cells,
)
from logos_hypothesis.evidence.models import REVIEW_LIMIT, kept_for
from logos_hypothesis.evidence.round_synthesis import round_synthesis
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
        "an earlier call left or reads selected records, sending nothing.",
    )
    reason: str = Field(
        min_length=1,
        description="Why this round: what the last round or the evidence map showed, in a plain "
        "sentence with no number.",
    )
    serves: list[str] = Field(
        default_factory=list,
        description="What this round is for: the ids of the hypotheses it could support, refute "
        "or adjust (H1), or a mechanism or rival in words when it explores outside the "
        "hypotheses you hold. The result then says what changed for each hypothesis.",
    )
    priority: list[str] = Field(
        default_factory=list,
        description="Order the selected records when some should be read first.",
    )
    screen: list[str] | None = Field(
        default=None,
        description="Screen these record IDs for the stated purpose. An empty list leaves new "
        "records available for inspection before choosing which to screen. Omit to use the "
        "normal round screening. Unscreened records remain available and are counted.",
    )
    extract: list[DeepRead] = Field(
        default_factory=list,
        description="Included records to extract from abstracts, with the scientific purpose "
        "of each card. Read the screening decisions to choose records that could change "
        "a hypothesis or how you would test it.",
    )
    deep: list[DeepRead] = Field(
        default_factory=list,
        description="Included records to extract using open-access methods and results when "
        "available, with the scientific purpose of that reading.",
    )
    backlog: bool = Field(
        False,
        description="Also screen up to one more round cap of the records the cap left over.",
    )


def _failed(failures: list[Any]) -> list[Any]:
    return failures[:_SHOWN_FAILURES]


def _room(first: bool = False) -> str:
    """Why this call cannot start another batch, or an empty string when it can. The round has no
    ceiling of its own: the budget the task has left is what stops it."""
    return remaining_repair_reason(within_share=not first) or ""


def review_limit_gaps(ws: Workspace) -> list[str]:
    """The work a limit interrupted during the review."""
    cut = ws.get(REVIEW_LIMIT) or {}
    if not (why := cut.get("reason")):
        return []
    return [
        f"Literature review cut short ({why}). At that point {cut['cards_pending']} records "
        f"awaited extraction and {cut['appraisals_pending']} cards awaited appraisal."
    ]


def unextracted_gaps(ws: Workspace) -> list[str]:
    count = len(records_without_card(ws))
    return [f"Literature review: {count} included records have no evidence card."] if count else []


def _selected_for_extraction(ws: Workspace, args: ReviewRoundArgs) -> list[str]:
    selected = dict.fromkeys(item.record_id for item in (*args.extract, *args.deep))
    unread = set(records_without_card(ws))
    ordered = dict.fromkeys([*args.priority, *selected])
    return [r for r in ordered if r in selected and r in unread]


def _cut_short(
    ws: Workspace,
    done: dict[str, Any],
    why: str,
    args: ReviewRoundArgs,
    before: dict[str, set[str]],
    cards_before: set[str] | None = None,
) -> dict[str, Any]:
    """The result of a round that stopped before its cards and appraisals were done: what is
    stored stays, and the limit is recorded for the stage to state."""
    waiting = _selected_for_extraction(ws, args)
    waiting_cards = len(waiting)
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
    unread = [{"record_id": r, "title": titles.get(r, "")} for r in waiting[:_SHOWN_UNREAD]]
    return {
        **done,
        "prisma": ws.get("prisma"),
        "stopped": {
            "reason": why,
            "cards_pending": waiting_cards,
            "appraisals_pending": waiting_appraisals,
            "unread_records": unread,
        },
        "next": "If more reading would change a hypothesis, use extract or deep with a reason "
        "for each record. The unfinished reading is recorded as a limit.",
        "cell_yield": cell_yield(ws, before),
        "synthesis": round_synthesis(ws, before, cards_before or set(), args.serves),
    }


def cell_yield(ws: Workspace, before: dict[str, set[str]] | None = None) -> list[dict[str, Any]]:
    """What each round added to each cell of the question, from the screening: for a cell, the
    records kept for it by the round that found them, the studies placed in the map so far, and
    its last round's addition. A final row holds the records kept for a purpose with no cell and
    the ones excluded as outside the question. Counts only: whether a cell is thin, or the search
    has enough, is the agent's judgement."""
    protocol = ws.get("protocol") or {}
    round_of = {r["record_id"]: r["found_in_round"] for r in ws.get("records") or []}
    by_cell: dict[str, dict[int, int]] = {}
    no_cell: dict[int, int] = {}
    legacy_unassigned: dict[int, int] = {}
    newly_kept: Counter[str] = Counter()
    outside = 0
    for screened in ws.get("screening") or []:
        if not screened["include"]:
            outside += screened.get("reason") in ("wrong_exposure", "wrong_outcome")
            continue
        cells, purpose = kept_for(screened)
        found = round_of.get(screened["record_id"], 1)
        targets = [by_cell.setdefault(cell, {}) for cell in cells]
        if not targets:
            targets = [no_cell if purpose else legacy_unassigned]
        for target in targets:
            target[found] = target.get(found, 0) + 1
        if before is not None:
            newly_kept.update(set(cells or [""]) - before.get(screened["record_id"], set()))
    placed = {
        f"{c['exposure']} x {c['outcome']}": c["study_count"]
        for c in (ws.get("evidence_map") or {}).get("cells") or []
    }
    last = max(
        (entry["round"] for entry in ws.get("search_log") or []),
        default=max(round_of.values(), default=1),
    )
    rows = [
        {
            "cell": f"{e['key']} x {o['key']}",
            "kept_by_round": dict(sorted(by_cell.get(f"{e['key']} x {o['key']}", {}).items())),
            "added_last_round": by_cell.get(f"{e['key']} x {o['key']}", {}).get(last, 0),
            **(
                {"kept_this_call": newly_kept[f"{e['key']} x {o['key']}"]}
                if before is not None
                else {}
            ),
            **(
                {"studies_placed": placed[f"{e['key']} x {o['key']}"]}
                if f"{e['key']} x {o['key']}" in placed
                else {}
            ),
        }
        for e in protocol.get("exposures") or []
        for o in protocol.get("outcomes") or []
    ]
    rows.append(
        {
            "cell": "kept for a purpose, no cell",
            "kept_by_round": dict(sorted(no_cell.items())),
            "legacy_unassigned_by_round": dict(sorted(legacy_unassigned.items())),
            "excluded_as_outside_the_question": outside,
            **({"kept_this_call": newly_kept[""]} if before is not None else {}),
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
) -> Callable[[RunContext, ReviewRoundArgs], Any]:
    search = _run_search(literature, early=prescreen.start)

    async def run(ctx: RunContext, args: ReviewRoundArgs) -> dict[str, Any]:
        ws = current_workspace()
        before = {
            s["record_id"]: set(kept_for(s)[0] or [""])
            for s in ws.get("screening") or []
            if s["include"]
        }
        cards_before = {c["card_id"] for c in ws.get("cards") or []}
        try:
            return await review(ctx, args, before, cards_before)
        except (BudgetExhausted, StageCapReached) as stop:
            # the run's token budget ended the round: what it stored stays, and the stage states
            # that the reading was cut short, so the limit is not lost when the stage ends
            if ws.get("protocol") is not None:
                included = included_records(ws)
                listed = [r for r in dict.fromkeys(args.priority) if r in included]
                have = {c["record_id"] for c in ws.get("cards") or []}
                done = (
                    {"priority": {"listed": len(listed), "read": sum(r in have for r in listed)}}
                    if listed
                    else {}
                )
                _cut_short(
                    ws,
                    done,
                    f"the token budget ran out ({type(stop).__name__})",
                    args,
                    before,
                    cards_before,
                )
            raise

    async def review(
        ctx: RunContext, args: ReviewRoundArgs, before: dict[str, set[str]], cards_before: set[str]
    ) -> dict[str, Any]:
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

        if args.queries or not ws.get("search_log"):
            if why := _room():
                return _cut_short(ws, done, why, args, before, cards_before)
            found = await search(
                ctx, RunSearchArgs(queries=args.queries or protocol["search_strings"])
            )
            if "error" in found:
                return found
            done["search"] = found
        elif not (
            args.backlog
            or args.screen is not None
            or args.extract
            or args.deep
            or screening_pending(ws)
            or cards_pending(ws)
            or appraisal_pending(ws)
        ):
            return {"error": "no round is unfinished: name the search strings of a new round"}

        screen_now = args.screen is not None or screening_pending(ws)
        if (screen_now or args.backlog) and (why := _room()):
            return _cut_short(ws, done, why, args, before, cards_before)
        # a screening against a newer protocol version is a new decision on the record
        screened_before = {
            (s["record_id"], s["protocol_version"]) for s in ws.get("screening") or []
        }
        if screen_now:
            found = await _screen(ctx, ScreenArgs(), literature, selected=args.screen)
            if stop := halted("screening", found):
                return stop
            done["screening"] = {k: found[k] for k in _SCREENING_KEYS if k in found}
        if args.backlog:
            found = await _screen(ctx, ScreenArgs(backlog=True), literature)
            if stop := halted("screening the backlog", found):
                return stop
            done["backlog"] = {k: found[k] for k in _SCREENING_KEYS if k in found}
        if screen_now or args.backlog:
            new_ids = [
                s["record_id"]
                for s in ws.get("screening") or []
                if (s["record_id"], s["protocol_version"]) not in screened_before
            ]
            if checked := await researcher_checks.screening_check(ctx, ws, new_ids):
                done["researcher_screening_check"] = checked

        # The cards go in parts, and the cards of each part are appraised before the next part
        # starts, so a cut always leaves appraisals for the cards that were read and the map can
        # be built from them.
        cut = ""
        extracted: list[str] = []
        failed_cards: list[Any] = []
        appraised: list[str] = []
        failed_batches: list[Any] = []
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

        pending = _selected_for_extraction(ws, args)
        requested = dict.fromkeys(item.record_id for item in (*args.extract, *args.deep))
        if ignored := [r for r in requested if r not in included]:
            done["not_included"] = ignored
        batch_size = ctx.settings.card_concurrency * 2
        while pending or cards_pending(ws):
            part = pending[:batch_size]
            if part and (cut := _room(first=not ws.get("cards"))):
                break
            pending = pending[batch_size:]
            # with no record to read, the call only settles the cards the review dropped
            found = await _extract(
                ctx, ExtractArgs(record_ids=part, extract=args.extract, deep=args.deep)
            )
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
        # the researcher checks the findings before the map is built from them
        if checked := await researcher_checks.findings_check(ctx, ws, extracted):
            done["researcher_findings_check"] = checked
        listed = [r for r in dict.fromkeys(args.priority) if r in included]
        if listed:
            made = {c.removeprefix("card-") for c in extracted}  # the cards of this call only
            done["priority"] = {"listed": len(listed), "read": sum(r in made for r in listed)}
        if extracted or failed_cards:
            made = set(extracted)
            done["cards"] = {
                "extracted": len(extracted),
                "failed": _failed(failed_cards),
                "purpose_by_card": {
                    c["card_id"]: c["extraction_reason"]
                    for c in ws.get("cards") or []
                    if c["card_id"] in made and c.get("extraction_reason")
                },
            }
        if appraised or failed_batches:
            done["appraisal"] = {
                "saved": len(appraised),
                "failed": _failed(failed_batches),
                "failed_cards": sum(len(f["card_ids"]) for f in failed_batches),
            }
        if cut:
            return _cut_short(ws, done, cut, args, before, cards_before)
        if ws.get(REVIEW_LIMIT):
            ws.put(REVIEW_LIMIT, {}, Actor.code)

        # Once sides are known, rebuild the map against the evidence and coverage now held.
        if check_cards(ws).ok and check_appraisal(ws).ok and not check_map(ws).ok:
            _build_map_tool(ctx, BuildMapArgs())
        current = check_map(ws).ok
        if current and (checked := await researcher_checks.certainty_check(ctx, ws)):
            done["researcher_certainty_check"] = checked
            if checked.get("lifted_by_researcher"):
                _build_map_tool(ctx, BuildMapArgs())
                checked.pop("next", None)
                current = check_map(ws).ok
        mismatch = _map_mismatch(ws) if current else None
        result: dict[str, Any] = {
            **({"map_mismatch": mismatch} if mismatch else {}),
            **done,
            "prisma": ws.get("prisma"),
            "cell_yield": cell_yield(ws, before),
            "synthesis": round_synthesis(ws, before, cards_before, args.serves),
            "included_without_card": len(records_without_card(ws)),
        }
        if not ws.get("hypotheses"):
            result["next"] = (
                "Use propose_hypothesis for a provisional direction, mechanism or rival grounded "
                "in the question, table evidence or cards you hold. Use basis question or theory "
                "while the map and gap choice are open. Use the draft to decide which records "
                "or search could change it."
            )
        if current:
            result["map"] = [
                {"exposure": c["exposure"], "outcome": c["outcome"], "studies": c["study_count"]}
                for c in (ws.get("evidence_map") or {}).get("cells") or []
            ]
        if brief.depth(ws) == "brief" and not current:
            result["coverage"] = {
                "read": False,
                "why": "the map can report coverage once you give outcome_sides to build_map",
            }
        else:
            verdict = stopping(ws)
            result["coverage"] = {
                "status": "covered" if verdict.ok else "evidence_gap",
                "reason": verdict.reason,
                "cells": thin_cells(ws),
            }
        return result

    return run


def review_tools(
    literature: Callable[[RunContext], LiteraturePort],
    stopping: Callable[[Workspace], CheckResult],
) -> list[HarnessTool]:
    tool = Tool(
        "review_round",
        "Run one round of the literature review in code: send the queries to the sources of the "
        "locked protocol, screen the new records, and appraise the cards you request. "
        "Queries are search strings of the protocol: a new "
        "term for a concept is a protocol amendment you write and lock first, and each query "
        "runs once per source. The result holds counts and coverage gaps; it "
        "never leaves a round half done without saying where it stopped. Once the evidence map "
        "has its outcome_sides, the round rebuilds the map. Use the first synthesis to draft "
        "hypotheses with propose_hypothesis. Choose further queries or readings for what they "
        "could change. Give priority, record ids you choose, to have those records read first "
        "when the stage budget may cut the reading short. Use extract or deep with a kind and a "
        "reason for each card. Use screen to read a focused subset when more screening could "
        "change a direction, mechanism, rival or strength of a hypothesis. Unscreened and "
        "unextracted records remain available and are counted in the hand-off. Name in serves the "
        "hypotheses or the mechanism the round is for. The result holds a synthesis: per cell "
        "the studies, their directions and mechanisms and the records the round kept, and per "
        "hypothesis the new cards on its cell and columns with their directions and its rivals, "
        "so you read what changed and not the raw screening; read_object with keys gives any "
        "card or record in full.",
        ReviewRoundArgs,
        _review_round(literature, stopping),
        mutates=True,
    )
    return [HarnessTool(tool, REVIEW_ROUND.name)]
