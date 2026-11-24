"""One round of the literature review in one call. Code sends the queries to the sources, screens
the new records, fills the cards of the included ones, appraises them and counts the flow; the
agent chooses the queries of each round and whether another round is worth it. The result holds
counts and what the stopping rule says, all computed: no step of it is a model's number."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import CheckResult, HarnessTool, Workspace, current_workspace
from pydantic import BaseModel, Field

from logos_hypothesis.evidence import brief
from logos_hypothesis.evidence.appraisal import (
    AppraiseArgs,
    _appraise,
    appraisal_pending,
    check_appraisal,
)
from logos_hypothesis.evidence.cards import ExtractArgs, _extract, cards_pending, check_cards
from logos_hypothesis.evidence.evidence_map import BuildMapArgs, _build_map_tool, check_map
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
    "next",
    "stopped",
)
_SHOWN_FAILURES = 5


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
    backlog: bool = Field(
        False,
        description="Also screen up to one more round cap of the records the cap left over.",
    )


def _failed(failures: list[Any]) -> list[Any]:
    return failures[:_SHOWN_FAILURES]


def _review_round(
    literature: Callable[[RunContext], LiteraturePort],
    stopping: Callable[[Workspace], CheckResult],
    limit: Callable[[Workspace], str],
) -> Callable[[RunContext, ReviewRoundArgs], Any]:
    search = _run_search(literature)

    async def run(ctx: RunContext, args: ReviewRoundArgs) -> dict[str, Any]:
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
        if cards_pending(ws):
            found = await _extract(ctx, ExtractArgs())
            if stop := halted("cards", found):
                return stop
            done["cards"] = {
                "extracted": len(found["extracted"]),
                "failed": _failed(found["failed"]),
            }
        if appraisal_pending(ws):
            found = await _appraise(ctx, AppraiseArgs())
            if stop := halted("appraisal", found):
                return stop
            done["appraisal"] = {
                "appraised": len(found["appraised"]),
                "failed": _failed(found["failed"]),
            }

        # The map is rebuilt only when the agent has given its sides: the stopping rule of a brief
        # reads the stored map, so a stale map would give the rule a wrong answer.
        if check_cards(ws).ok and check_appraisal(ws).ok and not check_map(ws).ok:
            _build_map_tool(ctx, BuildMapArgs())
        current = check_map(ws).ok
        result: dict[str, Any] = {**done, "prisma": ws.get("prisma")}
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
        "cannot get more.",
        ReviewRoundArgs,
        _review_round(literature, stopping, limit),
        mutates=True,
    )
    return [HarnessTool(tool, REVIEW_ROUND.name)]
