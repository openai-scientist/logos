"""Put a question again whose earlier answer code used, because the researcher said to change it.

Code used the researcher's earlier answer (the claim they stated or skipped, the gaps they chose)
in place of the question and said so where the set is approved. When the researcher rejects the
set and says to change one of them, the agent calls ``ask_again``: code forgets that it used the
earlier answer and asks the researcher, showing the earlier answer. A changed claim replaces the
student's hypothesis under the same id; a changed choice of gaps is made again, and the agent then
revises the hypotheses on gaps no longer chosen."""

from __future__ import annotations

from typing import Any, Literal

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import Actor, HarnessTool, current_workspace
from pydantic import BaseModel, Field

from logos_hypothesis import earlier, gap_choice, gaps, ledger
from logos_hypothesis.hypotheses import _hypotheses, known_gaps, researcher_claim
from logos_hypothesis.student_claim import KEY, ask_claim_again, student_hypothesis

ASK_AGAIN = ActionType(name="hypothesis.ask_again", group=ActionGroup.read_compute)
TOOL = "ask_again"


class AskAgainArgs(BaseModel):
    topic: Literal["claim", "gaps"] = Field(
        description="Which earlier answer the researcher wants to change: claim or gaps."
    )


def _replace_student(ws: Any) -> list[str]:
    """Put the student's hypothesis in line with the new answer: the new claim under the old id,
    or none when the researcher now states none. The ids of the hypotheses it changed."""
    claim = ws.get(KEY) or {}
    old = [h for h in _hypotheses(ws) if researcher_claim(h)]
    others = [h for h in _hypotheses(ws) if not researcher_claim(h)]
    if claim.get("status") != "stated":
        if old:
            ws.put("hypotheses", others, Actor.code)
        return [h["id"] for h in old]
    if not old and ws.get("evidence_map") is None:
        return []  # code stores the claim once the evidence map exists (``claim_call``)
    stored = student_hypothesis(ws, claim)
    if old:
        stored["id"] = old[0]["id"]
        kept = [stored if h is old[0] else h for h in _hypotheses(ws) if h is old[0] or h in others]
    else:
        kept = [*_hypotheses(ws), stored]
    ws.put("hypotheses", kept, Actor.code)
    ledger.record_hypothesis(ws, stored, "researcher")  # the student's new claim
    known_gaps(ws)
    return [stored["id"]]


async def _ask_again(ctx: RunContext, args: AskAgainArgs) -> dict[str, Any]:
    ws = current_workspace()
    held = earlier.carried_of(ws).get(args.topic)
    if held is None:
        return {
            "error": f"code used no earlier answer of {args.topic}; the researcher answered it "
            "in this run, so nothing is asked again"
        }
    earlier.drop_carried(ws, args.topic)
    before = f"You answered {held['word']} {held['where']}."
    try:
        if args.topic == earlier.CLAIM_TOPIC:
            await ask_claim_again(ctx, ws, before)
            return {"claim": (ws.get(KEY) or {}).get("status"), "changed": _replace_student(ws)}
        ws.put(gaps.SELECTED, None, Actor.code)
        chosen = await gap_choice._choose(ctx, gap_choice.ProposeArgs())
    except BaseException:
        # a pause or an interrupt during the ask must not lose the answer code used
        with ws.exclusive():
            ws.put(earlier.CARRIED, {**earlier.carried_of(ws), args.topic: held}, Actor.code)
        raise
    return {**chosen, "next": "revise the hypotheses whose gap is no longer chosen"}


def ask_again_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                TOOL,
                "Ask the researcher again a question whose earlier answer code used (claim or "
                "gaps). Call it only when the researcher rejected the set and said to change that "
                "answer.",
                AskAgainArgs,
                _ask_again,
                mutates=True,
            ),
            ASK_AGAIN.name,
        )
    ]
