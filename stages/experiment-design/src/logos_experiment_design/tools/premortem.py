"""record_premortem: the researcher says what could explain a result opposite to the prediction.

The question is asked once, before the lock, and it never blocks: a skip, a reply with no reason,
an away researcher and an auto run all go on with an empty list, and an away researcher is
recorded as an assumption. Only the researcher's recorded reply counts: the tool takes no text from
the agent. The plan carries each reason as an item, and the execution stage sets each one against
the results after the unseal. No verdict, grade, gate or margin reads it."""

from __future__ import annotations

import re
from typing import Any

from logos_contract.actions import ActionGroup, ActionType, Presence
from logos_engine import AskOption, Tool
from logos_engine.context import RunContext
from logos_engine.harness import (
    Actor,
    Ask,
    HarnessTool,
    QuestionRefused,
    Workspace,
    current_workspace,
    frame,
)
from logos_engine.harness.permissions import policy_for
from pydantic import BaseModel

from logos_experiment_design.tools.common import ask_researcher, refuse
from logos_experiment_design.tools.decision import ACCEPT, DECLINE
from logos_experiment_design.workspace import put

#: The tool puts the question itself and records only a researcher's reply, so the action passes
#: the pipeline without a question of its own: a second one would ask the same thing twice.
RECORD_PREMORTEM = ActionType(
    name="experiment_design.record_premortem", group=ActionGroup.read_compute
)
KEY = "premortem"
ITEM_PREFIX = "PM"
ASKED = "If the result is the opposite of the prediction, what could the reason be?"
QUESTION = frame(
    ASKED,
    "Think of the prediction of each hypothesis in the plan.",
    "Write one reason on each line. If no reason comes to mind, pick the first option.",
    "If you skip, the plan has no reasons of yours. The results are then read without them.",
    "A reason named before the results are seen can be checked fairly against them later.",
)
WHY = "Only you know what you would expect to be the cause of a surprise."
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s*")


class PremortemArgs(BaseModel):
    pass


def premortem_pending(ws: Workspace) -> str | None:
    """Why the plan cannot be locked yet, or None once the question is settled."""
    if ws.get(KEY) is not None:
        return None
    return "the question of the pre-mortem is not settled: call record_premortem, then lock_plan"


def reasons_of(text: str) -> list[str]:
    """The reasons in a reply: one for each non-empty line, without its list marker."""
    lines = (_BULLET.sub("", line).strip() for line in text.splitlines())
    return [line for line in lines if line]


def _store(
    ws: Workspace, status: str, items: list[str], reason: str, actor: Actor
) -> dict[str, Any]:
    stored = [{"id": f"{ITEM_PREFIX}{i}", "text": text} for i, text in enumerate(items, start=1)]
    put(ws, KEY, {"status": status, "items": stored, "reason": reason}, actor)
    return {"ok": True, "status": status, "reasons": len(stored)}


def _ask() -> Ask:
    """The suggestion, to skip, comes first; a reply typed in the researcher's own words is a
    list of reasons."""
    return Ask(
        header="Pre-mortem",
        text=QUESTION,
        options=(
            AskOption(
                id=DECLINE,
                label="Skip: the plan will carry no reasons",
                description="The plan states no reason of yours; the results are read without one.",
            ),
            AskOption(
                id=ACCEPT,
                label="No reason comes to mind",
                description="The plan records that you were asked and named no reason.",
            ),
        ),
        recommended=DECLINE,
        why=WHY,
    )


def _record(ctx: RunContext, args: PremortemArgs) -> dict[str, Any]:
    ws = current_workspace()
    if ws.get(KEY) is not None:
        return refuse("the pre-mortem is recorded already")
    if policy_for(ctx.request).presence is Presence.away:
        # nobody is there to answer: go on with no reason and record that it was assumed
        ctx.assume(ASKED, [], "", "the researcher is away")
        return _store(ws, "not_recorded", [], "the researcher is away", Actor.code)
    try:
        answer = ask_researcher(ctx, KEY, lambda ws: _ask(), (KEY,))
    except QuestionRefused as exc:
        return refuse(str(exc))
    if answer.by != "researcher":
        return _store(ws, "not_recorded", [], "no researcher answered the question", Actor.code)
    if answer.option_id == ACCEPT:
        return _store(ws, "none_given", [], "", Actor.user)
    if answer.option_id == DECLINE or not (reasons := reasons_of(answer.text)):
        reason = "the researcher chose not to say" if answer.option_id == DECLINE else "empty reply"
        return _store(ws, "not_recorded", [], reason, Actor.user)
    return _store(ws, "recorded", reasons, "", Actor.user)


def premortem_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "record_premortem",
                "Ask the researcher what could explain a result opposite to the prediction, and "
                "record their reply. You pass no text: your own guess is never the reply. Call it "
                "once, before lock_plan; the plan carries each reason the researcher gave.",
                PremortemArgs,
                _record,
                mutates=True,
            ),
            RECORD_PREMORTEM.name,
        )
    ]
