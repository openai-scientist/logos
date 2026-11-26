"""record_prior_knowledge: the researcher says what they have already seen of this data.

The secondary data preregistration template asks it because prior sight of the data can bear on
the analysis. Only the researcher's recorded reply counts: the tool takes no text from the agent.
Before the lock the question must be settled, and a reply that says nothing is stated in the plan
as not recorded."""

from __future__ import annotations

from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import AskOption, Tool
from logos_engine.answering import under_answer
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
from pydantic import BaseModel

from logos_experiment_design.plan import current_diagnosis
from logos_experiment_design.tools.common import decide_or_ask, refuse
from logos_experiment_design.tools.decision import ACCEPT, DECLINE
from logos_experiment_design.tools.diagnosis import settle_label
from logos_experiment_design.workspace import mapping, put

#: The tool puts the question itself and records only a researcher's reply, so the action passes
#: the pipeline without a question of its own: a second one would ask the same thing twice.
RECORD_PRIOR_KNOWLEDGE = ActionType(
    name="experiment_design.record_prior_knowledge", group=ActionGroup.read_compute
)
KEY = "prior_knowledge"
QUESTION = frame(
    "Before the plan is locked: have you already looked at this dataset yourself?",
    "For example a table, a chart, an average or an earlier analysis of these rows.",
    "Answer as it was. If you looked at nothing, pick the first option. If you looked at "
    "something, type what you looked at.",
    "If you skip, the plan says only that your answer was not recorded. It does not say that you "
    "saw nothing.",
    "Looking first can steer what you choose to test, so a reader of the study needs to know.",
)
WHY = "Only you know what you have looked at."


class PriorArgs(BaseModel):
    pass


def _store(ws: Workspace, status: str, text: str, reason: str, actor: Actor) -> dict[str, Any]:
    put(ws, KEY, {"status": status, "text": text, "reason": reason}, actor)
    # a reply that says the researcher looked at the data can take the label of a diagnosed claim;
    # a light diagnosis holds no power yet, and the label is settled when the power is measured
    for hid, entry in mapping(ws, "diagnosis").items():
        if not entry.get("light") and current_diagnosis(ws, hid) is not None:
            settle_label(ws, hid, entry)
    return {"ok": True, "status": status}


def _ask() -> Ask:
    """The suggestion, to skip, comes first; what the researcher looked at is typed."""
    return Ask(
        header="Prior look",
        text=QUESTION,
        options=(
            AskOption(
                id=DECLINE,
                label="Skip: the plan will say this was not recorded",
                description="The plan says your answer was not recorded, not that you saw nothing.",
            ),
            AskOption(
                id=ACCEPT,
                label="No, I have not looked at the data",
                description="The plan records that you saw none of these rows before it.",
            ),
        ),
        recommended=DECLINE,
        why=WHY,
    )


def _record(ctx: RunContext, args: PriorArgs) -> dict[str, Any]:
    ws = current_workspace()
    if ws.get(KEY) is not None:
        return refuse("the prior knowledge is recorded already")
    try:
        answer = decide_or_ask(
            ctx,
            KEY,
            lambda ws: _ask(),
            (KEY,),
            why="Prior sight of the data is not recorded: the plan says so as a limit, and does "
            "not say that nothing was seen. Type what you looked at at the lock note to record it.",
        )
    except QuestionRefused as exc:
        return refuse(str(exc))
    if answer.by != "researcher":
        return _store(ws, "not_recorded", "", "no researcher answered the question", Actor.code)
    with under_answer(answer.ref(KEY)):
        if answer.option_id == ACCEPT:
            return _store(ws, "none_seen", "", "", Actor.user)
        text = answer.text.strip()
        if answer.option_id == DECLINE or not text:
            reason = (
                "the researcher chose not to say" if answer.option_id == DECLINE else "empty reply"
            )
            return _store(ws, "not_recorded", "", reason, Actor.user)
        return _store(ws, "recorded", text, "", Actor.user)


def prior_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "record_prior_knowledge",
                "Ask the researcher what they have already seen of this data, and record their "
                "reply. You pass no text: your own guess is never the reply. Call it once, "
                "before lock_plan; the plan states the reply, or that none was recorded.",
                PriorArgs,
                _record,
                mutates=True,
            ),
            RECORD_PRIOR_KNOWLEDGE.name,
        )
    ]
