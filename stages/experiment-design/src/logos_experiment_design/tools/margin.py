"""ask_margin: ask the researcher, in a workbench run, the smallest effect that matters."""

from __future__ import annotations

from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import AskOption, Tool
from logos_engine.context import RunContext
from logos_engine.harness import Ask, HarnessTool, QuestionRefused, current_workspace, frame
from pydantic import BaseModel

from logos_experiment_design.tools.common import ask_researcher, refuse, unknown_hypothesis
from logos_experiment_design.tools.decision import (
    MARGIN_MATTERS,
    _record_statement,
    _sealed_margin_lines,
    _typed_margin,
)
from logos_experiment_design.workbench import build, state
from logos_experiment_design.workspace import hypothesis_of, mapping

ASK_MARGIN = ActionType(name="experiment_design.ask_margin", group=ActionGroup.read_compute)
NOT_KNOWN = "unknown"
DIRECTION_ONLY = "direction_only"
SUGGESTED = (
    "Type one number, in the units the question names, if you can say why a change of that size "
    "would matter to a reader. If you cannot, say that you do not know yet. Do not pick a number "
    "to get a result."
)
OTHERWISE = (
    "With no value the result says only the direction of the difference, never whether it is "
    "large enough to matter, and the plan says so. A larger value makes it easier to conclude "
    "that no effect matters and harder to conclude that one does; a smaller value does the "
    "reverse."
)


class MarginArgs(BaseModel):
    hypothesis_id: str


def _ask(ctx: RunContext, args: MarginArgs) -> dict[str, Any]:
    ws = current_workspace()
    if not state.on(ws):
        return refuse("this run is not a workbench run: the agent proposes a margin itself")
    if reason := unknown_hypothesis(ws, args.hypothesis_id):
        return refuse(reason)
    hid = args.hypothesis_id
    if hid not in mapping(ws, "programs"):
        return refuse(f"{hid} has no design, so no effect measure names the units of a margin")
    stated = (mapping(ws, "sesoi_statements").get(hid) or {}).get("sesoi")
    if stated is not None:
        return {"ok": True, "hypothesis_id": hid, "stated": True, "note": "asked already"}
    if hid in (ws.get(state.MARGIN_NOT_KNOWN) or []):
        return {"ok": True, "hypothesis_id": hid, "stated": False, "note": "asked already"}
    decision, *data = _sealed_margin_lines(ctx, ws, hid)
    ask = Ask(
        header="Margin",
        text=frame(decision, " ".join(data), SUGGESTED, OTHERWISE, MARGIN_MATTERS),
        options=(
            AskOption(
                id=NOT_KNOWN,
                label="I do not know yet",
                description="The plan says no smallest effect that matters was set.",
            ),
            AskOption(
                id=DIRECTION_ONLY,
                label="Only the direction matters for my question",
                description="The plan says the question is about the direction, not the size.",
            ),
        ),
        recommended=NOT_KNOWN,
        why="Only you can say what size of difference would matter to a reader.",
        sealed=True,
    )
    try:
        answer = ask_researcher(ctx, f"margin:{hid}", lambda _: ask, ("sesoi_statements",))
    except QuestionRefused as exc:
        return refuse(f"{hid}: {exc}")
    typed = _typed_margin(answer)
    if typed is None or typed <= 0:
        state.note_margin_not_known(ws, hid)
        return {
            "ok": True,
            "hypothesis_id": hid,
            "stated": False,
            "note": "the researcher stated no value; the plan keeps the gap and the result will "
            "say a direction only",
        }
    _record_statement(ws, hid, typed, answer)
    hypothesis = hypothesis_of(ws, hid)
    assert hypothesis is not None
    build.rebuild(ctx, ws, hypothesis)
    return {
        "ok": True,
        "hypothesis_id": hid,
        "stated": True,
        "decision_rule": mapping(ws, "decision_rules").get(hid),
        "gaps": [g["text"] for g in state.gaps_of(ws) if g["field"] == hid],
    }


def margin_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "ask_margin",
                "Ask the researcher, in a workbench run and before the lock, the smallest effect "
                "of one hypothesis that would matter, in the units of its effect measure. You "
                "pass no value: the researcher types one number or says they do not know yet. "
                "With a value code writes the decision rule and builds the design again; with "
                "none the plan keeps the gap. Each hypothesis is asked once.",
                MarginArgs,
                _ask,
                memo=False,
                mutates=True,
            ),
            ASK_MARGIN.name,
        )
    ]
