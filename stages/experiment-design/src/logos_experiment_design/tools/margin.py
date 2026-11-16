"""ask_margin: ask the researcher, in a workbench run, the smallest effect that matters."""

from __future__ import annotations

import math
from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import AskOption, Tool
from logos_engine.context import RunContext
from logos_engine.harness import (
    Actor,
    Ask,
    HarnessTool,
    QuestionRefused,
    current_workspace,
    frame,
)
from pydantic import BaseModel

from logos_experiment_design import releases
from logos_experiment_design.tools.common import ask_researcher, refuse, unknown_hypothesis
from logos_experiment_design.tools.decision import (
    MARGIN_MATTERS,
    _record_statement,
    _sealed_margin_lines,
    _typed_margin,
)
from logos_experiment_design.workbench import build, state
from logos_experiment_design.workspace import hypothesis_of, mapping, put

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


POINTS = "percentage points"


def event_share(ctx: RunContext, ws: Any, hid: str) -> tuple[str, float] | None:
    """The label that counts as the event of ``hid`` and its share among the rows a design may
    read before the lock; None when the design has no event or its labels cannot be released."""
    program = mapping(ws, "programs").get(hid) or {}
    event = program.get("event_level")
    if event is None or len(program.get("outcome") or []) != 1:
        return None
    outcome = program["outcome"][0]
    if releases.release_missing(ctx, ws, [releases.levels_args(ws, outcome)]):
        return None
    levels = (releases.shown_levels(ws, outcome) or {}).get("levels") or []
    counts = {str(x["label"]): int(x["count"]) for x in levels}
    total = sum(counts.values())
    if total <= 0 or not 0 < counts.get(str(event), 0) < total:
        return None
    return str(event), counts[str(event)] / total


def points_to_log_odds(share: float, points: float) -> float | None:
    """The log odds ratio that moves an event share by ``points`` percentage points: upward when
    the share has that much room, else downward; None when it has room neither way."""
    step = points / 100.0

    def logit(p: float) -> float:
        return math.log(p / (1.0 - p))

    if step <= 0:
        return None
    if share + step < 1.0:
        return logit(share + step) - logit(share)
    if share - step > 0.0:
        return logit(share) - logit(share - step)
    return None


def _points_lines(ws: Any, hid: str, event: str, share: float) -> list[str]:
    """The margin question of an event in words a novice can answer: a change of its share."""
    program = mapping(ws, "programs")[hid]
    outcome, exposure = program["outcome"][0], program["exposure"][0]
    contrast = ((mapping(ws, "estimands").get(hid) or {}).get("exposure") or {}).get("contrast")
    between = (
        f"between {contrast[1]} and {contrast[0]} on {exposure}"
        if isinstance(contrast, list) and len(contrast) == 2
        else f"for each extra unit of {exposure}"
    )
    return [
        f"For {hid}: what is the smallest change in the share of rows with {outcome} = {event}, "
        f"in {POINTS}, worth acting on {between}?",
        f"For scale: {100 * share:.3g}% of the rows read so far have {outcome} = {event}.",
    ]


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
    event = event_share(ctx, ws, hid)
    if event is not None:
        decision, *data = _points_lines(ws, hid, *event)
    else:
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
    stated = None
    if typed is not None and typed > 0 and event is not None:
        # the researcher answered in percentage points; the test reads a log odds ratio
        stated = {"value": typed, "unit": POINTS, "event": event[0], "share": event[1]}
        converted = points_to_log_odds(event[1], typed)
        typed = None if converted is None else float(f"{converted:.4g}")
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
    if stated is not None:
        held = mapping(ws, "sesoi_statements")
        put(ws, "sesoi_statements", {**held, hid: {**held[hid], "stated": stated}}, Actor.code)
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
