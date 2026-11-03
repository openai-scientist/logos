"""record_forecasts: the model's forecast of each hypothesis, recorded before the lock.

A forecast is the probability that the verdict of a hypothesis will be ``supported``, with a
one-line reason. It is a stated value of a model, not a result: the model has seen no estimate. The
lock keeps it; no verdict, grade, gate, margin or next step reads it. After the unseal the execution
stage scores it against the verdict."""

from __future__ import annotations

import math
from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import HarnessTool, Workspace, current_workspace
from pydantic import BaseModel

from logos_experiment_design.tools.common import first, refuse, unknown_hypothesis
from logos_experiment_design.workspace import hypotheses_of, mapping, put

#: Recording a forecast changes no estimate, margin or verdict and asks the researcher nothing, so
#: the action passes the pipeline at every level and shows no question.
RECORD_FORECASTS = ActionType(
    name="experiment_design.record_forecasts", group=ActionGroup.read_compute
)
MIN_PROBABILITY = 0.01
MAX_PROBABILITY = 0.99
MAX_REASON_CHARS = 240


class ForecastEntry(BaseModel):
    hypothesis_id: str
    probability: float
    reason: str


class ForecastArgs(BaseModel):
    forecasts: list[ForecastEntry]


def forecast_problems(hid: str, entry: dict[str, Any] | None) -> list[str]:
    """What is wrong with the forecast of ``hid``: it is missing, its probability is outside the
    bounds, or its reason is empty, longer than one line or longer than the limit."""
    if entry is None:
        return [f"{hid}: it has no forecast"]
    found: list[str] = []
    probability = entry.get("probability")
    if (
        isinstance(probability, bool)
        or not isinstance(probability, int | float)
        or math.isnan(probability)
        or not MIN_PROBABILITY <= probability <= MAX_PROBABILITY
    ):
        found.append(
            f"{hid}: the forecast probability {probability!r} must be a number from "
            f"{MIN_PROBABILITY} to {MAX_PROBABILITY}"
        )
    reason = str(entry.get("reason") or "").strip()
    if not reason:
        found.append(f"{hid}: the forecast has no reason")
    elif "\n" in reason or "\r" in reason or len(reason) > MAX_REASON_CHARS:
        found.append(
            f"{hid}: the forecast reason must be one line of at most {MAX_REASON_CHARS} characters"
        )
    return found


def forecasts_problems(ws: Workspace) -> list[str]:
    """Every forecast problem of the plan: one forecast per hypothesis the plan covers."""
    stored = mapping(ws, "forecasts")
    return [p for h in hypotheses_of(ws) for p in forecast_problems(h["id"], stored.get(h["id"]))]


def _record(ctx: RunContext, args: ForecastArgs) -> dict[str, Any]:
    ws = current_workspace()
    entries: dict[str, dict[str, Any]] = {}
    for entry in args.forecasts:
        if reason := unknown_hypothesis(ws, entry.hypothesis_id):
            return refuse(reason)
        if entry.hypothesis_id in entries:
            return refuse(f"{entry.hypothesis_id}: it has two forecasts in this call")
        entries[entry.hypothesis_id] = {
            "probability": entry.probability,
            "reason": entry.reason.strip(),
        }
    if problems := [p for hid, e in entries.items() for p in forecast_problems(hid, e)]:
        return refuse(first(problems))
    put(ws, "forecasts", {**mapping(ws, "forecasts"), **entries})
    return {"ok": True, "recorded": sorted(entries)}


def forecast_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "record_forecasts",
                "Record your forecast of every hypothesis of the plan before the lock: the "
                f"probability, from {MIN_PROBABILITY} to {MAX_PROBABILITY}, that its verdict "
                "will be supported, with a one-line reason. You have seen no estimate, so the "
                "reason rests on the literature and the design. The forecast is labelled a model "
                "forecast and decides nothing; code scores it after the results are opened.",
                ForecastArgs,
                _record,
                mutates=True,
            ),
            RECORD_FORECASTS.name,
        )
    ]
