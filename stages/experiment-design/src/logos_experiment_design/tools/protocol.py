"""set_protocol: the protocol of a hypothesis, with the fields of its claim type."""

from __future__ import annotations

from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import HarnessTool, Workspace, current_workspace
from pydantic import BaseModel, Field

from logos_experiment_design.tools.common import first, refuse, unknown_hypothesis
from logos_experiment_design.workspace import (
    PROTOCOL_FIELDS,
    hypothesis_of,
    known_after,
    mapping,
    put,
    timeline_of,
    variables_of,
)

SET_PROTOCOL = ActionType(name="experiment_design.set_protocol", group=ActionGroup.content_judgment)


class ProtocolArgs(BaseModel):
    hypothesis_id: str
    fields: dict[str, str] = Field(
        description="Every field of the claim type's protocol: causal claims emulate a target "
        "trial (eligibility, treatment_strategies, assignment, time_zero, follow_up, outcome, "
        "causal_contrast, assumptions); association claims have population, variables, summary; "
        "prediction claims have population, predictors, outcome, performance."
    )


def protocol_problems(ws: Workspace, hid: str, fields: dict[str, Any] | None) -> list[str]:
    hypothesis = hypothesis_of(ws, hid)
    if hypothesis is None:
        return [f"{hid}: it is not a hypothesis of the set"]
    if fields is None:
        return [f"{hid}: it has no protocol"]
    claim = hypothesis["claim_type"]
    wanted = PROTOCOL_FIELDS[claim]
    found = [
        f"{hid}: protocol.{name} is empty ({claim} claims need {name})"
        for name in wanted
        if not str(fields.get(name) or "").strip()
    ]
    found += [
        f"{hid}: protocol.{name} is not a field of a {claim} protocol"
        for name in fields
        if name not in wanted
    ]
    if claim == "causal":
        program = mapping(ws, "programs").get(hid) or {}
        covariates = program.get("covariates", hypothesis["covariates"])
        timeline = timeline_of(ws)
        after = [
            v
            for v in (*hypothesis["exposure"], *covariates)
            if known_after(timeline, v, variables_of(ws).get(v) or {}, hypothesis["outcome"])
        ]
        if after:
            found.append(
                f"{hid}: {', '.join(after)} is measured after the outcome and cannot be an "
                "exposure or covariate of a causal claim"
            )
    return found


def _set(ctx: RunContext, args: ProtocolArgs) -> dict[str, Any]:
    ws = current_workspace()
    if reason := unknown_hypothesis(ws, args.hypothesis_id):
        return refuse(reason)
    if problems := protocol_problems(ws, args.hypothesis_id, args.fields):
        return refuse(first(problems))
    put(ws, "protocols", {**mapping(ws, "protocols"), args.hypothesis_id: args.fields})
    return {"ok": True, "hypothesis_id": args.hypothesis_id}


def protocol_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "set_protocol",
                "Write the protocol of one hypothesis with the fields of its claim type. A "
                "causal claim states the target trial it emulates; an exposure or covariate "
                "measured after the outcome is refused.",
                ProtocolArgs,
                _set,
                mutates=True,
            ),
            SET_PROTOCOL.name,
        )
    ]
