"""investigate, record_finding and propose_amendment: the blind investigation of the confirmation
rows before the unseal (``logos_execution.investigation``). Code runs each check, classifies each
finding and computes an amendment the researcher approves. Each tool states its rules in its
description and checks the same list."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import HarnessTool, Workspace, current_workspace
from logos_engine.harness.tool_rules import ToolRule, describe, observation, violations
from pydantic import BaseModel, Field

from logos_execution import investigation
from logos_execution.tools.common import number_refusal, refuse
from logos_execution.workspace import DataUnavailable, hypothesis_of, limits_of, plan_of, sealed

INVESTIGATE = ActionType(name="execution.investigate", group=ActionGroup.read_compute)
RECORD_FINDING = ActionType(name="execution.record_finding", group=ActionGroup.read_compute)
#: A change of the plan before the unseal is the researcher's call at every preset.
AMEND = ActionType(name="execution.amend", group=ActionGroup.pinned)
ACTIONS = {a.name: a for a in (INVESTIGATE, RECORD_FINDING, AMEND)}

Check = Literal[
    "marginals", "balance", "positivity", "sparsity", "missing_by", "reliability", "collinearity"
]


@dataclass(frozen=True)
class _Call:
    """What a rule reads: the run, its workspace and the arguments of the call."""

    ctx: RunContext
    ws: Workspace
    args: Any


def _open(call: _Call) -> str | None:
    if call.ws.get("blind_end"):
        return "the run ended before the unseal, so there is nothing to investigate"
    if not sealed(call.ws):
        return "the investigation is before the unseal; after it, explore instead"
    if investigation.closed(call.ws):
        return "the investigation is closed; call request_unseal"
    return None


def _hypothesis(call: _Call) -> str | None:
    if hypothesis_of(plan_of(call.ws), call.args.hypothesis_id) is None:
        return f"{call.args.hypothesis_id} is not a hypothesis of the plan"
    return None


OPEN = ToolRule(
    "The run is sealed and the investigation is open.",
    _open,
    "after the unseal explore instead; once the investigation is closed call request_unseal",
)
HYPOTHESIS = ToolRule(
    "The hypothesis is one of the plan.", _hypothesis, "name a hypothesis id of the plan"
)


# -- investigate -----------------------------------------------------------------------------


class InvestigateArgs(BaseModel):
    hypothesis_id: str
    check: Check = Field(
        description="marginals: the distribution, units and range of each column, the outcome "
        "pooled over every arm; balance: standardised differences of the covariates between the "
        "exposure arms; positivity: whether every arm occurs across each covariate; sparsity: "
        "levels with few rows; missing_by: empty cells by exposure arm and by covariate; "
        "reliability: Cronbach's alpha of a scale of several items; collinearity: how much the "
        "exposure and the covariates explain one another."
    )
    columns: list[str] | None = Field(
        None,
        description="The columns to read; by default those of the hypothesis's main program. "
        "For balance, positivity and collinearity they replace the covariates.",
    )
    items: list[str] | None = Field(
        None, description="The items of a scale, for reliability only; at least two."
    )


def _items(call: _Call) -> str | None:
    if call.args.check == "reliability" and len(call.args.items or []) < 2:
        return "reliability needs the items of a scale, at least two"
    return None


def _budget(call: _Call) -> str | None:
    allowed = limits_of(call.ws).investigation_max_checks
    if len(investigation.report(call.ws)["checks"]) >= allowed:
        return (
            f"the {allowed} checks the settings allow are spent; record the findings of the "
            "checks that ran, then call request_unseal"
        )
    return None


BUDGET = ToolRule(
    "The checks the settings allow (investigation_max_checks) are not spent; once they are, no "
    "new check runs, and the findings of the checks that ran are still recorded until "
    "request_unseal.",
    _budget,
    "record the findings of the checks that ran, then call request_unseal",
)
INVESTIGATE_RULES = (
    OPEN,
    HYPOTHESIS,
    ToolRule(
        "reliability names the items of a scale, at least two.",
        _items,
        "give the items of the scale",
    ),
    BUDGET,
)


def _investigate(ctx: RunContext, args: InvestigateArgs) -> dict[str, Any]:
    ws = current_workspace()
    if found := violations(INVESTIGATE_RULES, _Call(ctx, ws, args)):
        return observation(found)
    try:
        entry = investigation.run_check(
            ctx, ws, args.hypothesis_id, args.check, args.columns, args.items
        )
    except DataUnavailable as error:
        return refuse(str(error))
    plan = plan_of(ws)
    return {
        **entry,
        "conditions": investigation.conditions(plan, args.hypothesis_id),
        "rungs": investigation.rungs(plan),
    }


# -- record_finding --------------------------------------------------------------------------


class FindingArgs(BaseModel):
    hypothesis_id: str
    check_id: str = Field(description="The id of the check whose answer shows it, such as C1.")
    refers_to: str = Field(
        description="The condition of the hypothesis or the rung of the if-then tree it bears on, "
        "by the id an investigate answer lists (such as positivity or rung:sparse_level)."
    )
    observation: str = Field(
        description="What the check shows, in plain words. It may hold no number except in a "
        "plan identifier such as H1; the numbers are in the check."
    )


def _check_id(call: _Call) -> str | None:
    checks = {c["id"]: c["hypothesis_id"] for c in investigation.report(call.ws)["checks"]}
    owner = checks.get(call.args.check_id)
    if owner is None:
        return f"{call.args.check_id} is not a check of this investigation; run investigate"
    if owner != call.args.hypothesis_id:
        return (
            f"{call.args.check_id} is a check of {owner}, not of {call.args.hypothesis_id}; "
            f"run investigate for {call.args.hypothesis_id}"
        )
    return None


def _refers_to(call: _Call) -> str | None:
    plan, hid = plan_of(call.ws), call.args.hypothesis_id
    if hypothesis_of(plan, hid) is None:
        return None  # the hypothesis rule reports it
    known = {**investigation.conditions(plan, hid), **investigation.rungs(plan)}
    if call.args.refers_to not in known:
        return (
            f"{call.args.refers_to} is neither a condition of {hid} nor a rung of the plan; the "
            "ids are " + ", ".join(sorted(known))
        )
    return None


def _said(call: _Call) -> str | None:
    if not call.args.observation.strip():
        return "say what the check shows"
    return number_refusal(call.ws, call.args.observation)


FINDING_RULES = (
    OPEN,
    HYPOTHESIS,
    ToolRule(
        "The check id is a check this investigation ran for the same hypothesis.",
        _check_id,
        "run investigate for the hypothesis",
    ),
    ToolRule(
        "refers_to is a condition of the hypothesis or a rung of the plan, by an id the "
        "investigate answer lists.",
        _refers_to,
        "name one of the listed ids",
    ),
    ToolRule(
        "The observation says what the check shows and holds no number except in a plan "
        "identifier such as H1.",
        _said,
        "describe it in words; the numbers are in the check",
    ),
)


def _record(ctx: RunContext, args: FindingArgs) -> dict[str, Any]:
    ws = current_workspace()
    if found := violations(FINDING_RULES, _Call(ctx, ws, args)):
        return observation(found)
    entry = investigation.record(
        ws, args.hypothesis_id, args.check_id, args.refers_to, args.observation.strip()
    )
    return {"ok": True, **entry}


# -- propose_amendment -----------------------------------------------------------------------


class AmendArgs(BaseModel):
    finding_id: str = Field(description="The finding the change answers, such as F1.")
    change: Literal["drop_covariate", "trim_to_overlap"] = Field(
        description="drop_covariate: take the covariate out of the main program's adjustment; "
        "trim_to_overlap: keep the rows where the numeric covariate lies inside the range every "
        "exposure arm covers (code finds the range)."
    )
    column: str = Field(description="The covariate of the hypothesis's main program it changes.")
    reason: str = Field(
        description="Why, in plain words. It may hold no number except in a plan identifier such "
        "as H1."
    )


def _finding(call: _Call) -> dict[str, Any] | None:
    return next(
        (f for f in investigation.report(call.ws)["findings"] if f["id"] == call.args.finding_id),
        None,
    )


def _limitation(call: _Call) -> str | None:
    finding = _finding(call)
    if finding is None:
        return f"{call.args.finding_id} is not a finding of this investigation"
    if finding["class"] != investigation.LIMITATION:
        return f"{call.args.finding_id} is {finding['class']}; only a limitation is amended"
    return None


def _once(call: _Call) -> str | None:
    finding = _finding(call)
    if finding is not None and investigation.amended(call.ws, finding["hypothesis_id"]):
        return f"{finding['hypothesis_id']} is amended already; its amended result is final"
    return None


def _applies(call: _Call) -> str | None:
    finding = _finding(call)
    if finding is None:
        return None  # the finding rule reports it
    try:
        investigation.amended_program(
            call.ctx, call.ws, finding["hypothesis_id"], call.args.change, call.args.column
        )
    except (ValueError, DataUnavailable) as error:
        return str(error)
    return None


def _reason(call: _Call) -> str | None:
    if not call.args.reason.strip():
        return "say why the plan changes"
    return number_refusal(call.ws, call.args.reason)


AMEND_RULES = (
    OPEN,
    ToolRule(
        "The finding is a limitation of this investigation.",
        _limitation,
        "amend a finding that record_finding classified as a limitation",
    ),
    ToolRule("A hypothesis is amended once.", _once, "keep the finding as a limitation"),
    ToolRule(
        "The change applies to a covariate of the hypothesis's main program; trim_to_overlap "
        "needs a numeric covariate and an exposure with arms that overlap.",
        _applies,
        "name a covariate the change fits",
    ),
    ToolRule(
        "The reason says why and holds no number except in a plan identifier such as H1.",
        _reason,
        "describe it in words",
    ),
)


def _amend(ctx: RunContext, args: AmendArgs) -> dict[str, Any]:
    ws = current_workspace()
    call = _Call(ctx, ws, args)
    if found := violations(AMEND_RULES, call):
        return observation(found)
    finding = _finding(call)
    assert finding is not None
    program = investigation.amended_program(
        ctx, ws, finding["hypothesis_id"], args.change, args.column
    )
    done = investigation.amend(
        ctx, ws, args.finding_id, program, args.change, args.column, args.reason.strip()
    )
    return {"ok": True, **done}


def investigation_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "investigate",
                describe(
                    "Before the unseal, run one blind check on the confirmation rows for a "
                    "hypothesis. A check reads an outcome only alone or through its empty cells, "
                    "never with the exposure or a covariate. The answer lists the conditions of "
                    "the hypothesis and the rungs of the plan's if-then tree that a finding may "
                    "name.",
                    INVESTIGATE_RULES,
                    ['{"hypothesis_id": "H1", "check": "positivity"}'],
                ),
                InvestigateArgs,
                _investigate,
                memo=False,
                mutates=True,
            ),
            INVESTIGATE.name,
        ),
        HarnessTool(
            Tool(
                "record_finding",
                describe(
                    "Record what a blind check shows. It names the check and one condition or "
                    "rung; code classifies it: within_plan for a registered rung, else "
                    "limitation.",
                    FINDING_RULES,
                    [
                        '{"hypothesis_id": "H1", "check_id": "C1", "refers_to": "positivity", '
                        '"observation": "The arms barely overlap in age."}'
                    ],
                ),
                FindingArgs,
                _record,
                mutates=True,
            ),
            RECORD_FINDING.name,
        ),
        HarnessTool(
            Tool(
                "propose_amendment",
                describe(
                    "Propose a change of a main program that answers a limitation found before "
                    "the unseal: drop a covariate, or trim to the overlap of the arms in a "
                    "numeric covariate. The researcher approves it; code computes the amended "
                    "analysis and seals it beside the locked result, which is never overwritten. "
                    "After the unseal the amended result leads and the locked one is a sensitivity "
                    "analysis.",
                    AMEND_RULES,
                    [
                        '{"finding_id": "F1", "change": "trim_to_overlap", "column": "age", '
                        '"reason": "The arms barely overlap in age."}'
                    ],
                ),
                AmendArgs,
                _amend,
                mutates=True,
            ),
            AMEND.name,
        ),
    ]
