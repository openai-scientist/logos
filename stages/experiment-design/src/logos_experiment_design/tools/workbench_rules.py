"""The hard rules of the workbench tools, declared once: the tool descriptions print them word for
word and the same lists check each call (``logos_engine.harness.tool_rules``).

A rule that needs an earlier one to hold (a known hypothesis, a built design) finds nothing while
the earlier one is broken, so a refusal names the first cause and not its echoes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from logos_engine.harness import Workspace
from logos_engine.harness.tool_rules import ToolRule

from logos_experiment_design.tools.common import unknown_hypothesis
from logos_experiment_design.tools.dag import barred_reason
from logos_experiment_design.workbench import state
from logos_experiment_design.workspace import (
    hypothesis_of,
    mapping,
    shown_levels,
    variables_of,
)

NOT_WORKBENCH = "this run is not a workbench run"
NO_DESIGN = "has no design to change"


@dataclass(frozen=True)
class Call:
    """What a workbench tool is asked to check: the hypothesis and the arguments that name
    something of the table or of its menu."""

    ws: Workspace
    hypothesis_id: str
    family: str = ""
    covariates: tuple[str, ...] = ()
    compared: str = ""
    reference: str = ""


def _known(call: Call) -> bool:
    return state.on(call.ws) and hypothesis_of(call.ws, call.hypothesis_id) is not None


def _designed(call: Call) -> bool:
    return _known(call) and call.hypothesis_id in mapping(call.ws, "programs")


def _workbench(call: Call) -> str | None:
    return None if state.on(call.ws) else NOT_WORKBENCH


def _hypothesis(call: Call) -> str | None:
    return unknown_hypothesis(call.ws, call.hypothesis_id) if state.on(call.ws) else None


def _design(call: Call) -> str | None:
    if not _known(call) or _designed(call):
        return None
    return f"{call.hypothesis_id} {NO_DESIGN}"


def _margin_design(call: Call) -> str | None:
    if not _known(call) or _designed(call):
        return None
    return f"{call.hypothesis_id} has no design, so no effect measure names the units of a margin"


def _on_menu(call: Call) -> str | None:
    if not _known(call):
        return None
    menu = (call.ws.get(state.MENU) or {}).get(call.hypothesis_id) or []
    if call.family in {o["family"] for o in menu}:
        return None
    listed = ", ".join(f"{o['family']} (second path {o['second_path']})" for o in menu)
    hid = call.hypothesis_id
    return f"{call.family} is not on the menu of {hid}; the menu is {listed or 'empty'}"


def _columns(call: Call) -> str | None:
    if not _known(call):
        return None
    known = variables_of(call.ws)
    unknown = [n for n in call.covariates if n not in known]
    return f"{unknown[0]} is not a column of the table" if unknown else None


def _not_ends(call: Call) -> str | None:
    if not _known(call):
        return None
    hypothesis = hypothesis_of(call.ws, call.hypothesis_id) or {}
    ends = [*hypothesis["exposure"], *hypothesis["outcome"]]
    named = [n for n in call.covariates if n in ends]
    return f"{named[0]} is the exposure or the outcome of {call.hypothesis_id}" if named else None


def _not_barred(call: Call) -> str | None:
    if not _known(call):
        return None
    hypothesis = hypothesis_of(call.ws, call.hypothesis_id) or {}
    ends = {*hypothesis["exposure"], *hypothesis["outcome"]}
    for name in call.covariates:
        if name in ends:
            continue  # the rule on the exposure and the outcome names it
        if why := barred_reason(call.ws, call.hypothesis_id, name, hypothesis["outcome"][0]):
            return (
                f"{name} cannot adjust: {why}. A column whose order is open is placed by the "
                "researcher in confirm_timing"
            )
    return None


def _exposure_groups(call: Call) -> tuple[str, list[str]]:
    """The exposure of the built design and its groups as the data names them."""
    exposure = mapping(call.ws, "programs")[call.hypothesis_id]["exposure"][0]
    shown = (shown_levels(call.ws, exposure) or {}).get("levels") or []
    return exposure, [str(x["label"]) for x in shown]


def _has_groups(call: Call) -> str | None:
    if not _designed(call):
        return None
    exposure, groups = _exposure_groups(call)
    return None if groups else f"{exposure} has no groups: a numeric exposure is compared per unit"


def _groups(call: Call) -> str | None:
    if not _designed(call):
        return None
    exposure, groups = _exposure_groups(call)
    if not groups:
        return None
    for name in (call.compared, call.reference):
        if name not in groups:
            return f"{name!r} is not a group of {exposure}; its groups are {groups}"
    return None


def _differ(call: Call) -> str | None:
    if _designed(call) and call.compared == call.reference:
        return "the compared group and the reference must differ"
    return None


def workbench_only(fix: str) -> ToolRule:
    return ToolRule("The run is a workbench run.", _workbench, fix)


KNOWN = ToolRule(
    "The hypothesis is one of the set, named by its id.",
    _hypothesis,
    "take the id from the hypotheses the refusal lists",
)
DESIGNED = ToolRule(
    "The hypothesis has a design that code built.",
    _design,
    "choose a hypothesis that has a design; one without a design stays a gap of the plan",
)
ON_MENU = ToolRule(
    "The family is on the menu of the hypothesis (the object 'family_menu').",
    _on_menu,
    "choose a family from the menu the refusal lists",
)
COLUMNS = ToolRule(
    "Every adjustment column is a column of the table.",
    _columns,
    "take each name from the columns of the table",
)
NOT_ENDS = ToolRule(
    "No adjustment column is the exposure or the outcome of the hypothesis.",
    _not_ends,
    "leave the exposure and the outcome out of the adjustment",
)
NOT_BARRED = ToolRule(
    "No adjustment column is a key, a near copy of the outcome or a column not placed before "
    "the exposure.",
    _not_barred,
    "leave that column out; the researcher places a column whose order is open in confirm_timing",
)
HAS_GROUPS = ToolRule(
    "The exposure has groups; a numeric exposure is compared per unit and has no order to set.",
    _has_groups,
    "leave the comparison of a numeric exposure as code built it",
)
GROUPS = ToolRule(
    "The compared group and the reference are groups of the exposure, spelled as the data "
    "names them.",
    _groups,
    "take both from the groups the refusal lists",
)
DIFFER = ToolRule(
    "The compared group and the reference differ.",
    _differ,
    "name two different groups",
)
MARGIN_DESIGNED = ToolRule(
    "The hypothesis has a design, whose effect measure names the units of the margin.",
    _margin_design,
    "ask the margin of a hypothesis that has a design",
)

_REPAIR = "outside a workbench run the agent repairs the plan with set_program"
FAMILY_RULES = (workbench_only(_REPAIR), KNOWN, ON_MENU)
TRY_RULES = (workbench_only(_REPAIR), KNOWN, COLUMNS, NOT_ENDS, NOT_BARRED)
ADJUSTMENT_RULES = (*TRY_RULES, DESIGNED)
COMPARISON_RULES = (workbench_only(_REPAIR), KNOWN, DESIGNED, HAS_GROUPS, GROUPS, DIFFER)
MARGIN_RULES = (
    workbench_only("outside a workbench run the agent proposes a margin itself"),
    KNOWN,
    MARGIN_DESIGNED,
)


def call_of(ws: Workspace, args: Any) -> Call:
    """The subject of the rules from the arguments of a workbench tool."""
    return Call(
        ws,
        args.hypothesis_id,
        family=getattr(args, "family", ""),
        covariates=tuple(dict.fromkeys(getattr(args, "covariates", ()))),
        compared=getattr(args, "compared", ""),
        reference=getattr(args, "reference", ""),
    )
