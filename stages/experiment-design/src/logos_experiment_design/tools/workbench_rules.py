"""The hard rules of the workbench tools, declared once: the tool descriptions print them word for
word and the same lists check each call (``logos_engine.harness.tool_rules``).

A rule that needs an earlier one to hold (a known hypothesis, a built design) finds nothing while
the earlier one is broken, so a refusal names the first cause and not its echoes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from logos_contract.handoff_decisions import parts_words
from logos_engine.harness import Workspace
from logos_engine.harness.tool_rules import ToolRule

from logos_experiment_design import ledger
from logos_experiment_design.families import takes_number
from logos_experiment_design.programs import ordered_numbers
from logos_experiment_design.tools.common import unknown_hypothesis
from logos_experiment_design.tools.dag import NOT_PLACED, barred_reason, order_is_open
from logos_experiment_design.workbench import state
from logos_experiment_design.workspace import (
    hypothesis_of,
    mapping,
    shown_levels,
    variables_of,
)

#: The form of set_comparison that reads an ordered exposure per step over every level.
PER_STEP = "per_step"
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
    form: str = ""
    column: str = ""
    levels: tuple[str, ...] = ()
    low: float | None = None
    high: float | None = None
    #: The parts of the role of each open column, in words.
    order_reasons: tuple[tuple[str, str], ...] = ()
    #: The role and the reason the agent gave each candidate column: ``(column, role, reason)``.
    roles: tuple[tuple[str, str, str], ...] = ()


def _known(call: Call) -> bool:
    return hypothesis_of(call.ws, call.hypothesis_id) is not None


def _designed(call: Call) -> bool:
    return _known(call) and call.hypothesis_id in mapping(call.ws, "programs")


def _hypothesis(call: Call) -> str | None:
    return unknown_hypothesis(call.ws, call.hypothesis_id)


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
    reasons = dict(call.order_reasons)
    for name in call.covariates:
        if name in ends:
            continue  # the rule on the exposure and the outcome names it
        hid, outcome = call.hypothesis_id, hypothesis["outcome"][0]
        if (
            ledger.barred_by_role(call.ws, hid, name)
            and ledger.mediated_answer(call.ws, hid, name) is None
        ):
            continue  # the researcher's role is put to them once, in the set's own question
        why = barred_reason(call.ws, hid, name, outcome, agent=False)
        if why == NOT_PLACED and ledger.ruled_before(call.ws, name):
            continue  # its order is ruled: the set's own feedback names what keeps it out, if any
        if why == NOT_PLACED and order_is_open(call.ws, hid, name):
            if name in reasons:
                # the parts are recorded as the agent's proposal; they place nothing, so the
                # main program leaves the column out until the researcher confirms its order
                continue
            return (
                f"{name} has no order with the exposure that anyone confirmed: to propose it, "
                f"send order_parts with the key {name!r} and its role in parts (can the exposure "
                "change it, can the outcome change it, can it change the exposure, can it change "
                "the outcome, when it is fixed), each with one sentence. The timing question puts "
                "your parts to the researcher as a proposal, and the main program adjusts for the "
                "column only once they confirm its order"
            )
        if why:
            return f"{name} cannot adjust: {why}"
    return None


def candidates_of(ws: Workspace, hid: str) -> list[str]:
    """Every column that may adjust the design of ``hid``: the dictionary columns but the exposure,
    the outcomes, the keys, the dates, the copies of an end and every column confirmed after the
    exposure. The set of the agent answers for each of them."""
    from logos_experiment_design import adjustment  # noqa: PLC0415

    program = mapping(ws, "programs").get(hid)
    return adjustment.wide_set(ws, {**program, "covariates": []}) if program else []


def _grounds(call: Call) -> str | None:
    if not _designed(call):
        return None
    adjusting = ("confounder", "precision")
    given = {column: (role, why.strip()) for column, role, why in call.roles}
    # a column in the set needs its role and reason; a column left out needs them only when named
    if missing := [
        c for c in dict.fromkeys([*call.covariates, *given]) if c not in given or not given[c][1]
    ]:
        return (
            f"roles has no role and reason for {', '.join(missing)}: give every column in the "
            "set, and every column you name outside it, its role and a one-line reason"
        )
    if clash := [c for c in call.covariates if c in given and given[c][0] not in adjusting]:
        return f"{clash[0]} is in covariates but its role {given[clash[0]][0]} leaves it out"
    if clash := [
        c for c, (role, _) in given.items() if c not in call.covariates and role in adjusting
    ]:
        return f"{clash[0]} has the role {given[clash[0]][0]} but covariates leaves it out"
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
    if not _designed(call) or call.form == PER_STEP:
        return None
    exposure, groups = _exposure_groups(call)
    if not groups:
        return None
    for name in (call.compared, call.reference):
        if name not in groups:
            return f"{name!r} is not a group of {exposure}; its groups are {groups}"
    return None


def _differ(call: Call) -> str | None:
    if _designed(call) and call.form != PER_STEP and call.compared == call.reference:
        return "the compared group and the reference must differ"
    return None


def _steps(call: Call) -> str | None:
    if not _designed(call) or call.form != PER_STEP:
        return None
    program = mapping(call.ws, "programs")[call.hypothesis_id]
    exposure = program["exposure"][0]
    if not ordered_numbers(call.ws, exposure):
        return (
            f"{exposure} is not an ordered scale of numbers with three or more levels, so it has "
            "no trend per step to read"
        )
    if not takes_number(program.get("family")):
        return (
            f"family {program.get('family')} compares groups and cannot read {exposure} per "
            "step; change_family to a family that takes a number first"
        )
    return None


def _population_column(call: Call) -> str | None:
    if not _designed(call) or call.column in variables_of(call.ws):
        return None
    return f"{call.column} is not a column of the table"


def _population_not_ends(call: Call) -> str | None:
    if not _designed(call):
        return None
    hypothesis = hypothesis_of(call.ws, call.hypothesis_id) or {}
    if call.column in hypothesis["outcome"]:
        return (
            f"{call.column} is the outcome of {call.hypothesis_id}: rows chosen by the outcome "
            "decide the result"
        )
    if call.column in hypothesis["exposure"]:
        return f"{call.column} is the exposure: set_comparison sets the groups it compares"
    return None


def _population_kind(call: Call) -> str | None:
    if not _designed(call):
        return None
    bounded = call.low is not None or call.high is not None
    if bool(call.levels) == bounded:
        return "give either the levels kept or a numeric range (min, max), not both and not none"
    if call.low is not None and call.high is not None and call.low > call.high:
        return "the range needs min no larger than max"
    return None


def _population_levels(call: Call) -> str | None:
    if not _designed(call) or not call.levels or call.column not in variables_of(call.ws):
        return None
    column = shown_levels(call.ws, call.column) or {}
    shown = [str(x["label"]) for x in column.get("levels") or []]
    if not shown:
        return f"the levels of {call.column} could not be listed, so none can be kept"
    if unknown := [name for name in call.levels if name not in shown]:
        return f"{unknown[0]!r} is not a level of {call.column}; its levels are {shown}"
    # Keeping every listed level still leaves out the rows with no value and the rows of the rare
    # levels the release merged: that is a population, and often the one the question names.
    others = int((column.get("merged") or {}).get("count") or 0) + int(column.get("n_missing") or 0)
    if set(shown) <= set(call.levels) and not others:
        return (
            f"every row has one of these levels of {call.column}, so they leave no row out: the "
            "table holds only this population already, the plan needs no filter on it and says "
            "that the result speaks for every row"
        )
    return None


def _control(call: Call) -> str | None:
    if not _designed(call) or not call.column:
        return None
    from logos_experiment_design.tools.robustness import control_problems  # noqa: PLC0415

    found = control_problems(call.ws, call.hypothesis_id, {"variable": call.column, "reason": "-"})
    return found[0] if found else None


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
    "No adjustment column is a key, a near copy of the outcome, a copy of the exposure or a "
    "column the exposure could have changed. A column whose order with the exposure nobody "
    "confirmed needs its role in parts in order_parts: a proposal the researcher confirms before "
    "the main program adjusts for it.",
    _not_barred,
    "leave that column out, or give a column whose order is open its parts in order_parts",
)
GROUNDED = ToolRule(
    "Every candidate column, in the set or out, has a role (confounder, precision, "
    "instrument-excluded, mediator-excluded or not-related) and a one-line reason in roles; the "
    "columns in covariates are those with the role confounder or precision.",
    _grounds,
    "give each candidate column the role and the reason the refusal lists",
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
STEPS = ToolRule(
    "The form per_step reads an ordered exposure whose levels are numbers (three or more) as one "
    "step per level over every row, with a family that takes a number; it names no group.",
    _steps,
    "name two groups with the form two_levels",
)
MARGIN_DESIGNED = ToolRule(
    "The hypothesis has a design, whose effect measure names the units of the margin.",
    _margin_design,
    "ask the margin of a hypothesis that has a design",
)

POPULATION_COLUMN = ToolRule(
    "The column is a column of the table.",
    _population_column,
    "take the column from the population the question map names, or from the columns of the table",
)
POPULATION_NOT_ENDS = ToolRule(
    "The column is neither the outcome nor the exposure of the hypothesis.",
    _population_not_ends,
    "choose rows by a column that says who the question is about",
)
POPULATION_KIND = ToolRule(
    "The call gives either the levels kept or a numeric range, with min no larger than max.",
    _population_kind,
    "send levels for a column of groups, or min and max for a numeric column",
)
POPULATION_LEVELS = ToolRule(
    "Every level kept is a level of the column as show_levels lists it (the rows before the "
    "lock), and the levels leave at least one row out (a row of another level, of a merged rare "
    "level or with no value).",
    _population_levels,
    "take the levels from the list the refusal gives, and keep only those the question names",
)

CONTROL = ToolRule(
    "The column can be a negative control: it is no key, no outcome of a hypothesis or near copy "
    "of one, not the exposure, not in the adjustment, not a known cause of the exposure, and the "
    "exposure screen tested it.",
    _control,
    "choose another column, or send none with the reason no column can be one",
)

FAMILY_RULES = (KNOWN, ON_MENU)
TRY_RULES = (KNOWN, COLUMNS, NOT_ENDS, NOT_BARRED)
ADJUSTMENT_RULES = (*TRY_RULES, DESIGNED, GROUNDED)
COMPARISON_RULES = (
    KNOWN,
    DESIGNED,
    HAS_GROUPS,
    STEPS,
    GROUPS,
    DIFFER,
)
POPULATION_RULES = (
    KNOWN,
    DESIGNED,
    POPULATION_COLUMN,
    POPULATION_NOT_ENDS,
    POPULATION_KIND,
    POPULATION_LEVELS,
)
CONTROL_RULES = (KNOWN, DESIGNED, CONTROL)
FORK_RULES = (KNOWN, DESIGNED)
MARGIN_RULES = (KNOWN, MARGIN_DESIGNED)


def call_of(ws: Workspace, args: Any) -> Call:
    """The subject of the rules from the arguments of a workbench tool."""
    return Call(
        ws,
        args.hypothesis_id,
        family=getattr(args, "family", ""),
        covariates=tuple(dict.fromkeys(getattr(args, "covariates", ()))),
        compared=getattr(args, "compared", ""),
        reference=getattr(args, "reference", ""),
        form=getattr(args, "form", ""),
        column=getattr(args, "column", "") or "",
        levels=tuple(dict.fromkeys(getattr(args, "levels", ()))),
        low=getattr(args, "min", None),
        high=getattr(args, "max", None),
        order_reasons=tuple(
            (column, parts_words(parts))
            for column, parts in (getattr(args, "order_parts", None) or {}).items()
        ),
        roles=tuple(
            (column, ground.role, ground.reason)
            for column, ground in (getattr(args, "roles", None) or {}).items()
        ),
    )
