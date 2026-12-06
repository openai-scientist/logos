"""change_family: change the family of one hypothesis before the lock."""

from __future__ import annotations

from typing import Any, Literal

from logos_contract.actions import ActionGroup, ActionType
from logos_contract.handoff_decisions import (
    ADJUSTMENT_SET,
    EXPOSURE_FORM,
    FAMILY,
    RoleParts,
    parts_words,
)
from logos_engine import AskOption, Tool
from logos_engine.answering import under_answer
from logos_engine.context import OTHER_OPTION, RunContext
from logos_engine.harness import Actor, Ask, HarnessTool, QuestionRefused, current_workspace
from logos_engine.harness.contract import current_unit
from logos_engine.harness.tool_rules import accepted, describe, observation, violations
from pydantic import BaseModel, Field

from logos_experiment_design import ledger, timing
from logos_experiment_design.programs import ORDERS, agent_order_scores, ordered_numbers
from logos_experiment_design.tools import mediated
from logos_experiment_design.tools.common import ask_researcher, refuse
from logos_experiment_design.tools.dag import barred_reason, order_is_open
from logos_experiment_design.tools.estimands import PER_UNIT
from logos_experiment_design.tools.workbench_rules import (
    ADJUSTMENT_RULES,
    COMPARISON_RULES,
    FAMILY_RULES,
    PER_STEP,
    TRY_RULES,
    call_of,
)
from logos_experiment_design.workbench import build, choices, outlook, state
from logos_experiment_design.workspace import hypothesis_of, mapping

CHANGE_FAMILY = ActionType(
    name="experiment_design.change_family", group=ActionGroup.object_drafting
)
TRY_ADJUSTMENT = ActionType(name="experiment_design.try_adjustment", group=ActionGroup.read_compute)
SET_COMPARISON = ActionType(
    name="experiment_design.set_comparison", group=ActionGroup.object_drafting
)
SET_ADJUSTMENT = ActionType(
    name="experiment_design.set_adjustment", group=ActionGroup.object_drafting
)


class FamilyArgs(BaseModel):
    hypothesis_id: str
    family: str = Field(
        description="A family of the menu of this hypothesis (the object 'family_menu' lists each "
        "with its effect measure and its second path)."
    )
    reason: str = Field(
        "",
        description="Why this family fits this outcome, exposure and question, in the run "
        "language, as the researcher reads it in the plan.",
    )
    against: list[str] | None = Field(
        None,
        description="Only for a family of an event on an outcome of more than two labels: the "
        "labels the event is compared with when the hypothesis compares it with some of them only "
        "('A rather than B' compares A with B); rows of any other label are left out of the "
        "comparison and the plan says so. An empty list compares it with all the other labels "
        "together; left out, the current comparison stays.",
    )


def _against_problem(ws: Any, hid: str, against: list[str]) -> str | None:
    """Why ``against`` cannot be the comparison of the event of ``hid``, or None."""
    labels = (ws.get(state.EVENT_OPTIONS) or {}).get(hid) or []
    event = (ws.get(state.EVENTS) or {}).get(hid)
    others = [x for x in labels if x != event]
    if event is None or len(labels) <= 2:
        return f"{hid}: the outcome has no event read against several labels; leave against out"
    if not set(against) <= set(others):
        return f"{hid}: against names other outcome labels than the event: {', '.join(others)}"
    return None


def _change(ctx: RunContext, args: FamilyArgs) -> dict[str, Any]:
    ws = current_workspace()
    if found := violations(FAMILY_RULES, call_of(ws, args)):
        return observation(found)
    hid = args.hypothesis_id
    if args.against is not None and (why := _against_problem(ws, hid, args.against)):
        return refuse(why)
    menu = (ws.get(state.MENU) or {}).get(hid) or []
    hypothesis = hypothesis_of(ws, hid)
    assert hypothesis is not None
    # the columns the researcher placed before the exposure stay in the adjustment
    kept = tuple((mapping(ws, "programs").get(hid) or {}).get("covariates") or [])
    held = dict(ws.get(state.KEY) or {})
    who = {**ledger.decider(ws, FAMILY, hid), "reason": args.reason.strip()}
    ws.put(
        state.KEY,
        {
            **held,
            "families": {**held.get("families", {}), hid: args.family},
            "chosen_by": {**held.get("chosen_by", {}), hid: who},
        },
        Actor.code,
    )
    ledger.settle_objection(ws, FAMILY, hid)
    if args.against is not None:
        held_against = {k: v for k, v in (ws.get(state.AGAINST) or {}).items() if k != hid}
        others = set((ws.get(state.EVENT_OPTIONS) or {}).get(hid) or []) - {
            (ws.get(state.EVENTS) or {}).get(hid)
        }
        if args.against and set(args.against) < others:
            held_against[hid] = list(dict.fromkeys(args.against))
        ws.put(state.AGAINST, held_against, Actor.code)
    build.clear(ws, hid)
    build.build_hypothesis(ctx, ws, hypothesis, args.family, kept)
    answer = (ws.get(state.FIRST_ANSWERS) or {}).get(hid)
    chosen = next(o for o in menu if o["family"] == args.family)
    return accepted(
        hypothesis_id=hid,
        family=args.family,
        second_path=chosen["second_path"],
        first_answer=answer,
        gaps=_gaps(ws, hid),
    )


def _gaps(ws: Any, hid: str) -> list[str]:
    return [
        g["text"]
        for g in state.gaps_of(ws)
        if g["field"] == hid or g["field"].startswith(f"{hid}.")
    ]


ORDER_PARTS_HELP = (
    "Optional, for a column in covariates whose order with the exposure nobody confirmed (the "
    "researcher answered unknown, or was not asked): the column name and its role in parts, each "
    "with one "
    "sentence from how the column is made or when it is recorded, and the ref it is known from or "
    "none when you assume it: can the exposure change it, can the outcome change it, can it "
    "change the exposure, can it change the outcome, and when is it fixed relative to the "
    "exposure. The parts are your reason for the column's order, shown to the researcher as a "
    "proposal; they record no role. cannot_tell is a valid answer. A column the researcher said "
    "the exposure could have changed is refused whatever the parts say."
)


def order_reasons(given: dict[str, RoleParts]) -> dict[str, str]:
    """The parts of each column in words: the agent's reason for its order."""
    return {column: parts_words(parts) for column, parts in given.items()}


class TryArgs(BaseModel):
    hypothesis_id: str
    covariates: list[str] = Field(
        description="The columns the tried design adjusts for, and no other: any columns of the "
        "table that are not a key, not a near copy of the outcome and placed before the exposure. "
        "An empty list tries the design with no adjustment."
    )
    order_parts: dict[str, RoleParts] = Field(
        default_factory=dict,
        description=ORDER_PARTS_HELP,
    )


class ColumnGround(BaseModel):
    """The role of one candidate column in the main set and the reason for it."""

    role: Literal[
        "confounder", "precision", "instrument-excluded", "mediator-excluded", "not-related"
    ] = Field(
        description="confounder or precision: the column is in covariates. instrument-excluded "
        "(it moves the exposure and reaches the outcome only through it), mediator-excluded (the "
        "exposure may change it) or not-related: the column is not in covariates."
    )
    reason: str = Field(
        min_length=10,
        description="One line from how the column is made or when it is recorded, never from the "
        "size of an estimate.",
    )


class SetArgs(BaseModel):
    hypothesis_id: str
    covariates: list[str] = Field(
        description="The columns the plan adjusts for, and no other. An empty list adjusts for "
        "nothing."
    )
    roles: dict[str, ColumnGround] = Field(
        default_factory=dict,
        description="Every candidate column of the table, in the set or out of it, with its role "
        "and a one-line reason: a column missing here, or without a reason, refuses the call. A "
        "column with the role confounder or precision is in covariates; any other role leaves it "
        "out. A column the researcher confirmed after the exposure is no candidate.",
    )
    reason: str = Field(
        min_length=20,
        description="Why this set, in one plain sentence the researcher reads in the plan: for "
        "example which column made the model fail to compute, or why a column is a step on the "
        "way and not a common cause. Never a reason about the size of the estimate.",
    )
    order_parts: dict[str, RoleParts] = Field(
        default_factory=dict,
        description=ORDER_PARTS_HELP,
    )


def placed_before_left_out(ws: Any, hid: str, columns: list[str]) -> list[str]:
    """The columns the researcher placed before the exposure of ``hid`` in the timing question
    that ``columns`` leaves out: a fact code checks beside the agent's reason for the set. The word
    is the researcher's order in force (``timing.words_of``), for the columns the question asked."""
    asked = set((ws.get(timing.KEY) or {}).get("asked") or [])
    words = timing.words_of(ws, hid)
    return sorted(
        c for c, word in words.items() if c in asked and word == timing.BEFORE and c not in columns
    )


def _against_timing(left: list[str]) -> str:
    return (
        f"Checked by code against the timing answers: the researcher placed {', '.join(left)} "
        "before the exposure, and this set leaves "
        f"{'it' if len(left) == 1 else 'them'} out."
    )


def describe_adjustment(args: SetArgs) -> str:
    """The call as the researcher approves it: the set, the agent's reason, and what code checked
    of it against the researcher's own timing answers."""
    columns = list(dict.fromkeys(args.covariates))
    said = (
        f"{args.hypothesis_id}: adjust for {', '.join(columns) or 'no column'}. "
        f"The agent's reason: {args.reason.strip()}"
    )
    ws = current_workspace()
    for column, ground in args.roles.items():
        said += (
            f" {column} is {ledger.role_words(ws, args.hypothesis_id, column, ground.role)}: "
            f"{ground.reason.strip()}"
        )
    given = order_reasons(args.order_parts)
    for column, why in _open_reasons(ws, args.hypothesis_id, columns, given).items():
        said += f" {column} rests on the agent's reason for its order, not confirmed: {why}"
    left = placed_before_left_out(ws, args.hypothesis_id, columns)
    return f"{said} {_against_timing(left)}" if left else said


def _open_reasons(ws: Any, hid: str, columns: list[str], given: dict[str, str]) -> dict[str, str]:
    """The reasons for the columns of ``columns`` whose order nobody confirmed."""
    return {c: given[c].strip() for c in columns if c in given and order_is_open(ws, hid, c)}


#: The options of the question on a common cause of the researcher that a set leaves out.
ADJUST, LEAVE_OUT = "adjust", "leave_out"


def _owed_ask(columns: list[str]) -> Ask:
    names = ", ".join(columns)
    why = (
        f"You named {names} a common cause of the exposure and the outcome and placed it before "
        "the exposure: leaving it out is your decision, with your reason."
    )
    return Ask(
        header="Adjustment",
        text=f"The agent's set leaves out {names}. Should the plan adjust for it?",
        options=(
            AskOption(
                id=ADJUST,
                label=f"Adjust for {names}",
                description="recommended: you named it a common cause recorded before",
            ),
            AskOption(
                id=LEAVE_OUT,
                label="Leave it out: choose Other and type why",
                description="your typed reason is what leaves it out; the plan states it as yours",
            ),
        ),
        recommended=ADJUST,
        why=why,
    )


def _owed(ctx: RunContext, hid: str, owed: list[str]) -> tuple[str | None, str]:
    """The researcher's decision on the common causes of theirs placed before the exposure that
    the set of ``hid`` leaves out: ``ADJUST``, their reason to leave them out, or None when they
    gave neither (nobody answered, or no reason), with the answer it rests on. The reason is the
    text they typed, as typed: only "other" carries text."""
    try:
        said = ask_researcher(ctx, f"owed:{hid}:{','.join(owed)}", lambda _: _owed_ask(owed))
    except QuestionRefused:
        return None, ""
    if said.by != "researcher":
        return None, ""
    ref = said.ref(f"owed:{hid}")
    if said.option_id == ADJUST:
        return ADJUST, ref
    typed = (said.text.strip() or None) if said.option_id in (LEAVE_OUT, OTHER_OPTION.id) else None
    return typed, ref


#: The name of the comparison design that holds the agent's set when the main set is the one the
#: researcher approved at an earlier lock.
AGENT_SET_FORK = "agent_adjustment"


def _beside_approved(
    ctx: RunContext, ws: Any, hid: str, columns: list[str], who: dict[str, Any], reason: str
) -> dict[str, Any] | None:
    """S4: the main set the researcher approved at an earlier lock is replaced only when they ask
    for another (their gate approval or their objection at the lock question). The agent's own
    set is then a comparison design with the agent's reason; None when the call goes on as a
    choice of the main set."""
    approved = ledger.approved_set(ws, hid)
    if who["by"] == "researcher" or approved is None or sorted(approved) == sorted(columns):
        return None
    change = f"adjusts for {', '.join(columns) or 'no column'} instead of the approved set"
    held = choices.fork_choices(ws, hid)
    overrides = {"covariates": columns}
    row = choices.fork_row(ws, hid, 1, overrides)
    if why := choices.fork_problem(ws, hid, AGENT_SET_FORK, row):
        return refuse(why)
    held[AGENT_SET_FORK] = {"change": change, "reason": reason.strip(), "overrides": overrides}
    ws.put(state.FORKS, {**(ws.get(state.FORKS) or {}), hid: held}, Actor.code)
    choices.apply_robustness(ws, hid)
    build.refresh_cohort_diagnosis(ctx, ws, hid)
    return accepted(
        hypothesis_id=hid,
        covariates=(mapping(ws, "programs").get(hid) or {}).get("covariates"),
        fork=AGENT_SET_FORK,
        note="the main set stays the one the researcher approved at the lock of an earlier run; "
        "your set is a comparison design beside it, with your reason, and the lock question "
        "lists it. The researcher replaces the main set by objecting to it at the lock",
    )


def _set(ctx: RunContext, args: SetArgs) -> dict[str, Any]:
    ws = current_workspace()
    hid, columns = args.hypothesis_id, list(dict.fromkeys(args.covariates))
    if found := violations(ADJUSTMENT_RULES, call_of(ws, args)):
        return observation(found)
    family = mapping(ws, "programs")[hid]["family"]
    if reason := build.adjustment_problem(ws, hid, family, columns):
        return refuse(reason)
    who = ledger.decider(ws, ADJUSTMENT_SET, hid)
    dropped = ledger.left_out_by_researcher(ws, hid)
    if owed := [c for c in ledger.owed_columns(ws, hid) if c not in columns and c not in dropped]:
        # S4: a common cause the researcher placed before the exposure leaves the set only by
        # their decision, with their reason
        decided, ref = _owed(ctx, hid, owed)
        if decided is None:
            return refuse(
                f"the set leaves out {', '.join(owed)}, which the researcher named a common cause "
                "recorded before the exposure, and they did not leave it out with a reason: "
                "include it"
            )
        if decided == ADJUST:
            columns += owed
        else:
            # their leaving out is a record of its own on each column: the set stays the agent's
            with under_answer(ref):
                for column in owed:
                    ledger.leave_out(ws, hid, column, decided)
    # a column said to be a step between the exposure and the outcome stays in the set only by the
    # researcher's answer, asked once; one they removed never returns
    columns, refusal = mediated.settle(ctx, ws, hid, columns)
    if refusal:
        return refuse(refusal)
    if (kept := _beside_approved(ctx, ws, hid, columns, who, args.reason)) is not None:
        return kept
    if reason := build.adjustment_problem(ws, hid, family, columns):
        return refuse(reason)
    hypothesis = hypothesis_of(ws, hid)
    assert hypothesis is not None
    stated = _open_reasons(ws, hid, columns, order_reasons(args.order_parts))
    if sources := [
        f"{column}: {why}"
        for column in stated
        for why in ledger.source_problems(ws, hypothesis, column, args.order_parts[column])
    ]:
        return refuse("; ".join(sources))
    # a column nobody ordered enters on the agent's own reason for it: its parts when it gave
    # them, else the reason of its role. The order is a premise the plan states, never confirmed
    open_columns = {
        c: stated.get(c) or args.roles[c].reason.strip()
        for c in columns
        if order_is_open(ws, hid, c) and (c in stated or c in args.roles)
    }
    orders = {
        c: r
        for c, r in open_columns.items()
        if c not in args.order_parts or args.order_parts[c].fixed.answer != "after"
    }
    if why := ledger.order_refusal(ws, orders):
        return refuse(
            f"{why}: the order in force stays, so the set cannot rest on your reason; leave the "
            "column out, or let the researcher place it"
        )
    for column, reason in orders.items():
        # the order the set rests on is a premise of the plan, with the agent's reason
        ledger.agent_order(ws, column, reason)
    choices = dict(ws.get(state.ADJUSTMENT) or {})
    # the unit of work that chose it: a repair pass is shown at the lock
    unit = {"unit": u} if (u := current_unit.get()) else {}
    ws.put(
        state.ADJUSTMENT,
        {
            **choices,
            hid: {
                "covariates": columns,
                "reason": args.reason.strip(),
                "roles": {
                    c: {"role": g.role, "reason": g.reason.strip()} for c, g in args.roles.items()
                },
                **who,
                **unit,
            },
        },
        Actor.code,
    )
    ledger.settle_objection(ws, ADJUSTMENT_SET, hid)
    build.clear(ws, hid)
    build.build_hypothesis(ctx, ws, hypothesis, family)
    program = mapping(ws, "programs").get(hid) or {}
    left = placed_before_left_out(ws, hid, columns)
    # a recorded common cause the set leaves out is the chooser's decision, with the reason given
    # for the column, and the plan states it as a limit
    causes = ledger.left_out_causes(ws, hid, program.get("covariates") or [])
    ledger.record_left_out(ws, hid, program.get("covariates") or [], who["by"])
    outcome = (hypothesis.get("outcome") or [""])[0]
    kept_out = {
        c: why
        for c in columns
        if c not in (program.get("covariates") or [])
        and (why := barred_reason(ws, hid, c, outcome)) is not None
    }
    return accepted(
        hypothesis_id=hid,
        covariates=program.get("covariates"),
        **({"not_in_main_program": kept_out} if kept_out else {}),
        first_answer=(ws.get(state.FIRST_ANSWERS) or {}).get(hid),
        gaps=_gaps(ws, hid),
        note="the plan now adjusts for exactly these columns; a rival whose column is left "
        "out stays open and the claim says so",
        **({"against_timing": _against_timing(left)} if left else {}),
        **({"common_cause_left_out": _left_out_words(causes)} if causes else {}),
        **({"outlook": seen["lines"]} if (seen := outlook.outlook(ws, hid)) else {}),
    )


def _left_out_words(causes: dict[str, str]) -> str:
    """What the plan holds of the recorded common causes the set leaves out."""
    return (
        f"{', '.join(causes)} {'is' if len(causes) == 1 else 'are'} recorded as a common cause and "
        "the set leaves it out: your reason for the column is kept as the decision, and the plan "
        "states the cause as an open limit. To adjust for it, call set_adjustment again with it "
        "in covariates."
    )


class ComparisonArgs(BaseModel):
    hypothesis_id: str
    form: Literal["two_levels", "per_step"] = Field(
        "two_levels",
        description="two_levels: compare two groups of the exposure, on the rows of those two "
        "groups. per_step: for an ordered exposure whose levels are numbers (a 1-5 scale), one "
        "step of the scale over every level and every row (a trend); it names no group.",
    )
    compared: str = Field(
        "",
        description="With two_levels: the group of the exposure the hypothesis is about, as the "
        "data names it.",
    )
    reference: str = Field(
        "", description="With two_levels: the group it is compared with, as the data names it."
    )
    order: list[str] = Field(
        default_factory=list,
        description="With per_step on an ordered exposure of words whose card gives no order: its "
        "levels from lowest to highest, every level once, as the data names them; the code "
        "scores them 1, 2, 3 and the plan shows the order and your reason for the researcher to "
        "edit by id at the Lock. Leave empty when the levels are numbers or the card has an order.",
    )
    reason: str = Field(
        min_length=10,
        description="Why this form and order, read from the hypothesis: for example 'the "
        "hypothesis is about having home support, so Yes is compared with No', or 'the question "
        "asks whether more of it goes with more of the outcome, so one step over every level'.",
    )


def _compare(ctx: RunContext, args: ComparisonArgs) -> dict[str, Any]:
    ws = current_workspace()
    hid = args.hypothesis_id
    if found := violations(COMPARISON_RULES, call_of(ws, args)):
        return observation(found)
    per_step = args.form == PER_STEP
    contrast = PER_UNIT if per_step else [args.reference, args.compared]
    choices = dict(ws.get(state.COMPARISON) or {})
    who = ledger.decider(ws, EXPOSURE_FORM, hid)
    exposure = (mapping(ws, "programs").get(hid) or {}).get("exposure") or [""]
    if per_step and args.order and not ordered_numbers(ws, exposure[0]):
        scored = agent_order_scores(ws, exposure[0], args.order)
        assert isinstance(scored, dict)  # the STEPS rule refused any other
        ws.put(
            ORDERS,
            {
                **(ws.get(ORDERS) or {}),
                exposure[0]: {
                    "labels": [{"label": k, "value": v} for k, v in scored.items()],
                    "reason": args.reason.strip(),
                    **who,
                },
            },
            Actor.code,
        )
    ws.put(
        state.COMPARISON,
        {**choices, hid: {"contrast": contrast, "reason": args.reason.strip(), **who}},
        Actor.code,
    )
    ledger.settle_objection(ws, EXPOSURE_FORM, hid)
    hypothesis = hypothesis_of(ws, hid)
    assert hypothesis is not None
    build.rebuild(ctx, ws, hypothesis)
    rebuilt = mapping(ws, "programs").get(hid) or {}
    return accepted(
        hypothesis_id=hid,
        compares="one step over every level"
        if per_step
        else f"{args.compared} with {args.reference}",
        reference_level=rebuilt.get("reference_level"),
        first_answer=(ws.get(state.FIRST_ANSWERS) or {}).get(hid),
        note="a positive estimate now means the outcome is higher per step of the scale"
        if per_step
        else "a positive estimate now means the compared group is higher; a reply of the "
        "researcher to ask_comparison overrides this order",
        **({"outlook": seen["lines"]} if (seen := outlook.outlook(ws, hid)) else {}),
    )


def _try(ctx: RunContext, args: TryArgs) -> dict[str, Any]:
    ws = current_workspace()
    hid = args.hypothesis_id
    if broken := violations(TRY_RULES, call_of(ws, args)):
        return observation(broken)
    found = build.try_adjustment(ctx, ws, hid, list(dict.fromkeys(args.covariates)), "agent")
    if "error" in found:  # the design did not compute: no rule was broken
        return refuse(found["error"])
    return accepted(
        hypothesis_id=hid,
        tried=found,
        plan={
            "covariates": (mapping(ws, "programs").get(hid) or {}).get("covariates"),
            "first_answer": (ws.get(state.FIRST_ANSWERS) or {}).get(hid),
        },
        note="exploration rows only; the plan is unchanged and the entry travels with it",
        **({"outlook": seen["lines"]} if (seen := outlook.outlook(ws, hid)) else {}),
    )


def family_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "set_comparison",
                describe(
                    "Say, before the lock, which group of a categorical "
                    "exposure the hypothesis is about and which group it is compared with. Read "
                    "it from the hypothesis's words, not from the data. Code builds the design "
                    "again, so the predicted sign is tested in the order the hypothesis means. "
                    "For an ordered exposure whose levels are numbers, it also sets the form: "
                    "per_step (one step of the scale over every level and every row, the code "
                    "default) or two_levels (only the rows of the two groups, so the result says "
                    "one group against the other and the other rows leave the test). A reply of "
                    "the researcher to ask_comparison comes first.",
                    COMPARISON_RULES,
                ),
                ComparisonArgs,
                _compare,
                memo=False,
                mutates=True,
            ),
            SET_COMPARISON.name,
        ),
        HarnessTool(
            Tool(
                "set_adjustment",
                describe(
                    "Set, before the lock, the columns the plan of one "
                    "hypothesis adjusts for, with your reason. The adjustment is a judgment about "
                    "what causes both the exposure and the outcome, and it is yours: code's first "
                    "set holds only the columns someone placed in time, which can be none. Use "
                    "it to put a common cause in, to take out a column that is on the path or a "
                    "result of both, or when the design does not compute (the gap names the "
                    "columns that, left out, let it compute). Code rebuilds the design and the "
                    "first answer and writes your reason in the plan. A rival whose column you "
                    "leave out stays open in the claim. Choose by what the columns are, never "
                    "by the size of an estimate.",
                    ADJUSTMENT_RULES,
                ),
                SetArgs,
                _set,
                memo=False,
                mutates=True,
            ),
            SET_ADJUSTMENT.name,
            describe=describe_adjustment,
        ),
        HarnessTool(
            Tool(
                "try_adjustment",
                describe(
                    "Try, before the lock, the design of one hypothesis "
                    "with another set of adjustment columns, on the exploration rows only. Code "
                    "returns the estimate and its interval beside the first answer of the plan, "
                    "with no p-value. The plan does not change; every design you try is listed "
                    "in the plan, so the researcher sees what was looked at before the lock.",
                    TRY_RULES,
                ),
                TryArgs,
                _try,
                memo=False,
                mutates=True,
            ),
            TRY_ADJUSTMENT.name,
        ),
        HarnessTool(
            Tool(
                "change_family",
                describe(
                    "Change the family of one hypothesis to another family of its menu, before "
                    "the lock. Code rebuilds the estimand, protocol, "
                    "diagram, program and the first answer on the exploration rows for that "
                    "hypothesis and returns them with the state of the second path.",
                    FAMILY_RULES,
                ),
                FamilyArgs,
                _change,
                memo=False,
                mutates=True,
            ),
            CHANGE_FAMILY.name,
        ),
    ]
