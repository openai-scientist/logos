"""change_family: change the family of one hypothesis in a workbench run, before the lock."""

from __future__ import annotations

from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import Actor, HarnessTool, current_workspace
from pydantic import BaseModel, Field

from logos_experiment_design.tools.common import refuse, unknown_hypothesis
from logos_experiment_design.tools.dag import barred_reason
from logos_experiment_design.workbench import build, state
from logos_experiment_design.workspace import (
    hypothesis_of,
    mapping,
    shown_levels,
    variables_of,
)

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


def _change(ctx: RunContext, args: FamilyArgs) -> dict[str, Any]:
    ws = current_workspace()
    if not state.on(ws):
        return refuse(
            "this run is not a workbench run: the agent repairs the plan with set_program"
        )
    if reason := unknown_hypothesis(ws, args.hypothesis_id):
        return refuse(reason)
    hid = args.hypothesis_id
    menu = (ws.get(state.MENU) or {}).get(hid) or []
    if args.family not in {o["family"] for o in menu}:
        listed = ", ".join(f"{o['family']} (second path {o['second_path']})" for o in menu)
        return refuse(f"{args.family} is not on the menu of {hid}; the menu is {listed or 'empty'}")
    hypothesis = hypothesis_of(ws, hid)
    assert hypothesis is not None
    # the columns the researcher placed before the exposure stay in the adjustment
    kept = tuple((mapping(ws, "programs").get(hid) or {}).get("covariates") or [])
    build.clear(ws, hid)
    build.build_hypothesis(ctx, ws, hypothesis, args.family, kept)
    held = dict(ws.get(state.KEY) or {})
    ws.put(
        state.KEY, {**held, "families": {**held.get("families", {}), hid: args.family}}, Actor.code
    )
    answer = (ws.get(state.FIRST_ANSWERS) or {}).get(hid)
    chosen = next(o for o in menu if o["family"] == args.family)
    return {
        "ok": True,
        "hypothesis_id": hid,
        "family": args.family,
        "second_path": chosen["second_path"],
        "first_answer": answer,
        "gaps": [
            g["text"]
            for g in state.gaps_of(ws)
            if g["field"] == hid or g["field"].startswith(f"{hid}.")
        ],
    }


class TryArgs(BaseModel):
    hypothesis_id: str
    covariates: list[str] = Field(
        description="The columns the tried design adjusts for, and no other: any columns of the "
        "table that are not a key, not a near copy of the outcome and placed before the exposure. "
        "An empty list tries the design with no adjustment."
    )


def _columns_refusal(ws: Any, hid: str, columns: list[str]) -> str | None:
    """Why ``columns`` cannot be the adjustment of ``hid``; None when each of them can."""
    if not state.on(ws):
        return "this run is not a workbench run"
    if reason := unknown_hypothesis(ws, hid):
        return reason
    hypothesis = hypothesis_of(ws, hid)
    assert hypothesis is not None
    ends = [*hypothesis["exposure"], *hypothesis["outcome"]]
    known = variables_of(ws)
    for name in columns:
        if name not in known:
            return f"{name} is not a column of the table"
        if name in ends:
            return f"{name} is the exposure or the outcome of {hid}"
        if why := barred_reason(ws, hid, name, hypothesis["outcome"][0]):
            return (
                f"{name} cannot adjust: {why}. A column whose order is open is placed by the "
                "researcher in confirm_timing"
            )
    return None


class SetArgs(BaseModel):
    hypothesis_id: str
    covariates: list[str] = Field(
        description="The columns the plan adjusts for, and no other. An empty list adjusts for "
        "nothing."
    )
    reason: str = Field(
        min_length=20,
        description="Why this set, in one plain sentence the researcher reads in the plan: for "
        "example which column made the model fail to compute, or why a column is a step on the "
        "way and not a common cause. Never a reason about the size of the estimate.",
    )


def _set(ctx: RunContext, args: SetArgs) -> dict[str, Any]:
    ws = current_workspace()
    hid, columns = args.hypothesis_id, list(dict.fromkeys(args.covariates))
    if reason := _columns_refusal(ws, hid, columns):
        return refuse(reason)
    if hid not in mapping(ws, "programs"):
        return refuse(f"{hid} has no design to change")
    family = mapping(ws, "programs")[hid]["family"]
    hypothesis = hypothesis_of(ws, hid)
    assert hypothesis is not None
    choices = dict(ws.get(state.ADJUSTMENT) or {})
    ws.put(
        state.ADJUSTMENT,
        {**choices, hid: {"covariates": columns, "reason": args.reason.strip()}},
        Actor.code,
    )
    build.clear(ws, hid)
    build.build_hypothesis(ctx, ws, hypothesis, family)
    program = mapping(ws, "programs").get(hid) or {}
    return {
        "ok": True,
        "hypothesis_id": hid,
        "covariates": program.get("covariates"),
        "first_answer": (ws.get(state.FIRST_ANSWERS) or {}).get(hid),
        "gaps": [
            g["text"]
            for g in state.gaps_of(ws)
            if g["field"] == hid or g["field"].startswith(f"{hid}.")
        ],
        "note": "the plan now adjusts for exactly these columns; a rival whose column is left "
        "out stays open and the claim says so",
    }


class ComparisonArgs(BaseModel):
    hypothesis_id: str
    compared: str = Field(
        description="The group of the exposure the hypothesis is about, as the data names it."
    )
    reference: str = Field(description="The group it is compared with, as the data names it.")
    reason: str = Field(
        min_length=10,
        description="Why this order, read from the hypothesis: for example 'the hypothesis is "
        "about having home support, so Yes is compared with No'.",
    )


def _compare(ctx: RunContext, args: ComparisonArgs) -> dict[str, Any]:
    ws = current_workspace()
    hid = args.hypothesis_id
    if not state.on(ws):
        return refuse("this run is not a workbench run")
    if reason := unknown_hypothesis(ws, hid):
        return refuse(reason)
    program = mapping(ws, "programs").get(hid)
    if program is None:
        return refuse(f"{hid} has no design to change")
    exposure = program["exposure"][0]
    levels = [str(x["label"]) for x in (shown_levels(ws, exposure) or {}).get("levels") or []]
    if not levels:
        return refuse(f"{exposure} has no groups: a numeric exposure is compared per unit")
    for name in (args.compared, args.reference):
        if name not in levels:
            return refuse(f"{name!r} is not a group of {exposure}; its groups are {levels}")
    if args.compared == args.reference:
        return refuse("the compared group and the reference must differ")
    choices = dict(ws.get(state.COMPARISON) or {})
    ws.put(
        state.COMPARISON,
        {
            **choices,
            hid: {"contrast": [args.reference, args.compared], "reason": args.reason.strip()},
        },
        Actor.code,
    )
    hypothesis = hypothesis_of(ws, hid)
    assert hypothesis is not None
    build.rebuild(ctx, ws, hypothesis)
    rebuilt = mapping(ws, "programs").get(hid) or {}
    return {
        "ok": True,
        "hypothesis_id": hid,
        "compares": f"{args.compared} with {args.reference}",
        "reference_level": rebuilt.get("reference_level"),
        "first_answer": (ws.get(state.FIRST_ANSWERS) or {}).get(hid),
        "note": "a positive estimate now means the compared group is higher; a reply of the "
        "researcher to ask_comparison overrides this order",
    }


def _try(ctx: RunContext, args: TryArgs) -> dict[str, Any]:
    ws = current_workspace()
    hid = args.hypothesis_id
    if reason := _columns_refusal(ws, hid, args.covariates):
        return refuse(reason)
    found = build.try_adjustment(ctx, ws, hid, list(dict.fromkeys(args.covariates)), "agent")
    if "error" in found:
        return refuse(found["error"])
    return {
        "ok": True,
        "hypothesis_id": hid,
        "tried": found,
        "plan": {
            "covariates": (mapping(ws, "programs").get(hid) or {}).get("covariates"),
            "first_answer": (ws.get(state.FIRST_ANSWERS) or {}).get(hid),
        },
        "note": "exploration rows only; the plan is unchanged and the entry travels with it",
    }


def family_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "set_comparison",
                "Say, in a workbench run and before the lock, which group of a categorical "
                "exposure the hypothesis is about and which group it is compared with. Read it "
                "from the hypothesis's words, not from the data. Code checks that both are groups "
                "of the column and builds the design again, so the predicted sign is tested in "
                "the order the hypothesis means. A reply of the researcher to ask_comparison "
                "comes first.",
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
                "Set, in a workbench run and before the lock, the columns the plan of one "
                "hypothesis adjusts for, with your reason. Use it when the design does not "
                "compute with the adjustment code built (the gap names the columns that, left "
                "out, let it compute), or when a column code adjusts for is not a common cause. "
                "Code rebuilds the design and the first answer and writes your reason in the "
                "plan. A rival whose column you leave out stays open in the claim. Never choose "
                "a set by the size of its estimate.",
                SetArgs,
                _set,
                memo=False,
                mutates=True,
            ),
            SET_ADJUSTMENT.name,
        ),
        HarnessTool(
            Tool(
                "try_adjustment",
                "Try, in a workbench run and before the lock, the design of one hypothesis with "
                "another set of adjustment columns, on the exploration rows only. Code returns "
                "the estimate and its interval beside the first answer of the plan, with no "
                "p-value. The plan does not change; every design you try is listed in the plan, "
                "so the researcher sees what was looked at before the lock.",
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
                "Change the family of one hypothesis to another family of its menu, in a workbench "
                "run, before the lock. Code rebuilds the estimand, protocol, diagram, program and "
                "the first answer on the exploration rows for that hypothesis and returns them "
                "with the state of the second path.",
                FamilyArgs,
                _change,
                memo=False,
                mutates=True,
            ),
            CHANGE_FAMILY.name,
        ),
    ]
