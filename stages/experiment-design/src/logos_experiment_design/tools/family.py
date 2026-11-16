"""change_family: change the family of one hypothesis in a workbench run, before the lock."""

from __future__ import annotations

from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import Actor, HarnessTool, current_workspace
from pydantic import BaseModel, Field

from logos_experiment_design.tools.common import refuse, unknown_hypothesis
from logos_experiment_design.workbench import build, state
from logos_experiment_design.workspace import hypothesis_of, mapping

CHANGE_FAMILY = ActionType(
    name="experiment_design.change_family", group=ActionGroup.object_drafting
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


def family_tools() -> list[HarnessTool]:
    return [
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
        )
    ]
