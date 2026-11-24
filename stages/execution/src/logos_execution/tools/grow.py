"""grow_tree: the Engineer grows the experiment tree of an explore round, a few nodes at a time.

The Engineer picks the stage to grow, how many nodes the call makes, the directions of the explore
stage and when the tree ends. Code does the rest as it always did (``logos_execution.explore``):
it writes and runs each node on the exploration rows only, counts every test, ranks the best node
of a hypothesis by held-out fit and never by an estimate or a p-value, adjusts p over the whole
tree, and keeps each stage's node cap. The result of a call names the nodes it made and their
status, never an estimate: the tree is read through the object ``tree``."""

from __future__ import annotations

from typing import Any, Literal

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import HarnessTool, current_workspace
from pydantic import BaseModel, Field

from logos_execution import tree
from logos_execution.tools.common import number_refusal, refuse
from logos_execution.workspace import limits_of

GROW_TREE = ActionType(name="execution.grow_tree", group=ActionGroup.read_compute)
ACTIONS = {GROW_TREE.name: GROW_TREE}
END = "end"


class Direction(BaseModel):
    hypothesis_id: str
    kind: Literal["subgroup", "modifier", "outcome"]
    title: str = Field(max_length=120)
    columns: list[str] = []


class GrowArgs(BaseModel):
    stage: Literal["initial", "tune", "explore", "robust", "end"] = Field(
        description="The stage to grow. A stage opens when the one before it is finished: "
        "initial drafts approaches for each hypothesis, tune improves the one with the lowest "
        "held-out error, explore follows directions (a subgroup, a modifier, another outcome), "
        "robust forks the planned analysis for sensitivity. 'end' ends the tree now; a stage "
        "left unfinished is a limit the package states."
    )
    nodes: int | None = Field(
        None,
        ge=1,
        description="The most nodes this call makes; the settings cap it. Leave it empty for "
        "the cap.",
    )
    directions: list[Direction] = Field(
        default_factory=list,
        description="Explore stage only: the directions you choose to follow, each for a "
        "scientific reason from the plan and the column meanings. Each names a hypothesis of the "
        "plan and the columns it reads. Leave it empty to follow the directions code proposes. "
        "The explore stage's node cap bounds all directions together.",
    )
    reason: str = Field(
        "",
        max_length=200,
        description="With stage 'end': why the tree ends here, in plain words with no digit.",
    )


def _precheck(args: GrowArgs) -> str | None:
    ws = current_workspace()
    if not tree.explore_round(ws):
        return "this is a confirm round: it grows no experiment tree"
    if tree.ended(ws):
        return "the tree has ended: choose the findings to confirm with choose_findings"
    if args.stage == END:
        return number_refusal(ws, args.reason) if args.reason else None
    if args.directions and args.stage != tree.EXPLORE:
        return "directions belong to the explore stage"
    found = tree.state(ws)
    if not found["rows"]:
        return "the tree has no rows to read yet"
    before = tree.STAGES[: tree.STAGES.index(args.stage)]
    if open_ := [s for s in before if not (found["stages"].get(s) or {}).get("done")]:
        return f"grow {open_[0]} first: it has not finished (or end the tree)"
    return None


def _grow(ctx: RunContext, args: GrowArgs) -> dict[str, Any]:
    from logos_execution import explore  # explore imports the tools, so it loads when called

    ws = current_workspace()
    if args.stage == END:
        explore.end_tree(ws, args.reason)
        return {"ok": True, "tree_ended": True, "next": "propose the findings to confirm"}
    if args.directions and (reason := explore.add_directions(ctx, ws, args.directions)):
        return refuse(reason)
    cap = limits_of(ws).tree_nodes_per_call
    most = min(args.nodes or cap, cap)
    before = len(tree.state(ws)["nodes"])
    done = explore.grow_stage(ctx, ws, args.stage, most)
    resolved = tree.resolved(ws)
    made = [
        {"node_id": n["node_id"], "kind": n["kind"], "status": n["status"]}
        for n in resolved[before:]
    ]
    ended = tree.ended(ws)
    return {
        "ok": True,
        "stage": args.stage,
        "made": made,
        "stage_done": done,
        "tree_ended": ended,
        "next": (
            "propose the findings to confirm with choose_findings"
            if ended
            else f"call grow_tree again for {args.stage}"
            if not done
            else "read the object tree, then grow the next stage or end the tree"
        ),
    }


def grow_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "grow_tree",
                "Grow the experiment tree of an explore round on the exploration rows, a few nodes "
                "at a time, and steer it: pick the stage, give your own directions for the "
                "explore stage, read the object tree between calls, and end the tree when "
                "more nodes would not help. Code writes and runs each node, counts every test and "
                "adjusts p over the whole tree; code ranks a hypothesis's nodes by held-out "
                "prediction error, which says nothing about the estimate, so do not steer toward "
                "a larger effect or a smaller p. Each "
                "stage has a node cap. When the last stage finishes, or you end the tree, "
                "propose the findings to confirm with choose_findings.",
                GrowArgs,
                _grow,
                mutates=True,
            ),
            GROW_TREE.name,
            precheck=_precheck,
            writes=(tree.KEY,),
        )
    ]
