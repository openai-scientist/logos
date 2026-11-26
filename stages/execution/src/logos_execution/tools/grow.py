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
from logos_execution.workspace import limits_of, put

GROW_TREE = ActionType(name="execution.grow_tree", group=ActionGroup.read_compute)
ACTIONS = {GROW_TREE.name: GROW_TREE}
END = "end"


class Direction(BaseModel):
    hypothesis_id: str
    kind: Literal["subgroup", "modifier", "outcome", "rival", "negative_control", "signal"]
    title: str = Field(max_length=120)
    columns: list[str] = []
    rival: int | None = Field(
        None,
        ge=1,
        description="Kind rival only: the place (1 is the first) of the rival in the rivals of "
        "this hypothesis in the object plan. The node tests what that rival says: the columns it "
        "names held fixed or let in, or the pattern it predicts that the claim does not.",
    )
    purpose: str = Field(
        "",
        max_length=300,
        description="Why this direction bears on the claim, in plain words with no digit.",
    )
    would_change: str = Field(
        "",
        max_length=300,
        description="What result would change the reading of the claim, in plain words.",
    )


class ForkNote(BaseModel):
    node_id: str
    assessment: Literal["keep", "different_question"]
    reason: str = Field(max_length=300, description="Plain words, no digit.")


class GrowArgs(BaseModel):
    stage: Literal["initial", "tune", "explore", "robust", "end"] = Field(
        description="The operation to run, in any order: initial drafts approaches for the "
        "hypothesis with the fewest nodes, tune improves the one with the lowest held-out "
        "error (needs a node that ran), explore follows directions (a subgroup, a modifier, "
        "another outcome), robust forks the planned analysis for sensitivity (needs a node that "
        "ran). 'end' ends the tree now; a stage with no node is a limit the package states."
    )
    repair: list[str] = Field(
        default_factory=list,
        description="Nodes of this stage that failed (a buggy leaf with its code and error) and "
        "that you choose to repair now, each with its parent's code and the error in the "
        "prompt. A node you leave is not repaired: say why in reason. One that cannot be "
        "repaired (already repaired, no code, depth reached) is skipped and named in the result.",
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
        "plan and the columns it reads. A direction may test a rival (kind rival, the rival's "
        "place in the object plan), run a negative control (kind negative_control: the exposure "
        "on a column it cannot affect, so a result there means bias) or follow a signal you saw "
        "in the tree (kind signal: two nodes that disagree, a sign that flips, a fit far from "
        "the others; say which in purpose). A narrow search still tests a rival of the plan. "
        "Leave it empty to follow the directions code proposes. The explore stage's node cap is "
        "a budget for all directions together, not a number to reach.",
    )
    reason: str = Field(
        "",
        max_length=200,
        description="Why you chose this step (with 'end': why the tree ends here), in plain "
        "words with no digit.",
    )
    forks: list[ForkNote] = Field(
        default_factory=list,
        description="Your assessment of forks that code added (robustness nodes): keep, or "
        "different_question when the fork asks another question than the claim, with the "
        "reason. Code deletes no fork and the package reports every one.",
    )
    learned: str = Field(
        "",
        max_length=400,
        description="What the nodes made so far showed about the claim, with no digit; kept with "
        "the inquiries of those nodes.",
    )


def _precheck(args: GrowArgs) -> str | None:
    ws = current_workspace()
    if not tree.explore_round(ws):
        return "this is a confirm round: it grows no experiment tree"
    if tree.ended(ws):
        return "the tree has ended: choose the findings to confirm with choose_findings"
    if args.learned and (reason := number_refusal(ws, args.learned)):
        return reason
    for note in args.forks:
        if tree.node_of(tree.state(ws), note.node_id) is None:
            return f"{note.node_id} is not a node of the tree"
        if reason := number_refusal(ws, note.reason):
            return reason
    if args.reason and (reason := number_refusal(ws, args.reason)):
        return reason
    if args.stage == END:
        return None
    if args.directions and args.stage != tree.EXPLORE:
        return "directions belong to the explore stage"
    found = tree.state(ws)
    if not found["rows"]:
        return "the tree has no rows to read yet"
    from logos_execution import explore  # explore imports the tools, so it loads when called

    return explore.missing_input(ws, args.stage)


INQUIRIES = "inquiries"


def _keep_inquiries(ws: Any) -> None:
    """With the investigation flag on, store each node as an inquiry for the history."""
    if limits_of(ws).outcome_tasks:
        put(ws, INQUIRIES, tree.inquiries(ws))


def _grow(ctx: RunContext, args: GrowArgs) -> dict[str, Any]:
    from logos_execution import explore  # explore imports the tools, so it loads when called

    ws = current_workspace()
    if args.forks:
        found = tree.state(ws)
        found["forks"] = {
            **(found.get("forks") or {}),
            **{f.node_id: f.model_dump() for f in args.forks},
        }
        tree.save(ws, found)
    if args.learned:
        found = tree.state(ws)
        said = {i for item in found.get("learning") or [] for i in item["nodes"]}
        found["learning"] = [
            *(found.get("learning") or []),
            {
                "nodes": [n["node_id"] for n in found["nodes"] if n["node_id"] not in said],
                "text": args.learned,
            },
        ]
        tree.save(ws, found)
    if args.stage == END:
        explore.end_tree(ws, args.reason)
        _keep_inquiries(ws)
        return {"ok": True, "tree_ended": True, "next": "propose the findings to confirm"}
    if args.directions and (reason := explore.add_directions(ctx, ws, args.directions)):
        return refuse(reason)
    cap = limits_of(ws).tree_nodes_per_call
    most = min(args.nodes or cap, cap)
    before = len(tree.state(ws)["nodes"])
    allowed = explore.repairable(ws, args.stage)
    skipped = [r for r in args.repair if r not in allowed]
    done = explore.grow_stage(ctx, ws, args.stage, most, [r for r in args.repair if r in allowed])
    _keep_inquiries(ws)
    resolved = tree.resolved(ws)
    made = [
        {
            "node_id": n["node_id"],
            "kind": n["kind"],
            "status": n["status"],
            "reason": n["reason_code"],
            "error": n["error"],
        }
        for n in resolved[before:]
    ]
    ended = tree.ended(ws)
    return {
        "ok": True,
        "stage": args.stage,
        "made": made,
        "stage_done": done,
        "tree_ended": ended,
        **({"not_repairable": skipped} if skipped else {}),
        "next": (
            "propose the findings to confirm with choose_findings"
            if ended
            else "no step is possible for this stage now: read the object tree, grow another "
            "operation or end the tree"
            if not made and not done
            else "read the object tree, then choose the next operation or end the tree"
        ),
    }


def grow_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "grow_tree",
                "Grow the experiment tree of an explore round on the exploration rows, a few nodes "
                "at a time, and steer it: pick the operation in any order, name the failed nodes "
                "to repair, give your own directions for the "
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
            writes=(tree.KEY, INQUIRIES),
        )
    ]
