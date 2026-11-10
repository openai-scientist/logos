"""set_dag: the causal diagram of a causal claim and its adjustment set."""

from __future__ import annotations

from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import HarnessTool, Workspace, current_workspace
from pydantic import BaseModel, Field

from logos_experiment_design.science.dag import backdoor_problems, dag_problems
from logos_experiment_design.tools.common import first, refuse, unknown_hypothesis
from logos_experiment_design.workspace import hypothesis_of, mapping, put, variables_of

SET_DAG = ActionType(name="experiment_design.set_dag", group=ActionGroup.content_judgment)


class Node(BaseModel):
    name: str
    measured: bool = Field(description="True when the node is a column of the dictionary.")


class DagArgs(BaseModel):
    hypothesis_id: str
    nodes: list[Node] = Field(min_length=2)
    edges: list[tuple[str, str]] = Field(description="[from, to] pairs: from causes to.")
    adjustment_set: list[str] = Field(
        description="Measured nodes that block every backdoor path from exposure to outcome and "
        "are not descendants of the exposure."
    )


def dag_issues(ws: Workspace, hid: str, dag: dict[str, Any] | None) -> list[str]:
    """What is wrong with the diagram of a causal claim, by d-separation in code."""
    hypothesis = hypothesis_of(ws, hid)
    if hypothesis is None:
        return [f"{hid}: it is not a hypothesis of the set"]
    if dag is None:
        return [f"{hid}: it has no causal diagram"]
    estimand = mapping(ws, "estimands").get(hid) or {}
    # the diagram is about the variables the program uses: the estimand's exposure and outcome
    exposure = (estimand.get("exposure") or {}).get("variable") or hypothesis["exposure"][0]
    outcome = (estimand.get("outcome") or {}).get("variable") or hypothesis["outcome"][0]
    found = dag_problems(dag, exposure, outcome, set(variables_of(ws)))
    if not found:
        found = backdoor_problems(dag, exposure, outcome, list(dag.get("adjustment_set") or []))
    return [f"{hid}: {problem}" for problem in found]


def _set(ctx: RunContext, args: DagArgs) -> dict[str, Any]:
    ws = current_workspace()
    if reason := unknown_hypothesis(ws, args.hypothesis_id):
        return refuse(reason)
    hypothesis = hypothesis_of(ws, args.hypothesis_id)
    assert hypothesis is not None  # unknown_hypothesis found it
    if hypothesis["claim_type"] != "causal":
        return refuse(
            f"{args.hypothesis_id} is not a causal claim; only causal claims have a diagram"
        )
    dag = {
        "nodes": [n.model_dump() for n in args.nodes],
        "edges": [list(e) for e in args.edges],
        "adjustment_set": list(args.adjustment_set),
    }
    if problems := dag_issues(ws, args.hypothesis_id, dag):
        return refuse(first(problems))
    put(ws, "dags", {**mapping(ws, "dags"), args.hypothesis_id: dag})
    return {
        "ok": True,
        "hypothesis_id": args.hypothesis_id,
        "adjustment_set": dag["adjustment_set"],
    }


def dag_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "set_dag",
                "Draw the causal diagram of a causal claim (nodes, edges) and name its adjustment "
                "set. Code checks that the diagram has no cycle, that the exposure and outcome "
                "are nodes, that measured nodes are dictionary columns, and that the adjustment "
                "set is measured, has no descendant of the exposure and blocks every backdoor "
                "path. The program's covariates must then equal the adjustment set.",
                DagArgs,
                _set,
                mutates=True,
            ),
            SET_DAG.name,
        )
    ]
