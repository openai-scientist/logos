"""set_dag: the causal diagram of a causal claim and its adjustment set."""

from __future__ import annotations

from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import HarnessTool, Workspace, current_workspace
from pydantic import BaseModel, Field

from logos_experiment_design.science.dag import (
    backdoor_problems,
    dag_problems,
    instrument_warnings,
)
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
    residual_confounders: list[str] = Field(
        default_factory=list,
        description="Unmeasured nodes that cause the exposure and the outcome and that the "
        "adjustment set cannot block. Name them to lock a partial adjustment; the plan then "
        "states the residual confounding. Leave empty when the set blocks every path.",
    )


def _variables_of_claim(ws: Workspace, hid: str, hypothesis: dict[str, Any]) -> tuple[str, str]:
    """The exposure and outcome the diagram is about: the estimand's variables."""
    estimand = mapping(ws, "estimands").get(hid) or {}
    exposure = (estimand.get("exposure") or {}).get("variable") or hypothesis["exposure"][0]
    outcome = (estimand.get("outcome") or {}).get("variable") or hypothesis["outcome"][0]
    return exposure, outcome


def _confounders_of(hypothesis: dict[str, Any]) -> list[str]:
    """The names of the confounders the hypothesis gives (a ``name``, or a dataset ``variable``)."""
    named = (c.get("name") or c.get("variable") for c in hypothesis.get("confounders") or [])
    return [str(n) for n in named if n]


#: How the dictionary's time axis of the exposure reads when it does not mark it ``before``.
_UNORDERED = {
    "concurrent": "may have been changed by an exposure, so it has no known time order with",
    "unknown": "has no known time order with",
    None: "has no recorded time order with",
}


def limitations(
    ws: Workspace, hid: str, dag: dict[str, Any], exposure: str, outcome: str
) -> list[dict[str, str]]:
    """What the plan must say about the diagram, written by code: the confounding the adjustment
    leaves, an instrument in the set, a time zero the data cannot show, and, when the confounding
    stays open or time zero is not shown, that the target trial emulation does not hold."""
    found: list[dict[str, str]] = []
    residual = list(dag.get("residual_confounders") or [])
    if residual:
        found.append(
            {
                "kind": "residual_confounding",
                "text": f"The adjustment set cannot block the confounding by {', '.join(residual)} "
                f"(not measured). The estimate of {exposure} on {outcome} may carry their bias, so "
                "it is an association adjusted for the measured nodes only.",
            }
        )
    found += [
        {"kind": "instrument_adjusted", "text": text}
        for text in instrument_warnings(dag, exposure, outcome, dag.get("adjustment_set") or [])
    ]
    axis = (variables_of(ws).get(exposure) or {}).get("time_axis")
    unshown = axis != "before"
    if unshown:
        found.append(
            {
                "kind": "time_zero_not_shown",
                "text": f"Time zero cannot be shown from the data: the exposure {exposure} "
                f"{_UNORDERED.get(axis, _UNORDERED['unknown'])} the outcome {outcome}, so the "
                "table does not show that the exposure came first. The target trial's time zero "
                "is an assumption.",
            }
        )
    if residual or unshown:
        reasons = [
            *([f"the confounding by {', '.join(residual)} stays open"] if residual else []),
            *(["the table does not show time zero"] if unshown else []),
        ]
        found.append(
            {
                "kind": "emulation_not_held",
                "text": f"The target trial emulation does not hold: {' and '.join(reasons)}. The "
                f"estimate of {exposure} on {outcome} is an adjusted association, not the effect "
                "a randomised trial would give.",
            }
        )
    return found


def dag_issues(ws: Workspace, hid: str, dag: dict[str, Any] | None) -> list[str]:
    """What is wrong with the diagram of a causal claim, by d-separation in code."""
    hypothesis = hypothesis_of(ws, hid)
    if hypothesis is None:
        return [f"{hid}: it is not a hypothesis of the set"]
    if dag is None:
        return [f"{hid}: it has no causal diagram"]
    # the diagram is about the variables the program uses: the estimand's exposure and outcome
    exposure, outcome = _variables_of_claim(ws, hid, hypothesis)
    found = dag_problems(dag, exposure, outcome, set(variables_of(ws)))
    if not found:
        found = backdoor_problems(
            dag,
            exposure,
            outcome,
            list(dag.get("adjustment_set") or []),
            confounders=_confounders_of(hypothesis),
            residual=list(dag.get("residual_confounders") or []),
        )
    if (
        not found
        and "limitations" in dag
        and dag["limitations"] != limitations(ws, hid, dag, exposure, outcome)
    ):
        found = ["the diagram was drawn for an earlier estimand; call set_dag again"]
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
        "residual_confounders": list(args.residual_confounders),
    }
    if problems := dag_issues(ws, args.hypothesis_id, dag):
        return refuse(first(problems))
    exposure, outcome = _variables_of_claim(ws, args.hypothesis_id, hypothesis)
    dag["limitations"] = limitations(ws, args.hypothesis_id, dag, exposure, outcome)
    put(ws, "dags", {**mapping(ws, "dags"), args.hypothesis_id: dag})
    return {
        "ok": True,
        "hypothesis_id": args.hypothesis_id,
        "adjustment_set": dag["adjustment_set"],
        "residual_confounders": dag["residual_confounders"],
        "limitations": [item["text"] for item in dag["limitations"]],
    }


def dag_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "set_dag",
                "Draw the causal diagram of a causal claim (nodes, edges) and name its adjustment "
                "set. Code checks that the diagram has no cycle, that the exposure and outcome "
                "are nodes, that the outcome descends from the exposure, that every confounder the "
                "hypothesis names is drawn as a cause of both, that measured nodes are dictionary "
                "columns, and that the adjustment set is measured, has no descendant of the "
                "exposure and blocks every backdoor path. An unmeasured common cause the set "
                "cannot block goes in residual_confounders: the plan then states the residual "
                "confounding. Code also writes a warning for an instrument in the set and when "
                "the data cannot show time zero. The program's covariates must then equal the "
                "adjustment set.",
                DagArgs,
                _set,
                mutates=True,
            ),
            SET_DAG.name,
        )
    ]
