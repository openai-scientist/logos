"""set_dag: the causal diagram of a causal claim and its adjustment set."""

from __future__ import annotations

from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_contract.handoff_decisions import ground_words, grounded_time
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import HarnessTool, Workspace, current_workspace
from pydantic import BaseModel, Field

from logos_experiment_design import adjustment, ledger
from logos_experiment_design.science.dag import (
    backdoor_problems,
    dag_problems,
    directed_path,
    instrument_warnings,
    named_among,
)
from logos_experiment_design.timing import AFTER, BEFORE, words_of
from logos_experiment_design.tools.common import first, refuse, unknown_hypothesis
from logos_experiment_design.workspace import (
    dated_before,
    hypotheses_of,
    hypothesis_of,
    mapping,
    put,
    timeline_of,
    variables_of,
)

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
    barred_confounders: list[str] = Field(
        default_factory=list,
        description="Dictionary columns that confound but that code bars from the adjustment set: "
        "not measured before the exposure, a key, or a near copy of the outcome. Code derives "
        "the reason, and the plan states it and says association only.",
    )


def _variables_of_claim(ws: Workspace, hid: str, hypothesis: dict[str, Any]) -> tuple[str, str]:
    """The exposure and outcome the diagram is about: the estimand's variables."""
    estimand = mapping(ws, "estimands").get(hid) or {}
    exposure = (estimand.get("exposure") or {}).get("variable") or hypothesis["exposure"][0]
    outcome = (estimand.get("outcome") or {}).get("variable") or hypothesis["outcome"][0]
    return exposure, outcome


def confounders_of(hypothesis: dict[str, Any]) -> list[str]:
    """The confounders the hypothesis gives: the column that measures each when the hypothesis
    stage named one, else its name in words (a concept no column measures)."""
    named = (
        c.get("column") or c.get("name") or c.get("variable")
        for c in hypothesis.get("confounders") or []
    )
    return list(dict.fromkeys(str(n) for n in named if n))


def _words_on_exposure(ws: Workspace, exposure: str) -> dict[str, str]:
    """The researcher's word on each column against ``exposure``, under whichever hypothesis the
    question listed it: an answer is about the exposure and the column, not about one claim."""
    words: dict[str, str] = {}
    for hypothesis in hypotheses_of(ws):
        if _variables_of_claim(ws, hypothesis["id"], hypothesis)[0] == exposure:
            words.update(words_of(ws, hypothesis["id"]))
    return words


def ruled_out_confounders(ws: Workspace, hid: str, exposure: str) -> list[str]:
    """The confounders the hypothesis names that the researcher said the exposure could have
    changed: such a column is no cause of the exposure, so the diagram cannot draw it as one."""
    changed = [name for name, word in _words_on_exposure(ws, exposure).items() if word == AFTER]
    return named_among(confounders_of(hypothesis_of(ws, hid) or {}), changed)


def _placed_before(ws: Workspace, hid: str, name: str) -> bool:
    """Whether the timeline, with the researcher's recorded answers, orders ``name`` before the
    exposure of the hypothesis ``hid``. A snapshot without a timeline does not come here."""
    exposure = (hypothesis_of(ws, hid) or {}).get("exposure") or []
    return dated_before(timeline_of(ws), name, exposure)


def order_is_open(ws: Workspace, hid: str, name: str) -> bool:
    """Whether nobody ordered ``name`` and the exposure of ``hid``: the timeline, with the
    researcher's answers, puts it neither before nor after the exposure."""
    exposure = (hypothesis_of(ws, hid) or {}).get("exposure") or []
    timeline = timeline_of(ws)
    return not dated_before(timeline, name, exposure) and not any(
        timeline.precedes(first, name) for first in exposure
    )


def _ordered(ws: Workspace, hid: str, name: str, agent: bool = True) -> bool:
    """Whether ``name`` may stand before the exposure: the timeline, with the researcher's
    answers, says so, or, with ``agent``, nobody ordered it either way and an agent's order of it
    stands on a checked ground (``ledger.standing_orders``), or the researcher's own role admits
    it, or its order is ruled before and the parts of an agent's role do not contradict it; such
    an order stays a premise. A role an agent stated in parts places nothing: it is a proposal
    the timing question puts to the researcher."""
    if _placed_before(ws, hid, name):
        return True
    if not agent or not order_is_open(ws, hid, name):
        return False
    return (
        name in ledger.standing_orders(ws, hid)
        or ledger.researcher_admits(ws, hid, name)
        # an order ruled before the exposure that no part of the agent's role contradicts: a part
        # left cannot tell stays a stated limit (``ledger.role_limits``)
        or (ledger.ruled_before(ws, name) and ledger.role_problem(ws, hid, name) is None)
    )


def _unplaced_problem(ws: Workspace, hid: str, dag: dict[str, Any]) -> list[str]:
    """The adjustment set may hold only columns ordered before the exposure, on a snapshot with a
    timeline; a label in the dictionary orders nothing there."""
    late = [n for n in dag.get("adjustment_set") or [] if not _ordered(ws, hid, n)]
    if not late:
        return []
    return [
        f"the timeline does not confirm that {', '.join(late)} came before the exposure: take "
        "them out of the adjustment set, and name a confounder among them in barred_confounders"
    ]


#: Why a column whose order with the exposure nobody confirmed is barred from the adjustment.
NOT_PLACED = "the timeline does not confirm that it came before the exposure"


def barred_reason(
    ws: Workspace, hid: str, name: str, outcome: str, agent: bool = True
) -> str | None:
    """Why code bars the dictionary column ``name`` from the adjustment set of ``hid``, in words;
    None when it may adjust, or is no column of the dictionary. With ``agent`` a column whose order
    nobody confirmed may adjust when the agent gave its reason for the order."""
    row = variables_of(ws).get(name)
    if row is None:
        return None
    if (bad := ledger.barred_by_role(ws, hid, name)) is not None:
        return bad  # their confirmed role comes first: only their answer keeps the column
    if row.get("role") == "key":
        return "it is a key"
    if name in adjustment.near_copies_of(ws, {outcome}):
        return "it is a near copy of the outcome"
    exposure = (hypothesis_of(ws, hid) or {}).get("exposure") or []
    if name in adjustment.exposure_copies_of(ws, exposure):
        return "it is a copy of the exposure: " + adjustment.COPY_REASON
    if not _ordered(ws, hid, name, agent):
        late = grounded_time(ledger.records(ws), name)
        timeline = timeline_of(ws)
        if (
            late is not None
            and late.value == "after"
            and any(timeline.precedes(e, name) for e in exposure)
        ):
            return (
                f"it came after {' or '.join(exposure)}: {ground_words(late)}; adjusting for it "
                "would hide part of the effect"
            )
        problem = ledger.role_problem(ws, hid, name) if agent else None
        if problem and order_is_open(ws, hid, name):
            return f"{NOT_PLACED}, and an agent's word cannot place it: {problem}"
        return NOT_PLACED
    return None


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
    reasons_of = {
        n: barred_reason(ws, hid, n, outcome) for n in dag.get("barred_confounders") or []
    }
    barred = [name for name, why in reasons_of.items() if why]  # a column no longer barred is out
    if barred:
        words = "; ".join(f"{name} ({reasons_of[name]})" for name in barred)
        found.append(
            {
                "kind": "barred_confounding",
                "text": f"The adjustment set leaves out measured confounders that code bars from "
                f"it: {words}. The estimate of {exposure} on {outcome} may carry their bias, so "
                "it is an association adjusted for the other nodes only.",
            }
        )
    if ruled_out := ruled_out_confounders(ws, hid, exposure):
        found.append(
            {
                "kind": "confounder_ruled_out",
                "text": f"The hypothesis names {', '.join(ruled_out)} as a confounder, and the "
                f"researcher said {exposure} could have changed it, so the diagram does not hold "
                "it as a cause of the exposure.",
            }
        )
    found += [
        {"kind": "instrument_adjusted", "text": text}
        for text in instrument_warnings(dag, exposure, outcome, dag.get("adjustment_set") or [])
    ]
    unshown = not timeline_of(ws).precedes(exposure, outcome)
    if unshown:
        found.append(
            {
                "kind": "time_zero_not_shown",
                "text": f"Time zero cannot be shown from the data: the exposure {exposure} "
                f"has no known time order with the outcome {outcome}, so the "
                "table does not show that the exposure came first. The target trial's time zero "
                "is an assumption.",
            }
        )
    if residual or barred or unshown:
        reasons = [
            *([f"the confounding by {', '.join(residual)} stays open"] if residual else []),
            *([f"the confounding by {', '.join(barred)} stays open"] if barred else []),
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


def _answer_problems(ws: Workspace, dag: dict[str, Any], exposure: str) -> list[str]:
    """A diagram may not contradict the researcher's recorded words: a column the exposure could
    have changed is no cause of the exposure, and a column placed before the exposure is not caused
    by it, directly or through other nodes. Read at every set_dag (code's) and at the check before
    the lock."""
    found = []
    for name, word in _words_on_exposure(ws, exposure).items():
        if word == AFTER and (path := directed_path(dag, name, exposure)):
            found.append(
                f"the researcher said {exposure} could have changed {name}, so the diagram may not "
                f"draw {name} as a cause of {exposure}, directly or through other nodes, and it "
                f"draws {' -> '.join(path)}: code draws the diagram again from the answers on "
                "record when the design is rebuilt"
            )
        elif word == BEFORE and (path := directed_path(dag, exposure, name)):
            found.append(
                f"the researcher placed {name} before {exposure}, so the diagram may not draw "
                f"{exposure} as a cause of {name}, directly or through other nodes, and it draws "
                f"{' -> '.join(path)}: code draws the diagram again from the answers on record "
                "when the design is rebuilt"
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
    found = _answer_problems(ws, dag, exposure)
    if not found:
        found = dag_problems(dag, exposure, outcome, set(variables_of(ws)))
    barred = list(dag.get("barred_confounders") or [])
    if not found:
        found = [
            f"{name} may adjust, so code does not bar it: put it in the adjustment set"
            for name in barred
            if barred_reason(ws, hid, name, outcome) is None
        ]
    if not found:
        found = _unplaced_problem(ws, hid, dag)
    if not found:
        ruled_out = ruled_out_confounders(ws, hid, exposure)
        found = backdoor_problems(
            dag,
            exposure,
            outcome,
            list(dag.get("adjustment_set") or []),
            confounders=[c for c in confounders_of(hypothesis) if c not in ruled_out],
            residual=list(dag.get("residual_confounders") or []),
            barred=barred,
        )
    if (
        not found
        and "limitations" in dag
        and dag["limitations"] != limitations(ws, hid, dag, exposure, outcome)
    ):
        found = [
            "the diagram was drawn for an earlier estimand; code draws it again when the design "
            "is rebuilt"
        ]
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
    if args.barred_confounders:  # absent when empty: a plan locked before stays the same bytes
        dag["barred_confounders"] = list(args.barred_confounders)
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
        **(
            {"barred_confounders": dag["barred_confounders"]} if "barred_confounders" in dag else {}
        ),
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
                "confounding. A measured confounder that code bars from adjustment goes in "
                "barred_confounders. Code also writes a warning for an instrument in the set and "
                "when the data cannot show time zero. The program's covariates must then equal the "
                "adjustment set. A recorded timing answer binds the diagram: no directed path, "
                "direct or through other nodes, from a column the exposure could have changed to "
                "the exposure, and none from the exposure to a column placed before it.",
                DagArgs,
                _set,
                mutates=True,
            ),
            SET_DAG.name,
        )
    ]
