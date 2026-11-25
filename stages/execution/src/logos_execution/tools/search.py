"""try_approach and commit_approach: the approach search before the unseal
(``logos_execution.search``). The Engineer writes analysis code, the runner scores it on the
exploration rows in the sandbox, and code ranks the approaches and commits the best one."""

from __future__ import annotations

from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import HarnessTool, current_workspace
from pydantic import BaseModel, Field

from logos_execution import search
from logos_execution.tools.common import number_refusal, refuse
from logos_execution.workspace import limits_of, sealed

TRY = ActionType(name="execution.try_approach", group=ActionGroup.read_compute)
#: Committing an approach is no decision of the final claim; the preset sets who takes it.
COMMIT = ActionType(name="execution.commit_approach", group=ActionGroup.content_judgment)
ACTIONS = {a.name: a for a in (TRY, COMMIT)}

_CODE = (
    "Python that defines fit_outcome(train) -> model and predict_outcome(model, test) -> one "
    "number per row of test; with an exposure in the main program also fit_exposure(train) -> "
    "model and predict_exposure(model, test) -> the probability of exposure (or the expected "
    "value of a continuous exposure) for each row of test; an exposure of two text levels is read "
    "as 1 for the level that sorts last (case-folded) and 0 for the other, so \"no\" < \"yes\" "
    "makes yes the exposed level. It also defines analyze(frame) -> dict "
    "with the keys value, ci_low, ci_high, ci90_low, ci90_high, p_value and n_used: the estimate "
    "of the effect of the exposure on the outcome that the committed code gives on the "
    "confirmation rows. The frame holds the outcome, the exposure and the covariates of the main "
    "program, nothing else, with the dataset's own values (no transform of the plan is applied). "
    "The sandbox offers these modules and no others: numpy, pandas, scipy, statsmodels (with "
    "patsy and formulaic), scikit-learn (import sklearn), pyarrow and the standard library. A "
    "module outside this list fails the import (torch, tensorflow, xgboost, lightgbm, pygam, "
    "matplotlib and seaborn are absent): write the method with the modules above. There is no "
    "network and no other file."
)


class TryArgs(BaseModel):
    hypothesis_id: str
    code: str = Field(min_length=1, max_length=200_000, description=_CODE)
    note: str = Field(
        "",
        max_length=400,
        description="One sentence on what this approach does differently. It holds no number.",
    )
    parent_id: str | None = Field(
        None,
        description="The approach this one repairs (its code failed) or improves (it scored). "
        "Leave it empty for a new approach.",
    )
    researcher_line: str | None = Field(
        None,
        description="The subject (request id) of one of the researcher's requests (object search, "
        "researcher_approaches) that this code carries out. Try each such request once.",
    )


class CommitArgs(BaseModel):
    hypothesis_id: str


def _open() -> str | None:
    ws = current_workspace()
    if not sealed(ws):
        return "the results are unsealed: an approach is committed before the unseal only"
    return search.available(ws)


def _try(ctx: RunContext, args: TryArgs) -> dict[str, Any]:
    ws = current_workspace()
    if reason := _open():
        return refuse(reason)
    if args.note and (reason := number_refusal(ws, args.note)):
        return refuse(reason)
    try:
        node = search.guarded(
            ctx,
            ws,
            lambda: search.run_node(
                ctx,
                ws,
                args.hypothesis_id,
                args.code,
                args.note,
                args.parent_id,
                args.researcher_line,
            ),
        )
    except search.Refused as refused:
        return refuse(str(refused))
    settings = limits_of(ws)
    shown: dict[str, Any] = {
        "node_id": node["node_id"],
        "kind": node["kind"],
        "status": node["status"],
        "approaches_left": max(0, settings.search_max_nodes - search.spent(ws)),
    }
    if node["status"] == search.SCORED:
        ranking = search.ranking(ws, node["hypothesis_id"])
        place = next((i for i, n in enumerate(ranking, 1) if n["node_id"] == node["node_id"]), None)
        shown["diagnostics"] = node["diagnostics"]
        shown["rank"] = place
        shown["next"] = (
            "this approach is outside the locked bounds (overlap, balance or a fold that failed)"
            if place is None
            else "compare with the object search; improve it, try another, or commit_approach"
        )
    elif node["status"] == search.ERROR:
        shown["error"] = node["error"]
        shown["next"] = "debug it with parent_id set to this node, or start another approach"
    elif node["status"] == search.BUSY:
        shown["next"] = (
            "the sandbox was busy; code asks once more with your next call. This approach "
            "is neither failed nor scored"
        )
    elif node["status"] == search.TOO_FEW:
        shown["next"] = (
            f"the exploration rows are too few to score an approach "
            f"(search_min_rows {settings.search_min_rows}); the locked programs stand alone"
        )
    else:
        shown["reason"] = node.get("reason")
    return shown


def _commit(ctx: RunContext, args: CommitArgs) -> dict[str, Any]:
    ws = current_workspace()
    if reason := _open():
        return refuse(reason)
    try:
        commit = search.guarded(ctx, ws, lambda: search.commit_best(ctx, ws, args.hypothesis_id))
    except search.Refused as refused:
        return refuse(str(refused))
    return {
        "ok": commit["confirm"]["status"] == "held",
        "node_id": commit["node_id"],
        "confirm": {k: v for k, v in commit["confirm"].items() if k != "released"},
        "next": "the confirm result waits sealed in the envelope; the unseal releases it with the "
        "locked results. It is computed once and never changes a verdict or a claim.",
    }


def search_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "try_approach",
                "Before the unseal, try one analysis approach for a hypothesis. The runner runs "
                "your code in the sandbox on the exploration rows only (never the confirmation "
                "rows) and scores it by k-fold cross-validation: the held-out loss of the outcome "
                "model and of the exposure model, the share of held-out exposure probabilities "
                "outside the overlap bounds and the weighted covariate imbalance. You get those "
                "diagnostics, never an estimate. An error comes back as its type, line and "
                "phase: debug it with parent_id. The settings cap the approaches, the debug "
                "tries per approach and the rows below which none is scored. The locked "
                "programs still run on the confirmation rows as planned; an approach changes no "
                "verdict. Try a few different model classes or handling of the covariates, "
                "compare them in the object search, then commit_approach.",
                TryArgs,
                _try,
                mutates=True,
            ),
            TRY.name,
        ),
        HarnessTool(
            Tool(
                "commit_approach",
                "Commit the best approach of a hypothesis and confirm it once. Code picks the "
                "approach by the rule: it must score, fit every fold and stay inside the overlap "
                "and balance bounds; then the lowest held-out outcome loss wins, and a loss within "
                "the tolerance of the best is a tie the earliest approach wins. The rule reads no "
                "estimate and no p-value. The Platform records the commit (the node and the hash "
                "of its code), and the confirm run reads the confirmation rows once, for that "
                "code only. Its result stays sealed until the unseal and is reported as computed "
                "once, next to the locked result, which it never replaces. A failed confirm "
                "spends its commit.",
                CommitArgs,
                _commit,
                mutates=True,
            ),
            COMMIT.name,
        ),
    ]
