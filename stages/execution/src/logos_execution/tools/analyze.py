"""analyze and run_locked: the Engineer's own analyses on the exploration rows, and the choice of
what runs once on the confirmation rows.

``analyze`` runs analysis code the Engineer wrote (or, in an explore round, the plan's program
through the registry) on the exploration rows and returns what the runner gave: the held-out
diagnostics and the estimate there. An estimate on those rows is exploratory by construction, so
nothing of it is a verdict. ``run_locked`` puts one result on the confirmation rows into the
Platform's envelope: the Engineer picks the approach it analysed (code ranks none), or asks again
for a locked program whose first computation failed. Both keep the code's id of the computation in
the trace (``observe``)."""

from __future__ import annotations

from typing import Any

from logos_engine import Tool, observe
from logos_engine.context import RunContext
from logos_engine.harness import Actor, Workspace
from pydantic import BaseModel, Field

from logos_execution import explore, programs, rewrite, search, tree
from logos_execution.tools.common import number_refusal, refuse
from logos_execution.workspace import limits_of, mapping, plan_of, put, sealed


class AnalyzeArgs(BaseModel):
    hypothesis_id: str
    code: str | None = Field(
        None,
        max_length=200_000,
        description="Analysis code. "
        + search.CODE_CONTRACT
        + " Leave it out, in an explore round only, to run the plan's program of the hypothesis "
        "on the exploration rows through the registry.",
    )
    fork: str | None = Field(
        None,
        description="Explore round only: the name of a comparison the plan holds for this "
        "hypothesis (a fork of the design stage, such as the unadjusted or the adjusted contrast) "
        "or the id of a rival whose test is a fork (H1.rival1). It runs as the plan locked it, on "
        "the same exploration rows as the plan's program, and joins the tree beside the program's "
        "node. Give no code.",
    )
    note: str = Field(
        "",
        max_length=400,
        description="One sentence on what this analysis does differently. It holds no number.",
    )
    estimand: str = Field(
        "",
        max_length=300,
        description="Own code in an explore round: say what the value your analyze returns is, "
        "as the term or contrast, its reference group and its population (for example the "
        "difference between the groups, or the slope inside one group). Code records the "
        "expression your analyze returns beside it, and the researcher reads both. It holds no "
        "number.",
    )
    parent_id: str | None = Field(
        None,
        description="The analysis this one repairs (its code failed) or improves. Leave it empty "
        "for a new analysis.",
    )
    extra_columns: list[str] = Field(
        default_factory=list,
        description="Columns of the table, beyond those of the main program, the code reads.",
    )
    researcher_line: str | None = Field(
        None,
        description="The subject (request id) of one of the researcher's requests (object search, "
        "researcher_approaches) that this code carries out. Try each such request once.",
    )


class RunLockedArgs(BaseModel):
    target: str = Field(
        description="An approach (its node id from analyze) to commit and run once on the "
        "confirmation rows, or the entry id of a locked program whose computation failed (its "
        "entry in the object envelope has an error) to compute and post again."
    )


def _before_unseal(ws: Workspace) -> str | None:
    if not sealed(ws):
        return (
            "the results are unsealed: an analysis on the exploration rows is made before the "
            "unseal; post_hoc runs a variant on the confirmation rows after it"
        )
    return None


def _in_search(ctx: RunContext, ws: Workspace, args: AnalyzeArgs) -> dict[str, Any]:
    """The analysis of a confirm round: a node of the approach table, with its estimate on the
    exploration rows."""
    if args.fork is not None:
        raise search.Refused(
            "a comparison of the plan runs on the exploration rows in an explore round only; in "
            "this round the locked comparisons run with the other programs"
        )
    if args.code is None:
        raise search.Refused(
            "write code: the plan's program already runs on the confirmation rows, and only an "
            "explore round runs it on the exploration rows"
        )
    if reason := search.available(ws):
        raise search.Refused(reason)
    node = search.run_node(
        ctx, ws, args.hypothesis_id, args.code, args.note, args.parent_id, args.researcher_line
    )
    if node["status"] == search.SCORED:
        try:
            search.explore_estimate(ctx, ws, node["node_id"])
        except search.Refused:
            raise
        except Exception as error:  # noqa: BLE001  # no estimate is a state of the node, not a stop
            found = search.state(ws)
            stored = next(n for n in found["nodes"] if n["node_id"] == node["node_id"])
            stored["exploration"] = {"status": search.ERROR, "reason": type(error).__name__}
            put(ws, search.KEY, found)
        node = search.node_of(ws, node["node_id"]) or node
    shown: dict[str, Any] = {
        "node_id": node["node_id"],
        "kind": node["kind"],
        "status": node["status"],
    }
    if node["status"] == search.SCORED:
        shown["diagnostics"] = node["diagnostics"]
        shown["inside_locked_bounds"] = search.eligible(node, limits_of(ws))
        shown["exploration"] = node.get("exploration")
        shown["next"] = (
            "compare with the object search; improve it, try another, or commit one with run_locked"
        )
    elif node["status"] == search.ERROR:
        shown["error"] = node["error"]
        shown["next"] = "debug it with parent_id set to this node, or start another analysis"
    elif node["status"] == search.BUSY:
        shown["next"] = "the sandbox was busy; code asks once more with your next call"
    elif node["status"] == search.TOO_FEW:
        shown["next"] = (
            "the exploration rows are too few to score an analysis; the locked programs stand alone"
        )
    else:
        shown["reason"] = node.get("reason")
    observe("analysis", [node["node_id"]])
    return shown


def _in_tree(ctx: RunContext, ws: Workspace, args: AnalyzeArgs) -> dict[str, Any]:
    """The analysis of an explore round: a node of the experiment tree."""
    shown = explore.analyze_node(
        ctx,
        ws,
        args.hypothesis_id,
        code=args.code,
        note=args.note,
        parent_id=args.parent_id,
        extra_columns=tuple(args.extra_columns),
        fork=args.fork,
        estimand=args.estimand,
    )
    observe("analysis", [shown["node_id"]])
    # an ``error`` key marks a failed call, so a node that ran carries none
    return {
        k: shown[k]
        for k in (
            "node_id",
            "kind",
            "status",
            "estimate",
            "quantity",
            "p_raw",
            "p_bh",
            "diagnostics",
            "error",
        )
        if k in shown and not (k == "error" and shown[k] is None)
    } | {
        **({"comparison_of": shown["parent_id"]} if args.fork and shown.get("parent_id") else {}),
        "next": "the adjusted p counts every test tried; use investigation to compare this result",
    }


def analyze_tool(ws: Workspace) -> Tool[Any]:
    def run(ctx: RunContext, args: AnalyzeArgs) -> dict[str, Any]:
        if reason := _before_unseal(ws):
            return refuse(reason)
        if ws.get("blind_end"):
            return refuse("the run ended before the unseal, so there is nothing to analyse")
        for said in (args.note, args.estimand):
            if said and (reason := number_refusal(ws, said)):
                return refuse(reason)
        try:
            if tree.explore_round(ws):
                return _in_tree(ctx, ws, args)
            return search.guarded(ctx, ws, lambda: _in_search(ctx, ws, args))
        except search.Refused as refused:
            return refuse(str(refused))

    return Tool(
        "analyze",
        "Run an analysis on the exploration rows only (never the confirmation rows) and get what "
        "the runner computed: the held-out diagnostics (outcome loss, exposure loss, overlap, "
        "balance) and the estimate on those rows. The estimate is exploratory: it changes no "
        "verdict and no claim, and the choice of what to confirm is yours. An error comes back as "
        "its type, line and phase: debug it with parent_id. Try analyses that differ in kind (the "
        "model class, the handling of the covariates), compare them in the object search or tree, "
        "and say in your note what each does differently. In an explore round fork names a "
        "comparison the plan holds, which runs on the same rows as the plan's program. In a "
        "confirm round the locked programs "
        "run on the confirmation rows as planned; run_locked puts an analysis of yours there too.",
        AnalyzeArgs,
        run,
        memo=False,
        mutates=True,
    )


def _rerun(ctx: RunContext, ws: Workspace, entry_id: str) -> dict[str, Any]:
    slot = programs.slot_of(plan_of(ws), entry_id)
    entry = mapping(ws, "envelope").get(slot.entry_id) or {}
    if "result_sha256" in entry:
        return refuse(f"{slot.entry_id} was posted: a posted result is final")
    if "error" not in entry:
        return refuse(f"{slot.entry_id} has no error to repair; nothing was computed or posted")
    reason = entry["error"]
    fresh = programs.compute_and_post(ctx, ws, slot, rerun=True)
    put(ws, "envelope", {**mapping(ws, "envelope"), slot.entry_id: fresh})
    programs.deviate(
        ws,
        f"rerun of {slot.entry_id}",
        f"rerun after a technical failure: {reason}",
        actor=Actor.code,
    )
    if "error" in fresh:
        return refuse(f"{slot.entry_id} failed again: {fresh['error']}")
    observe("computation", [slot.entry_id])
    return {"ok": True, "entry_id": slot.entry_id, "received_at": fresh.get("received_at")}


def _commit(ctx: RunContext, ws: Workspace, node_id: str) -> dict[str, Any]:
    commit = search.guarded(ctx, ws, lambda: search.commit_node(ctx, ws, node_id))
    observe("computation", [commit["confirm"].get("entry_id") or commit["entry_id"]])
    rewrite.second_computation(ctx, ws, commit["node_id"])
    computation, _ = search.second_computation_of(
        next(c for c in search.state(ws)["commits"] if c["node_id"] == commit["node_id"])
    )
    return {
        "ok": commit["confirm"]["status"] == "held",
        "node_id": commit["node_id"],
        "confirm": {k: v for k, v in commit["confirm"].items() if k != "released"},
        "second_computation": computation,
        "next": "the confirm result waits sealed in the envelope; the unseal releases it with the "
        "locked results and the second agent's, which are compared then. It never changes a "
        "verdict or a claim.",
    }


def run_locked_tool(ws: Workspace) -> Tool[Any]:
    def run(ctx: RunContext, args: RunLockedArgs) -> dict[str, Any]:
        if not sealed(ws):
            return refuse("the envelope is closed: a posted result is final")
        if ws.get("blind_end"):
            return refuse("the run ended before the unseal, so nothing is posted")
        plan = plan_of(ws)
        try:
            if programs.slot_of(plan, args.target) is not None:
                return _rerun(ctx, ws, args.target)
            if tree.explore_round(ws):
                return refuse("an explore round posts nothing to the envelope")
            if reason := search.available(ws):
                return refuse(reason)
            return _commit(ctx, ws, args.target)
        except search.Refused as refused:
            return refuse(str(refused))

    return Tool(
        "run_locked",
        "Put one computation on the confirmation rows into the Platform's envelope, sealed until "
        "the unseal. target is an approach you analysed (its node id): the Platform records the "
        "commit (the node and the hash of its code) and the code runs once on the confirmation "
        "rows. Its result is released with the others at the unseal and reported as computed "
        "once, next to the locked result, which it never replaces or changes. A failed confirm "
        "spends its commit. target may instead be the entry id of a locked program whose first "
        "computation failed (see the object envelope): it is computed and posted again. A posted "
        "result is final.",
        RunLockedArgs,
        run,
        memo=False,
        mutates=True,
    )
