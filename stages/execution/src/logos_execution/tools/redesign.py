"""redesign: one changed design of a main analysis, tested on the reserve rows after the unseal."""

from __future__ import annotations

from typing import Any

from logos_contract.artifacts import RowFilter
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import Workspace, load_views
from logos_tables.split import RESERVE as RESERVE_PART
from pydantic import BaseModel, Field

from logos_execution import handoff, names, programs, redesign
from logos_execution.data.subgroups import prior_tests
from logos_execution.data.tables import part_rows
from logos_execution.tools.common import (
    number_refusal,
    refuse,
    researcher_approval,
    sealed_refusal,
)
from logos_execution.workspace import (
    DataUnavailable,
    base_seed,
    card_for,
    held,
    limits_of,
    listing,
    lock_of,
    plan_of,
    put,
)


class RedesignArgs(BaseModel):
    hypothesis_id: str
    reason: str = Field(
        description="Why the changed design asks the question better, in plain words. It may "
        "hold no number except in a plan identifier such as H1."
    )
    covariates: list[str] | None = Field(None, description="Replaces the covariates when given.")
    population: list[RowFilter] | None = Field(
        None, description="Replaces the population filters when given."
    )


def _redesign(ctx: RunContext, ws: Workspace, args: RedesignArgs) -> dict[str, Any]:
    if reason := sealed_refusal(ws):
        return refuse(reason)
    limits, plan = limits_of(ws), plan_of(ws)
    done = listing(ws, "redesigns")
    if len(done) >= limits.redesigns_on_reserve:
        return refuse(
            f"the settings allow {limits.redesigns_on_reserve} redesign(s) of a run, and the run "
            f"has made {len(done)}; the reserve rows are used up for redesigns"
        )
    hypothesis = next((h for h in plan.hypotheses if h["id"] == args.hypothesis_id), None)
    if hypothesis is None:
        return refuse(f"{args.hypothesis_id} is not a hypothesis of the plan")
    if args.covariates is None and args.population is None:
        return refuse(
            "change the covariates or the population; a redesign that changes nothing is the plan"
        )
    if not args.reason.strip():
        return refuse("give the reason in words")
    if reason := number_refusal(ws, args.reason):
        return refuse(reason)
    direction = redesign.rule_direction(hypothesis["decision_rule"])
    if direction not in redesign.DIRECTIONS:
        return refuse(
            f"the decision rule of {args.hypothesis_id} states no direction a reserve test can "
            "read, so it cannot be redesigned"
        )
    changed = ", ".join(
        part
        for part in (
            f"covariates {args.covariates}" if args.covariates is not None else "",
            "a changed population" if args.population is not None else "",
        )
        if part
    )
    if declined := researcher_approval(
        ctx,
        ws,
        "execution.redesign",
        f"test {args.hypothesis_id} again on the reserve rows with {changed}"
        if ws.ctx.language != "vi"
        else f"kiểm lại {args.hypothesis_id} trên các hàng dự trữ với {changed}",
        args.reason,
    ):
        return refuse(declined)
    main = programs.main_program(plan, args.hypothesis_id)
    update: dict[str, Any] = {
        "role": "exploratory",
        "experiment_id": f"{main.experiment_id}-redesign-{len(done) + 1}",
    }
    if args.covariates is not None:
        update["covariates"] = args.covariates
    if args.population is not None:
        update["population"] = args.population
    variant = main.model_copy(update=update)
    columns = [*variant.covariates, *(f.variable for f in variant.population)]
    try:
        data = held(ctx, ws)
        if not (data.labels == RESERVE_PART).any():
            return refuse("the split has no reserve rows; a redesign is tested on them only")
        card = card_for(ctx, ws, args.hypothesis_id, columns)
    except DataUnavailable as error:
        return refuse(str(error))
    prior = prior_tests(load_views(ctx), "reserve", lock_of(ws).split_digest)
    seed = base_seed(lock_of(ws)) + handoff.REDESIGN_OFFSET + len(done)
    test = redesign.try_variant(
        variant,
        card,
        data.primary,
        part_rows(data.labels, names.RESERVE),
        direction=direction,
        family=redesign.family_size(limits, prior),
        alpha=float(plan.family_structure.get("alpha", 0.05)),
        seed=seed,
        permutation_k=limits.permutation_k,
    )
    tier = test.pop("tier")
    entry = {
        "id": f"R{len(done) + 1}",
        "kind": redesign.KIND,
        "experiment_id": variant.experiment_id,
        "hypothesis_id": args.hypothesis_id,
        "rule_direction": direction,
        "direction": "negative" if direction == "<0" else "positive",
        "modifier": None,
        "level": None,
        "statement": args.reason.strip(),
        "change": args.model_dump(mode="json", include={"covariates", "population"}),
        "population": [f.model_dump(mode="json") for f in variant.population],
        "tier": tier,
        "iceman": None,
        "confirmation": {
            "part": names.RESERVE,
            "seed": seed,
            "test": test,
            "replication": None,
            "outcome": f"tier {tier}" if tier else f"not confirmed on the {names.RESERVE} rows",
        },
    }
    put(ws, "redesigns", [*done, entry])
    return {"ok": True, "label": "redesign, a candidate and never a verdict", **entry}


def redesign_tool(ws: Workspace) -> Tool[Any]:
    return Tool(
        "redesign",
        "Test one changed design of a main program (other covariates or population) on the "
        "reserve rows, after the unseal. It is a candidate with a tier from code and never a "
        "verdict. The settings cap the redesigns of a run; the reason may hold no number except "
        "in a plan identifier such as H1.",
        RedesignArgs,
        lambda ctx, args: _redesign(ctx, ws, args),
        memo=False,
        mutates=True,
    )
