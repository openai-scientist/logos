"""post_hoc and deviate: the analyses nobody planned, kept apart from the plan, and the
researcher-approved record of every departure from it."""

from __future__ import annotations

from typing import Any

from logos_contract.artifacts import RowFilter
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import Actor, Workspace
from pydantic import BaseModel, Field

from logos_execution import handoff, names, programs
from logos_execution.data.results import program_result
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


class PostHocArgs(BaseModel):
    hypothesis_id: str
    reason: str = Field(
        description="Why the variant is worth looking at, in plain words. It may hold no number "
        "except in a plan identifier such as H1."
    )
    covariates: list[str] | None = Field(None, description="Replaces the covariates when given.")
    population: list[RowFilter] | None = Field(
        None, description="Replaces the population filters when given."
    )


def _post_hoc(ctx: RunContext, ws: Workspace, args: PostHocArgs) -> dict[str, Any]:
    if reason := sealed_refusal(ws):
        return refuse(reason)
    plan = plan_of(ws)
    if not any(h["id"] == args.hypothesis_id for h in plan.hypotheses):
        return refuse(f"{args.hypothesis_id} is not a hypothesis of the plan")
    if args.covariates is None and args.population is None:
        return refuse(
            "change the covariates or the population; a variant that changes nothing is the plan"
        )
    if not args.reason.strip():
        return refuse("give the reason in words")
    if reason := number_refusal(ws, args.reason):
        return refuse(reason)
    main = programs.main_program(plan, args.hypothesis_id)
    done = listing(ws, "post_hoc")
    update: dict[str, Any] = {"role": "exploratory"}
    if args.covariates is not None:
        update["covariates"] = args.covariates
    if args.population is not None:
        update["population"] = args.population
    update["experiment_id"] = f"{main.experiment_id}-post-hoc-{len(done) + 1}"
    variant = main.model_copy(update=update)
    columns = [*variant.covariates, *(f.variable for f in variant.population)]
    seed = base_seed(lock_of(ws)) + handoff.POST_HOC_OFFSET + len(done)
    try:
        data = held(ctx, ws)
        card = card_for(ctx, ws, args.hypothesis_id, columns)
    except DataUnavailable as error:
        return refuse(str(error))
    result = program_result(
        variant,
        card,
        data.primary,
        part_rows(data.labels, names.CONFIRMATION),
        seed,
        limits_of(ws).permutation_k,
        kind="post_hoc",
    )
    result.pop("seconds")
    entry = {
        "experiment_id": variant.experiment_id,
        "hypothesis_id": args.hypothesis_id,
        "reason": args.reason.strip(),
        "change": args.model_dump(mode="json", include={"covariates", "population"}),
        "seed": seed,
        "result": result,
    }
    put(ws, "post_hoc", [*done, entry])
    return {"ok": True, "label": "post hoc", **entry}


class DeviateArgs(BaseModel):
    what: str = Field(
        description="What departs from the locked plan. It may hold no number except in a plan "
        "identifier such as H1."
    )
    why: str = Field(
        description="Why, in plain words. It may hold no number except in a plan identifier "
        "such as H1."
    )


def _deviate(ctx: RunContext, ws: Workspace, args: DeviateArgs) -> dict[str, Any]:
    if not args.what.strip() or not args.why.strip():
        return refuse("say what departs from the plan and why")
    for text in (args.what, args.why):
        if reason := number_refusal(ws, text):
            return refuse(reason)
    what, why = args.what.strip(), args.why.strip()
    if declined := researcher_approval(ctx, ws, "execution.deviate", what, why):
        programs.deviate(ws, what, why, actor=Actor.agent, approval="not approved")
        return refuse(declined)
    programs.deviate(ws, what, why, actor=Actor.agent, approval="approved by the researcher")
    return {"ok": True}


def post_hoc_tool(ws: Workspace) -> Tool[Any]:
    return Tool(
        "post_hoc",
        "Run a variant of a main program (other covariates or population) on the confirmation "
        "part, after the unseal. It is labelled post hoc and is never a verdict or a record. The "
        "reason may hold no number except in a plan identifier such as H1; numbers come from "
        "code.",
        PostHocArgs,
        lambda ctx, args: _post_hoc(ctx, ws, args),
        memo=False,
        mutates=True,
    )


def deviate_tool(ws: Workspace) -> Tool[Any]:
    return Tool(
        "deviate",
        "Record a departure from the locked plan that changes what the locked analysis confirms. "
        "The researcher is asked first: the record is yours, with their answer beside it, and "
        "without their approval it is kept as not approved and nothing new runs from it. A change "
        "that touches only the exploration or a post hoc look needs no departure. "
        "The text may hold no number except in a plan identifier such as H1; numbers come from "
        "code.",
        DeviateArgs,
        lambda ctx, args: _deviate(ctx, ws, args),
        mutates=True,
    )
