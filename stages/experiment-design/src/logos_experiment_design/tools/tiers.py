"""lock_covariates, rehearse and choose_model_form: the two tiers of the lock and the rehearsal
between them. The work is in ``tiered_lock.py``; these tools only call it and report what it
refused. None of them asks the researcher, so none needs an assumed answer."""

from __future__ import annotations

from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import HarnessTool, Workspace, current_workspace
from pydantic import BaseModel, Field

from logos_experiment_design import programs, tiered_lock
from logos_experiment_design.tools.common import first, refuse, unknown_hypothesis
from logos_experiment_design.workspace import hypotheses_of, mapping

LOCK_COVARIATES = ActionType(
    name="experiment_design.lock_covariates", group=ActionGroup.object_drafting
)
REHEARSE = ActionType(name="experiment_design.rehearse", group=ActionGroup.read_compute)
CHOOSE_MODEL_FORM = ActionType(
    name="experiment_design.choose_model_form", group=ActionGroup.content_judgment
)


class LockCovariatesArgs(BaseModel):
    pass


class RehearseArgs(BaseModel):
    hypothesis_ids: list[str] = Field(
        default_factory=list, description="Hypotheses to rehearse; none means all of them."
    )
    within: list[str] = Field(
        default_factory=list,
        description="Columns of the twin whose groups keep the exposure shuffle inside them, such "
        "as the analysis unit or a stratum; none shuffles among all rows.",
    )


class ModelFormArgs(BaseModel):
    hypothesis_id: str
    family: str = Field(
        description="A family from the menu that estimates the same effect measure as the program."
    )


def tiers_pending(ws: Workspace) -> str | None:
    """Why the plan cannot be locked yet for want of a tier: the covariate set is not locked, or a
    hypothesis has no rehearsal of its current program under the locked covariates."""
    if not tiered_lock.tier_one_done(ws):
        return (
            "the covariate set is not locked: call lock_covariates, then rehearse, then "
            "lock_plan (choose_model_form is optional)"
        )
    sha = ws.get(tiered_lock.COVARIATE_LOCK)["sha256"]
    shown = mapping(ws, tiered_lock.REHEARSALS)
    stale = []
    for h in hypotheses_of(ws):
        program, found = programs.current(ws, h["id"]), shown.get(h["id"])
        if (
            program is None
            or found is None
            or found["program_sha256"] != programs.sha(program)
            or found["covariates_sha256"] != sha
        ):
            stale.append(h["id"])
    if stale:
        return (
            f"{', '.join(stale)}: no rehearsal of the current program: call rehearse, then "
            "lock_plan"
        )
    return None


def _lock_covariates(ctx: RunContext, args: LockCovariatesArgs) -> dict[str, Any]:
    found = tiered_lock.lock_covariates(current_workspace())
    if isinstance(found, str):
        return refuse(found)
    return {"ok": True, "covariates": found}


def _summary(found: dict[str, Any]) -> dict[str, Any]:
    keys = ("permutations", "ran", "failed", "failures", "rejection_rate", "alpha", "misfit")
    return {key: found[key] for key in keys}


def _rehearse(ctx: RunContext, args: RehearseArgs) -> dict[str, Any]:
    ws = current_workspace()
    ids = args.hypothesis_ids or [h["id"] for h in hypotheses_of(ws)]
    for hid in ids:
        if reason := unknown_hypothesis(ws, hid):
            return refuse(reason)
    done: dict[str, Any] = {}
    refused: list[str] = []
    for hid in ids:
        found = tiered_lock.rehearse(ws, hid, args.within)
        if isinstance(found, str):
            refused.append(found)
        else:
            done[hid] = _summary(found)
    if not done:
        return refuse(first(list(dict.fromkeys(refused))))
    return {"ok": not refused, "rehearsed": done, "refused": refused}


def _choose(ctx: RunContext, args: ModelFormArgs) -> dict[str, Any]:
    ws = current_workspace()
    if reason := unknown_hypothesis(ws, args.hypothesis_id):
        return refuse(reason)
    if reason := tiered_lock.choose_model_form(ws, args.hypothesis_id, args.family):
        return refuse(reason)
    return {"ok": True, "hypothesis_id": args.hypothesis_id, "family": args.family}


def tier_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "lock_covariates",
                "Tier 1 of the lock: pin the covariate set of every hypothesis as the programs "
                "hold it now. Call it after run_diagnosis. A covariate change after it is a "
                "problem that blocks lock_plan until you call it again.",
                LockCovariatesArgs,
                _lock_covariates,
                mutates=True,
            ),
            LOCK_COVARIATES.name,
        ),
        HarnessTool(
            Tool(
                "rehearse",
                "Run the program of each hypothesis on its twin many times with the exposure "
                "shuffled, so no relation is left. It shows whether the program computes and "
                "whether its test rejects too often under no relation (misfit); it never gives an "
                "estimate. Refused before lock_covariates.",
                RehearseArgs,
                _rehearse,
                mutates=True,
            ),
            REHEARSE.name,
        ),
        HarnessTool(
            Tool(
                "choose_model_form",
                "Tier 2 of the lock: pick the model family of one hypothesis from the menu of "
                "families that estimate its effect measure. Refused before lock_covariates, before "
                "a rehearsal of the current program, and for a family off the menu; the program "
                "must then use the family (set_program, then rehearse again).",
                ModelFormArgs,
                _choose,
                mutates=True,
            ),
            CHOOSE_MODEL_FORM.name,
        ),
    ]
