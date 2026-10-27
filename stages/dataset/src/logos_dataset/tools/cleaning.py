"""Data checks and the cleaning recipe.

A check reports counts of failing rows, never the rows. The recipe fixes wrong values only: it
never cuts or selects rows and never cuts a value of a question variable; such a step is refused
and kept as a requirement for the analysis plan."""

from __future__ import annotations

from typing import Any, Literal

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import Actor, HarnessTool, current_workspace
from pydantic import BaseModel, Field, ValidationError

from logos_dataset import derived, tables
from logos_dataset.data.checks import DataCheck
from logos_dataset.data.recipe import (
    RecipeStep,
    apply_recipe,
    frame_hash,
    recipe_refusal,
    refusal_requirement,
)
from logos_dataset.tools.common import (
    check_entry,
    has_codebook,
    refuse,
    small_counts_hidden,
    unknown_columns,
)
from logos_dataset.workspace import (
    PRIMARY,
    anomalies_of,
    limits_of,
    put,
    roles_of,
)

PROPOSE_CHECK = ActionType(name="dataset.propose_check", group=ActionGroup.content_judgment)
WRITE_RECIPE_STEP = ActionType(name="dataset.write_recipe_step", group=ActionGroup.content_judgment)
RECORD_NO_RULE = ActionType(name="dataset.record_no_rule", group=ActionGroup.content_judgment)


# -- propose_check -----------------------------------------------------------------------------


class CheckArgs(BaseModel):
    kind: Literal["range", "levels", "not_greater", "unique", "not_missing"] = Field(
        description="range: params min and/or max; levels: params allowed (list); not_greater: "
        "two columns, the first must not exceed the second; unique: the column or columns "
        "identify rows; not_missing: the column has no empty cell."
    )
    columns: list[str] = Field(min_length=1)
    params: dict[str, Any] = Field(default_factory=dict)
    source_mark: Literal["file", "codebook", "model"] = Field(
        description="Where the rule comes from: the data file, a codebook, or your reading."
    )
    id: str | None = Field(None, description="A name for the check; the default is made from it.")


def _check_refusal(ctx: RunContext, args: CheckArgs) -> str | None:
    ws = current_workspace()
    frame = tables.read_table(ctx, PRIMARY)
    if absent := [c for c in args.columns if c not in frame.columns]:
        return f"these columns are not in the primary table: {', '.join(absent)}"
    if args.source_mark == "codebook" and not has_codebook(ws):
        return "no codebook was read for this dataset; use file or model as the source_mark"
    need = 2 if args.kind == "not_greater" else None
    if (need and len(args.columns) != need) or (
        args.kind in ("range", "levels", "not_missing") and len(args.columns) != 1
    ):
        return f"a {args.kind} check names {need or 'exactly one'} column(s)"
    if args.kind == "range" and not {"min", "max"} & set(args.params):
        return "a range check needs min and/or max in params"
    if args.kind == "levels" and not args.params.get("allowed"):
        return "a levels check needs a list allowed in params"
    return None


def _propose_check(ctx: RunContext, args: CheckArgs) -> dict[str, Any]:
    ws = current_workspace()
    if reason := _check_refusal(ctx, args):
        return refuse(reason)
    check_id = args.id or f"{args.kind}:{'+'.join(args.columns)}"
    taken = {c["id"] for c in (ws.get("data_checks") or {}).get("checks", [])}
    if check_id in taken:
        return refuse(f"a check named {check_id} exists; use another id")
    try:
        check = DataCheck(
            id=check_id,
            kind=args.kind,
            columns=args.columns,
            params=args.params,
            source_mark=args.source_mark,
        )
    except ValidationError as exc:
        return refuse(f"the check is not valid: {exc.errors()[0]['msg']}")
    derived.run_checks(ctx, ws, [*derived.proposed_checks(ws), check_entry(check, "proposed")])
    run = ws.get("data_checks")["runs"][check_id]
    shown = {k: run[k] for k in ("rows_checked", "failing", "below", "above", "status")}
    return {"ok": True, "check_id": check_id, **small_counts_hidden(shown, limits_of(ws).min_cell)}


# -- record_no_rule ------------------------------------------------------------------------------


class NoRuleArgs(BaseModel):
    kind: Literal["no_bound", "no_rule"] = Field(
        description="no_bound: one numeric question column has no valid range; no_rule: two "
        "numeric question columns that share a unit have no order rule."
    )
    columns: list[str] = Field(min_length=1, max_length=2)
    reason: str = Field(description="Why no such rule holds for the data.")


def _record_no_rule(ctx: RunContext, args: NoRuleArgs) -> dict[str, Any]:
    ws = current_workspace()
    if len(args.columns) != (1 if args.kind == "no_bound" else 2):
        return refuse(f"a {args.kind} entry names {1 if args.kind == 'no_bound' else 2} column(s)")
    if unknown := unknown_columns(ws, args.columns):
        return refuse(f"these columns are not in the dictionary: {', '.join(unknown)}")
    if not args.reason.strip():
        return refuse("say in reason why no rule holds")
    if args.kind == "no_bound":
        roles = roles_of(ws)
        if any(roles.get(c) in ("exposure", "outcome") for c in args.columns):
            return refuse(
                "a question variable needs a plausible range; values outside it become a plan "
                "requirement, not a cleaning step"
            )
    entry = {"kind": args.kind, "columns": args.columns, "reason": args.reason.strip()}
    kept = [
        w
        for w in ws.get("check_waivers") or []
        if not (w["kind"] == args.kind and set(w["columns"]) == set(args.columns))
    ]
    put(ws, "check_waivers", [*kept, entry], Actor.agent)
    return {"ok": True, "recorded": args.kind}


# -- write_recipe_step -------------------------------------------------------------------------


class StepArgs(BaseModel):
    kind: str = Field(
        description="set_missing_codes (codes), normalise_text, cast (type) or set_invalid_missing "
        "(check_id of a range or levels check on the column). Any other kind selects rows or "
        "cuts values and is refused."
    )
    column: str
    cites: str = Field(description="The id of the anomaly this step answers.")
    codes: list[str] = Field(default_factory=list)
    type: str | None = Field(None, description="int, float, string, category or datetime.")
    check_id: str | None = None


def _write_recipe_step(ctx: RunContext, args: StepArgs) -> dict[str, Any]:
    ws = current_workspace()
    frame = tables.read_table(ctx, PRIMARY)
    if args.column not in frame.columns:
        return refuse(f"{args.column} is not a column of the primary table")
    known = {a["id"] for a in anomalies_of(ws)}
    if args.cites not in known:
        return refuse(f"anomaly {args.cites} does not exist; the anomalies are: {sorted(known)}")
    step = RecipeStep(**args.model_dump())
    if reason := recipe_refusal(step, known, roles_of(ws)):
        requirement = refusal_requirement(step, reason)
        if requirement is None:
            return refuse(reason)
        stored = list(ws.get("plan_requirements") or [])
        if requirement.model_dump() not in stored:
            put(ws, "plan_requirements", [*stored, requirement.model_dump()], Actor.agent)
        return refuse(f"{reason}; recorded as a plan requirement")
    steps = [*derived.recipe_steps(ws), step]
    checks = {c.id: c for c in derived.all_checks(ws)}
    try:
        first = frame_hash(apply_recipe(frame, steps, checks))
        replayed = frame_hash(apply_recipe(frame, steps, checks))
    except (ValueError, KeyError, TypeError) as exc:
        return refuse(f"the step cannot be applied: {exc}")
    dumped = [s.model_dump(mode="json") for s in steps]
    put(
        ws,
        "cleaning_recipe",
        {
            "steps": dumped,
            "hash": first,
            "replayed_hash": replayed,
            "steps_digest": derived.digest(dumped),
            "rows": len(frame),
        },
    )
    derived.refresh_split(ctx, ws)
    return {"ok": True, "steps": len(steps), "replay_hash_equal": first == replayed}


def cleaning_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "propose_check",
                "Add an executable data check on the primary table (validity, consistency, "
                "uniqueness or completeness). Code runs it at once and returns the counts of "
                "failing rows; a failing check becomes an anomaly.",
                CheckArgs,
                _propose_check,
                mutates=True,
            ),
            PROPOSE_CHECK.name,
        ),
        HarnessTool(
            Tool(
                "record_no_rule",
                "Record that a numeric question column has no valid range (no_bound) or that two "
                "numeric question columns with the same unit have no order rule (no_rule), with "
                "the reason. Use it only when a bound or an order rule does not make sense for "
                "the data.",
                NoRuleArgs,
                _record_no_rule,
                mutates=True,
            ),
            RECORD_NO_RULE.name,
        ),
        HarnessTool(
            Tool(
                "write_recipe_step",
                "Add one reversible step to the cleaning recipe. It must cite an existing anomaly. "
                "Cleaning fixes wrong values only. A step that selects rows, or sets a value of "
                "a question variable (exposure or outcome) to missing, is refused and recorded as "
                "a requirement for the analysis plan.",
                StepArgs,
                _write_recipe_step,
                mutates=True,
            ),
            WRITE_RECIPE_STEP.name,
        ),
    ]
