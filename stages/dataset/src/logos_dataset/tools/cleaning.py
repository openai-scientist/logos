"""Data checks and the cleaning recipe.

A check reports counts of failing rows, never the rows. The recipe fixes wrong values only: it
never cuts or selects rows and never cuts a value of a question variable; such a step is refused
and kept as a requirement for the analysis plan."""

from __future__ import annotations

from typing import Any, Literal

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import Actor, HarnessTool, Workspace, current_workspace
from logos_tables.checks import DataCheck
from logos_tables.recipe import DROP_DUPLICATES, RecipeStep
from pydantic import BaseModel, Field, ValidationError

from logos_dataset import derived, tables
from logos_dataset.data.recipe import recipe_refusal, refusal_requirement
from logos_dataset.tools.common import (
    batch_outcome,
    check_entry,
    has_codebook,
    refusal_of,
    refuse,
    small_counts_hidden,
    unknown_columns,
)
from logos_dataset.workspace import (
    PRIMARY,
    anomalies_of,
    columns_of,
    limits_of,
    put,
    roles_of,
    row_of,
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
    if absent := [c for c in args.columns if c not in columns_of(ws)]:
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


class ChecksArgs(BaseModel):
    checks: list[CheckArgs] = Field(
        min_length=1,
        description="One entry per check. Send every check of the item in one call: each entry "
        "is checked on its own, the good ones are added and each refused one comes back with "
        "its reason.",
    )


def _check_label(args: CheckArgs) -> str:
    return args.id or f"{args.kind}:{'+'.join(args.columns)}"


def _propose_check(ctx: RunContext, args: ChecksArgs) -> dict[str, Any]:
    ws = current_workspace()
    taken = {c["id"] for c in (ws.get("data_checks") or {}).get("checks", [])}
    added: list[DataCheck] = []
    refused: list[dict[str, Any]] = []
    for entry in args.checks:
        check_id = _check_label(entry)
        if reason := _check_refusal(ctx, entry):
            refused.append(refusal_of(check_id, reason))
            continue
        if check_id in taken:
            refused.append(refusal_of(check_id, f"a check named {check_id} exists; use another id"))
            continue
        try:
            check = DataCheck(
                id=check_id,
                kind=entry.kind,
                columns=entry.columns,
                params=entry.params,
                source_mark=entry.source_mark,
            )
        except ValidationError as exc:
            refused.append(
                refusal_of(check_id, f"the check is not valid: {exc.errors()[0]['msg']}")
            )
            continue
        taken.add(check_id)
        added.append(check)
    accepted: list[dict[str, Any]] = []
    if added:
        derived.run_checks(
            ctx, ws, [*derived.proposed_checks(ws), *(check_entry(c, "proposed") for c in added)]
        )
        runs = ws.get("data_checks")["runs"]
        min_cell = limits_of(ws).min_cell
        for check in added:
            run = runs[check.id]
            shown = {k: run[k] for k in ("rows_checked", "failing", "below", "above", "status")}
            accepted.append({"check_id": check.id, **small_counts_hidden(shown, min_cell)})
    return batch_outcome(accepted, refused)


_SOURCES = {"file": "the data file", "codebook": "the codebook", "model": "the assistant's reading"}


def _check_line(entry: CheckArgs) -> str:
    cols = entry.columns
    params = entry.params
    match entry.kind:
        case "range":
            lo, hi = params.get("min"), params.get("max")
            if lo is not None and hi is not None:
                rule = f"valid from {lo} to {hi}"
            elif lo is not None:
                rule = f"valid from {lo} up"
            else:
                rule = f"valid up to {hi}"
        case "levels":
            rule = f"only these values: {', '.join(str(v) for v in params.get('allowed', []))}"
        case "not_greater":
            rule = f"must not exceed {cols[-1]}"
        case "unique":
            rule = "every value occurs once" if len(cols) == 1 else "the columns identify rows"
        case _:
            rule = "no empty cell"
    names = cols[0] if entry.kind != "unique" else " + ".join(cols)
    return f"{names}: {rule} (source: {_SOURCES[entry.source_mark]})"


def _describe_checks(args: ChecksArgs) -> str:
    return "\n".join(_check_line(entry) for entry in args.checks)


# -- record_no_rule ------------------------------------------------------------------------------


class NoRuleArgs(BaseModel):
    kind: Literal["no_bound", "no_unit"] = Field(
        description="no_bound: a numeric question column has no valid range; no_unit: a numeric "
        "column has no unit."
    )
    columns: list[str] = Field(min_length=1, max_length=1)
    reason: str = Field(description="Why no such rule holds for the data.")


class NoRulesArgs(BaseModel):
    entries: list[NoRuleArgs] = Field(
        min_length=1,
        description="One entry per column. Send every column of the item in one call: each entry "
        "is checked on its own, the good ones are recorded and each refused one comes back "
        "with its reason.",
    )


def _no_rule_refusal(ws: Any, args: NoRuleArgs) -> str | None:
    if unknown := unknown_columns(ws, args.columns):
        return f"these columns are not in the dictionary: {', '.join(unknown)}"
    if not args.reason.strip():
        return "say in reason why no rule holds"
    if args.kind == "no_bound":
        roles = roles_of(ws)
        if any(roles.get(c) in ("exposure", "outcome") for c in args.columns):
            return (
                "a question variable needs a plausible range; values outside it become a plan "
                "requirement, not a cleaning step"
            )
    return None


def _describe_no_rules(args: NoRulesArgs) -> str:
    what = {"no_bound": "has no valid range", "no_unit": "has no unit"}
    return "\n".join(
        f"{'+'.join(e.columns)}: {what[e.kind]} ({e.reason.strip()})" for e in args.entries
    )


def _record_no_rule(ctx: RunContext, args: NoRulesArgs) -> dict[str, Any]:
    ws = current_workspace()
    waivers = list(ws.get("check_waivers") or [])
    accepted: list[dict[str, Any]] = []
    refused: list[dict[str, Any]] = []
    for entry in args.entries:
        label = f"{entry.kind}:{'+'.join(entry.columns)}"
        if reason := _no_rule_refusal(ws, entry):
            refused.append(refusal_of(label, reason))
            continue
        waivers = [
            w
            for w in waivers
            if not (w["kind"] == entry.kind and set(w["columns"]) == set(entry.columns))
        ]
        waivers.append(
            {"kind": entry.kind, "columns": entry.columns, "reason": entry.reason.strip()}
        )
        accepted.append({"recorded": entry.kind, "columns": entry.columns})
    if accepted:
        put(ws, "check_waivers", waivers, Actor.agent)
    return batch_outcome(accepted, refused)


# -- write_recipe_step -------------------------------------------------------------------------


class StepArgs(BaseModel):
    kind: str = Field(
        description="set_missing_codes (codes), keep_word_as_level (codes: the words of the "
        "column that are answers, citing a token_as_missing anomaly), normalise_text, cast (type) "
        "or set_invalid_missing (check_id of a range or levels check on the column). Any other "
        "kind selects rows or cuts values and is refused. A step that would change a question "
        "variable (exposure or outcome) is refused and recorded as a plan requirement: that is how "
        "a plan requirement is written."
    )
    column: str
    cites: str = Field(description="The id of the anomaly this step answers.")
    codes: list[str] = Field(default_factory=list)
    type: str | None = Field(None, description="int, float, string, category or datetime.")
    check_id: str | None = None


def _describe_step(args: StepArgs) -> str:
    match args.kind:
        case "set_missing_codes":
            return f"Read {', '.join(args.codes)} as missing in {args.column}."
        case "keep_word_as_level":
            return f"Keep {', '.join(args.codes)} as an answer in {args.column}, not as missing."
        case "normalise_text":
            return f"Tidy the spelling and spacing of the text in {args.column}."
        case "cast":
            return f"Read {args.column} as {args.type or 'another type'}."
        case "set_invalid_missing":
            return f"Set the values of {args.column} that fail its check to missing."
        case _:
            return f"Change {args.column} in a way the cleaning recipe does not allow."


def _cut_refusal(ws: Workspace, args: StepArgs) -> str | None:
    """Why a cut would destroy a column: a key identifies rows, and a check that most rows fail
    shows a wrong rule, not wrong values."""
    if args.kind != "set_invalid_missing":
        return None
    if roles_of(ws).get(args.column) == "key":
        return f"{args.column} is a key: its values are never set to missing; correct the rule"
    run = ((ws.get("data_checks") or {}).get("runs") or {}).get(args.check_id or "") or {}
    if (run.get("failing") or 0) * 2 > (run.get("rows_checked") or 0) > 0:
        return f"most rows fail {args.check_id}: correct the rule instead of cutting the values"
    failing, checked = run.get("failing") or 0, run.get("rows_checked") or 0
    column = row_of(ws, args.column) or {}
    limits = limits_of(ws)
    numeric = column.get("type") == "numeric"
    share_max = limits.numeric_cut_share_max if numeric else limits.cut_share_max
    if checked and failing / checked > share_max:
        return (
            f"{args.check_id} would set {failing / checked:.0%} of the filled values of "
            f"{args.column} to missing, more than the {share_max:.0%} a rule may cut from a "
            f"{'numeric' if numeric else 'categorical'} column: the rule is probably wrong, so "
            "the values stay; correct the rule, or leave them as a finding"
        )
    return None


def _write_recipe_step(ctx: RunContext, args: StepArgs) -> dict[str, Any]:
    ws = current_workspace()
    if args.column not in columns_of(ws):
        return refuse(f"{args.column} is not a column of the primary table")
    by_id = {a["id"]: a for a in anomalies_of(ws)}
    known = set(by_id)
    if args.kind == DROP_DUPLICATES:
        return refuse("a duplicate is a finding for the researcher; cleaning never drops rows")
    if args.cites not in known:
        return refuse(f"anomaly {args.cites} does not exist; the anomalies are: {sorted(known)}")
    step = RecipeStep(**args.model_dump())
    if reason := recipe_refusal(step, known, roles_of(ws), by_id):
        requirement = refusal_requirement(step, reason)
        if requirement is None:
            return refuse(reason)
        stored = list(ws.get("plan_requirements") or [])
        if requirement.model_dump() not in stored:
            put(ws, "plan_requirements", [*stored, requirement.model_dump()], Actor.agent)
        kept = [s for s in derived.recipe_steps(ws) if not _same_step(s, step)]
        if len(kept) == len(derived.recipe_steps(ws)):
            return refuse(f"{reason}; recorded as a plan requirement")
        # The step was accepted while the column was not a question variable and the column
        # changed role since: the requirement now answers the anomaly, so the step leaves the
        # recipe.
        return _store_recipe(ctx, ws, kept, withdrawn=True)
    if reason := _cut_refusal(ws, args):
        return refuse(reason)
    return _store_recipe(ctx, ws, [*derived.recipe_steps(ws), step])


def _same_step(left: RecipeStep, right: RecipeStep) -> bool:
    return (left.kind, left.column, left.cites) == (right.kind, right.column, right.cites)


def _store_recipe(
    ctx: RunContext, ws: Workspace, steps: list[RecipeStep], withdrawn: bool = False
) -> dict[str, Any]:
    dumped = [s.model_dump(mode="json") for s in steps]
    checks = [c.model_dump(mode="json") for c in derived.all_checks(ws)]
    hashed = tables.ask_one(ctx, ws, PRIMARY, "recipe", steps=dumped, checks=checks)
    if "error" in hashed:
        return refuse(f"the step cannot be applied: {hashed['error']}")
    first, replayed = hashed["hash"], hashed["replayed_hash"]
    put(
        ws,
        "cleaning_recipe",
        {
            "steps": dumped,
            "hash": first,
            "replayed_hash": replayed,
            "steps_digest": derived.digest(dumped),
            "rows": hashed["rows"],
        },
    )
    derived.refresh_split(ctx, ws)
    result: dict[str, Any] = {
        "ok": True,
        "steps": len(steps),
        "replay_hash_equal": first == replayed,
    }
    if withdrawn:
        result["withdrawn"] = "the step left the recipe; the plan requirement answers the anomaly"
    return result


def cleaning_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "propose_check",
                "Add executable data checks on the primary table (validity, consistency, "
                "uniqueness or completeness), one entry per check. Send every check of the item "
                "in one call; the contract status names the columns left. Each entry is checked "
                "on its own: the accepted ones are added, each refused one comes back with its "
                "reason. Code runs the checks at once and returns the counts of failing rows; a "
                "failing check becomes an anomaly.",
                ChecksArgs,
                _propose_check,
                mutates=True,
            ),
            PROPOSE_CHECK.name,
            describe=_describe_checks,
        ),
        HarnessTool(
            Tool(
                "record_no_rule",
                "Record that a numeric question column has no valid range (no_bound) or that a "
                "numeric column has no unit (no_unit), with the reason, one entry per column. "
                "Send every column of the item in one call. Each entry is checked on its own: "
                "the accepted ones are recorded, each refused one comes back with its reason. "
                "Use an entry only when it makes sense for the data.",
                NoRulesArgs,
                _record_no_rule,
                mutates=True,
            ),
            RECORD_NO_RULE.name,
            describe=_describe_no_rules,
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
            describe=_describe_step,
        ),
    ]
