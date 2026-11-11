"""Data checks and the cleaning recipe.

A check reports counts of failing rows, never the rows. The recipe fixes wrong values only, and
only a rule the researcher confirmed can make it cut one: a statistical doubt keeps the value and
is analysed both ways later, a rule from a codebook does the same until the researcher confirms
it, and a rule only a model states stays a finding. The recipe
never selects rows and never cuts a value of a question variable; a rule that rules such values
out is recorded for the analysis plan with ``record_requirement``."""

from __future__ import annotations

from typing import Any, Literal

from logos_contract import TableRecipe
from logos_contract.actions import ActionGroup, ActionType, Level
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import Actor, HarnessTool, Workspace, answered_by, current_workspace
from logos_tables.checks import DataCheck, level_text
from logos_tables.masks import TOKEN_ANOMALY
from logos_tables.quality import names_small, suppress_together
from logos_tables.recipe import DROP_DUPLICATES, KEEP_WORD, RecipeStep
from pydantic import BaseModel, Field, ValidationError

from logos_dataset import derived, documents
from logos_dataset.data.recipe import (
    CUT_BY,
    QUESTION_REASON,
    RULE_REASON,
    SUSPECT_CODE,
    WORD_REASON,
    PlanRequirement,
    named_values,
    no_authority,
    recipe_refusal,
)
from logos_dataset.tools.common import (
    OWNED_RULE,
    UNBACKED_MARKS,
    batch_outcome,
    check_name_refusal,
    has_codebook,
    numeric_columns,
    owned_by_researcher,
    refusal_of,
    refuse,
    rule_refusal,
    unknown_columns,
    wide_rule_refusal,
)
from logos_dataset.words import close_columns, open_words
from logos_dataset.workspace import (
    anomalies_of,
    columns_of,
    dictionary_of,
    limits_of,
    put,
    roles_of,
    short_list,
)

PROPOSE_CHECK = ActionType(name="dataset.propose_check", group=ActionGroup.content_judgment)
WRITE_RECIPE_STEP = ActionType(name="dataset.write_recipe_step", group=ActionGroup.content_judgment)
REPLACE_CHECK = ActionType(name="dataset.replace_check", group=ActionGroup.content_judgment)
RECORD_NO_RULE = ActionType(name="dataset.record_no_rule", group=ActionGroup.content_judgment)
RECORD_REQUIREMENT = ActionType(
    name="dataset.record_requirement", group=ActionGroup.content_judgment
)
CONFIRM_RULE = ActionType(
    name="dataset.confirm_rule", group=ActionGroup.content_judgment, floor=Level.must_ask
)
ANSWER_WORD = ActionType(
    name="dataset.answer_word", group=ActionGroup.content_judgment, floor=Level.must_ask
)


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
        description="Where the rule comes from: the data file, a codebook, or your reading. No "
        "mark cuts a value by itself: only a rule the researcher confirms with confirm_rule can."
    )
    quote: str | None = Field(
        None,
        description="With source_mark codebook: the exact passage of the documentation that "
        "states this rule, copied from read_document.",
    )
    id: str | None = Field(
        None,
        description="A name for the check; the default is made from it. A name code uses for its "
        "own checks (positivity, floor_ceiling, near_copy...) is refused.",
    )


def _stated_rule(args: CheckArgs) -> dict[str, Any]:
    """The values a quote of the check must state: a range its bounds, levels every level."""
    low, high, levels = None, None, None
    if args.kind == "range":
        low, high = (
            b if _is_number(b) else None for b in (args.params.get("min"), args.params.get("max"))
        )
    if args.kind == "levels":
        allowed = args.params.get("allowed") or []
        levels = allowed if isinstance(allowed, list) else [allowed]
    return {"low": low, "high": high, "levels": levels}


def _quote_refusal(ctx: RunContext, ws: Any, args: CheckArgs) -> str | None:
    """Why the quote does not back the check."""
    return documents.quote_refusal(
        ws, args.quote, ctx.settings.quote_min_chars, **_stated_rule(args)
    )


def _proposed_entry(ws: Any, check: DataCheck, quote: str | None) -> dict[str, Any]:
    """The workspace entry of a proposed check; a codebook rule keeps the passage it stands on."""
    entry = derived.check_entry(check, "proposed")
    return (
        {**entry, "evidence": documents.evidence_of(ws, quote or "")}
        if check.source_mark == "codebook"
        else entry
    )


def _about_its_columns(ctx: RunContext, args: CheckArgs) -> tuple[CheckArgs, str | None]:
    """The entry as it stands. A real passage that does not state the rule of every column of the
    check cannot back it, so the check is the model's, and the note says so; every other quote
    problem is refused by ``_check_refusal``."""
    ws = current_workspace()
    if args.source_mark != "codebook" or not has_codebook(ws) or _quote_refusal(ctx, ws, args):
        return args, None
    what = "the check stays marked model and cuts nothing"
    note = documents.rule_note(ws, args.quote or "", args.columns, what, **_stated_rule(args))
    if note is None:
        return args, None
    return args.model_copy(update={"source_mark": "model", "quote": None}), note


def _check_refusal(ctx: RunContext, args: CheckArgs) -> str | None:
    ws = current_workspace()
    if absent := [c for c in args.columns if c not in columns_of(ws)]:
        return f"these columns are not in the primary table: {', '.join(absent)}"
    if args.source_mark == "codebook" and not has_codebook(ws):
        return "no codebook was read for this dataset; use file or model as the source_mark"
    if args.source_mark == "codebook" and (reason := _quote_refusal(ctx, ws, args)):
        return reason
    need = 2 if args.kind == "not_greater" else None
    if (need and len(args.columns) != need) or (
        args.kind in ("range", "levels", "not_missing") and len(args.columns) != 1
    ):
        return f"a {args.kind} check names {need or 'exactly one'} column(s)"
    if args.kind == "range":
        low, high = (args.params.get(k) for k in ("min", "max"))
        if low is None and high is None:
            return "a range check needs min and/or max in params"
        if not all(b is None or _is_number(b) for b in (low, high)):
            return "the min and max of a range check are numbers"
        return rule_refusal(ws, args.columns[0], args.source_mark, low=low, high=high)
    if args.kind == "levels":
        allowed = args.params.get("allowed")
        if not allowed or not isinstance(allowed, list):
            return "a levels check needs a list allowed in params"
        return rule_refusal(ws, args.columns[0], args.source_mark, levels=allowed)
    return None


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


class ChecksArgs(BaseModel):
    checks: list[CheckArgs] = Field(
        min_length=1,
        description="One entry per check. Send every check of the item in one call: each entry "
        "is checked on its own, the good ones are added and each refused one comes back with "
        "its reason.",
    )


NO_ROW_READ = (
    "this check reads no row of its column (a range on a text or date column, say), so it covers "
    "nothing and is not kept; a categorical column takes a levels check"
)


def _check_label(args: CheckArgs) -> str:
    return args.id or f"{args.kind}:{'+'.join(args.columns)}"


def _propose_check(ctx: RunContext, args: ChecksArgs) -> dict[str, Any]:
    ws = current_workspace()
    taken = {c["id"] for c in (ws.get("data_checks") or {}).get("checks", [])}
    added: list[DataCheck] = []
    refused: list[dict[str, Any]] = []
    quotes: dict[str, str | None] = {}
    notes: dict[str, str] = {}
    for entry in args.checks:
        check_id = _check_label(entry)
        entry, note = _about_its_columns(ctx, entry)  # noqa: PLW2901
        if note:
            notes[check_id] = note
        if reason := _check_refusal(ctx, entry):
            refused.append(refusal_of(check_id, reason))
            continue
        if reason := check_name_refusal(entry.id):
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
        quotes[check_id] = entry.quote
    accepted: list[dict[str, Any]] = []
    if added:
        kept = derived.proposed_checks(ws)
        derived.run_checks(ctx, ws, [*kept, *(_proposed_entry(ws, c, quotes[c.id]) for c in added)])
        runs = ws.get("data_checks")["runs"]
        # A check that reads no row covers nothing, and an unbacked rule that most rows fail is
        # far likelier wrong than the values: neither is kept.
        dropped = {c.id: reason for c in added if (reason := _unkept(ws, c, runs[c.id]))}
        if dropped:
            added = [c for c in added if c.id not in dropped]
            derived.run_checks(
                ctx, ws, [*kept, *(_proposed_entry(ws, c, quotes[c.id]) for c in added)]
            )
            runs = ws.get("data_checks")["runs"]
            refused.extend(
                refusal_of(i, f"{notes[i]}; {reason}" if i in notes else reason)
                for i, reason in dropped.items()
            )
        min_cell = limits_of(ws).min_cell
        for check in added:
            run = runs[check.id]
            accepted.append(
                {
                    "check_id": check.id,
                    **shown_run(run, min_cell),
                    **({"note": notes[check.id]} if check.id in notes else {}),
                }
            )
    return batch_outcome(accepted, refused)


def _unkept(ws: Workspace, check: DataCheck, run: dict[str, Any]) -> str | None:
    """Why ``check`` is not kept after its ``run``: it reads no row, or it is a rule no passage
    backs and fails on more than ``check_fail_share_max`` of the rows it reads."""
    if run.get("rows_checked") == 0:
        return NO_ROW_READ
    if check.source_mark in UNBACKED_MARKS and (held := derived.wide_count(ws, run)):
        return wide_rule_refusal(held, check.source_mark)
    return None


def shown_run(run: dict[str, Any], min_cell: int) -> dict[str, Any]:
    """The counts of a check run the agent sees: those that name no small count, by themselves or
    by subtraction."""
    return suppress_together(
        {k: run.get(k) for k in ("rows_checked", "failing", "below", "above", "status")}, min_cell
    )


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


# -- replace_check -------------------------------------------------------------------------------


class ReplaceCheckArgs(BaseModel):
    replaces: str = Field(description="The id of the check to replace, one you proposed.")
    check: CheckArgs = Field(
        description="The corrected check. Leave its id empty to get a new one; an id in use is "
        "refused."
    )


def _fresh_id(label: str, taken: set[str]) -> str:
    """``label``, or ``label`` with the first free number, so a corrected check keeps its name."""
    number, name = 1, label
    while name in taken:
        number += 1
        name = f"{label}#{number}"
    return name


def _replace_check(ctx: RunContext, args: ReplaceCheckArgs) -> dict[str, Any]:
    ws = current_workspace()
    old = next((c for c in derived.proposed_checks(ws) if c["id"] == args.replaces), None)
    if old is None:
        live = (ws.get("data_checks") or {}).get("checks", [])
        if any(c["id"] == args.replaces for c in live):
            return refuse(
                f"{args.replaces} comes from the dictionary: only a check you proposed can be "
                "replaced; change its dictionary row instead"
            )
        return refuse(f"there is no check named {args.replaces}")
    if answered_by() != "researcher" and owned_by_researcher(ws, old):
        return refuse(f"{args.replaces}: {OWNED_RULE}")
    entry, note = _about_its_columns(ctx, args.check)
    if reason := _check_refusal(ctx, entry):
        return refuse(reason)
    stated = {k: v for k, v in old["params"].items() if k != "delimiter"}  # code adds a delimiter
    if (entry.kind, entry.columns, entry.params) == (old["kind"], old["columns"], stated):
        return refuse(f"the new check states the same rule as {args.replaces}: change the rule")
    if reason := check_name_refusal(entry.id):
        return refuse(reason)
    taken = {c.id for c in derived.all_checks(ws)}
    if entry.id and entry.id in taken:
        return refuse(f"a check named {entry.id} exists; use another id")
    try:
        check = DataCheck(
            id=entry.id or _fresh_id(_check_label(entry), taken),
            kind=entry.kind,
            columns=entry.columns,
            params=entry.params,
            source_mark=entry.source_mark,
        )
    except ValidationError as exc:
        return refuse(f"the check is not valid: {exc.errors()[0]['msg']}")
    new = _proposed_entry(ws, check, entry.quote)
    if reason := _unkept(ws, check, derived.trial_runs(ctx, ws, [new])[check.id]):
        return refuse(f"{note}; {reason}" if note else reason)
    kept = [c for c in derived.proposed_checks(ws) if c["id"] != args.replaces]
    steps = len(derived.recipe_steps(ws))
    derived.run_checks(ctx, ws, [*kept, new])
    run = ws.get("data_checks")["runs"][check.id]
    left = steps - len(derived.recipe_steps(ws))
    return {
        "ok": True,
        "replaced": args.replaces,
        "check_id": check.id,
        **shown_run(run, limits_of(ws).min_cell),
        **({"note": note} if note else {}),
        **(
            {"withdrawn": f"{left} recipe step(s) that cut by {args.replaces} left the recipe"}
            if left
            else {}
        ),
    }


def _describe_replace(args: ReplaceCheckArgs) -> str:
    return f"Replace the check {args.replaces}. {_check_line(args.check)}"


# -- record_no_rule ------------------------------------------------------------------------------


class NoRuleArgs(BaseModel):
    kind: Literal["no_bound", "no_unit"] = Field(
        description="no_bound: a numeric covariate has no valid range (a question variable needs "
        "one and is refused); no_unit: a numeric column has no unit."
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
                "a question variable needs a plausible range; values outside it stay in the table"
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
        description="set_missing_codes (codes: exactly the word of the token_as_missing anomaly "
        "or the value of the suspect_code anomaly it cites), keep_word_as_level (only the "
        "researcher can keep a word: ask with answer_word), normalise_text, cast "
        "(type) or set_invalid_missing (check_id of a range or levels check on the column, citing "
        "its validity anomaly). Any other "
        "kind selects rows or cuts values and is refused. A set_missing_codes, cast or "
        "set_invalid_missing step on a question variable (exposure or outcome) is refused: "
        "answer its anomaly with record_requirement."
    )
    column: str
    cites: str = Field(description="The id of the anomaly this step answers.")
    codes: list[str] = Field(default_factory=list)
    type: str | None = Field(None, description="int, float, string, category or datetime.")
    check_id: str | None = None
    withdraw: bool = Field(
        False,
        description="true takes this step out of the recipe instead of adding it: send the step "
        "as it stands in the recipe. Only a cast, a set_missing_codes step for a "
        "token_as_missing word, a step the stage now refuses and a step whose rule changed can "
        "be withdrawn.",
    )


def _after_withdrawal(kind: str, cited: dict[str, Any]) -> str:
    """What is true of the cleaned table once a step of ``kind`` has left the recipe, in plain
    words: the file reader had already emptied the cells of a word read as missing, so taking its
    step back fills none of them."""
    if kind == "cast":
        return "The step leaves the recipe and the column keeps the type the file gave it."
    if kind == "set_invalid_missing" or (
        kind == "set_missing_codes" and cited.get("kind") == SUSPECT_CODE
    ):
        return "The step leaves the recipe and the values it set to missing are back."
    if kind == "set_missing_codes":
        return (
            "The step leaves the recipe. The cells of that word stay empty, as the file reader "
            "read them, until the word is kept as an answer."
        )
    if kind == KEEP_WORD:
        return "The step leaves the recipe and the cells of that word are empty again."
    return "The step leaves the recipe and the text reads as the file spells it."


def _describe_step(args: StepArgs) -> str:
    if not args.withdraw:
        return _step_line(args)
    by_id = {a["id"]: a for a in anomalies_of(current_workspace())}
    cited = by_id.get(args.cites, {})
    return (
        f"Take this step out of the cleaning recipe: {_step_line(args)} "
        f"{_after_withdrawal(args.kind, cited)}"
    )


def _step_line(args: StepArgs) -> str:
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


def _share_refusal(ws: Workspace, column: str, what: str, cut: int, filled: int) -> str | None:
    """Why a cut takes more of a column's filled values than a rule may."""
    limits = limits_of(ws)
    numeric = column in numeric_columns(ws)
    share_max = limits.numeric_cut_share_max if numeric else limits.cut_share_max
    if not filled or cut / filled <= share_max:
        return None
    said = "some" if names_small(cut, filled, limits.min_cell) else f"{cut / filled:.0%}"
    return (
        f"{what} would set {said} of the filled values of {column} to missing, more "
        f"than the {share_max:.0%} a rule may cut from a "
        f"{'numeric' if numeric else 'categorical'} column: the rule is probably wrong, so the "
        "values stay; correct the rule with replace_check, or leave them as a finding"
    )


def _suspect_code_refusal(ws: Workspace, args: StepArgs, value: str) -> str | None:
    """Why a suspect code cannot be cut: no standing rule the researcher confirmed rules it out, so
    it is a statistical doubt and the value stays."""
    backed = derived.rule_backs(ws, args.column, value)
    return None if backed else no_authority(args.cites, SUSPECT_CODE)


def _missing_code_cut_refusal(
    ctx: RunContext, ws: Workspace, args: StepArgs, step: RecipeStep
) -> str | None:
    """Why a missing-code step has no authority, would change nothing, or would cut more of the
    column than a rule may; the share is measured on the table, because a code names values, not a
    count. A word the file reader read as missing is empty already, so only a suspect code can name
    a value no cell holds."""
    cited = next(a for a in anomalies_of(ws) if a["id"] == args.cites)
    if cited["kind"] == SUSPECT_CODE:
        if reason := _suspect_code_refusal(ws, args, str(cited.get("value"))):
            return reason
        now, after = _filled_with_step(ctx, ws, step)
        if now is not None and now == after:
            return (
                f"no cell of {args.column} holds {', '.join(step.codes)}: the step would change "
                "nothing, so it is not kept"
            )
    before, then = _column_cut(ctx, ws, step)
    if before is None or then is None:
        return None
    what = f"reading {', '.join(args.codes)} as missing"
    return _share_refusal(ws, args.column, what, before - then, before)


def _cut_refusal(ctx: RunContext, ws: Workspace, args: StepArgs, step: RecipeStep) -> str | None:
    """Why a cut has no authority or would destroy a column: a check that no longer stands proves
    nothing, a rule only a model states is a reading, and a check that most rows fail shows a wrong
    rule, not wrong values."""
    if args.kind == "set_missing_codes":
        return _missing_code_cut_refusal(ctx, ws, args, step)
    if args.kind != "set_invalid_missing":
        return None
    stored = ws.get("data_checks") or {}
    run = (stored.get("runs") or {}).get(args.check_id or "")
    check = next((c for c in stored.get("checks", []) if c["id"] == args.check_id), None)
    if run is None or check is None:
        return (
            f"check {args.check_id} does not stand now: cite a check that was run and not replaced"
        )
    if check.get("source_mark") not in derived.CUT_SOURCES:
        return no_authority(args.cites, derived.PLAUSIBILITY)
    if (run.get("failing") or 0) * 2 > (run.get("rows_checked") or 0) > 0:
        return (
            f"most rows fail {args.check_id}: correct the rule with replace_check instead of "
            "cutting the values"
        )
    # The share is measured on the cleaned table: a word the recipe keeps as an answer is a value
    # there, and every step on the column counts.
    before, then = _column_cut(ctx, ws, step)
    if before is not None and then is not None:
        return _share_refusal(ws, args.column, str(args.check_id), before - then, before)
    failing, checked = run.get("failing") or 0, run.get("rows_checked") or 0
    return _share_refusal(ws, args.column, str(args.check_id), failing, checked)


_WITHDRAW_REFUSED_STEP = (
    "this step is in the recipe and the stage now refuses it: send it with withdraw true to take "
    "it out"
)
_STANDS = (
    "this step stands and stays in the recipe: a cut leaves the recipe when the rule it cuts by "
    "is corrected, and only a cast, a set_missing_codes step for a token_as_missing word, a step "
    "the stage now refuses and a step whose rule changed can be withdrawn"
)


def _on_no_rule(step: RecipeStep, cited: dict[str, Any]) -> bool:
    """Whether the step stands on no rule. A cast and a missing code for a word read as missing
    have none, so no correction of a rule can ever take them out."""
    return step.kind == "cast" or (
        step.kind == "set_missing_codes" and cited.get("kind") == TOKEN_ANOMALY
    )


def _withdraw_refusal(
    ws: Workspace, step: RecipeStep, by_id: dict[str, dict[str, Any]]
) -> str | None:
    """Why ``step`` cannot leave the recipe: it is not there, or it stands. What is judged is the
    step as the recipe holds it, not the spelling this call sent."""
    stored = next((s for s in derived.recipe_steps(ws) if _same_step(s, step)), None)
    if stored is None:
        return "this step is not in the recipe, so nothing is withdrawn: send it as it stands there"
    cited = by_id.get(stored.cites, {})
    refused_now = recipe_refusal(stored, set(by_id), roles_of(ws), by_id) is not None
    stale = any(_same_step(s, stored) for s in derived.stale_steps(ws))
    return None if refused_now or stale or _on_no_rule(stored, cited) else _STANDS


def withdraw_refusal(ws: Workspace, args: dict[str, Any]) -> str | None:
    """Why a withdrawal cannot happen; the guard asks it before the researcher is asked, so the
    decision log never records an approved removal that code then refuses."""
    if not args.get("withdraw"):
        return None
    step = RecipeStep(**{k: v for k, v in args.items() if k != "withdraw"})
    return _withdraw_refusal(ws, step, {a["id"]: a for a in anomalies_of(ws)})


def _withdraw_step(
    ctx: RunContext, ws: Workspace, step: RecipeStep, by_id: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """Take ``step`` out of the recipe, when it is there and nothing else may take it out."""
    if reason := _withdraw_refusal(ws, step, by_id):
        return refuse(reason)
    steps = derived.recipe_steps(ws)
    kept = [s for s in steps if not _same_step(s, step)]
    stored = next(s for s in steps if _same_step(s, step))
    cited = by_id.get(stored.cites, {})
    answer = (
        " Answer its anomaly again, with a step or with record_requirement."
        if cited.get("kind") in CUT_BY
        else ""
    )
    return _store_recipe(ctx, ws, kept, withdrawn=_after_withdrawal(stored.kind, cited) + answer)


def _write_recipe_step(ctx: RunContext, args: StepArgs) -> dict[str, Any]:
    ws = current_workspace()
    if args.column not in columns_of(ws):
        return refuse(f"{args.column} is not a column of the primary table")
    by_id = {a["id"]: a for a in anomalies_of(ws)}
    known = set(by_id)
    if args.kind == DROP_DUPLICATES:
        return refuse("a duplicate is a finding for the researcher; cleaning never drops rows")
    step = RecipeStep(**args.model_dump(exclude={"withdraw"}))
    if args.withdraw:
        return _withdraw_step(ctx, ws, step, by_id)
    in_recipe = any(_same_step(s, step) for s in derived.recipe_steps(ws))
    if reason := recipe_refusal(step, known, roles_of(ws), by_id):
        if args.cites not in known:
            reason = f"anomaly {args.cites} does not exist; the anomalies are: {sorted(known)}"
        return refuse(f"{reason}; {_WITHDRAW_REFUSED_STEP}" if in_recipe else reason)
    if in_recipe:
        return refuse("this step is already in the recipe")
    if step.kind == KEEP_WORD and answered_by() != "researcher":
        return refuse(
            "only the researcher can keep a word as an answer, because that fills empty cells: "
            "ask with answer_word"
        )
    if step.kind == "set_missing_codes":
        step = step.model_copy(update={"codes": named_values(by_id[args.cites])})
    if reason := _cut_refusal(ctx, ws, args, step):
        return refuse(reason)
    if step.kind == "cast" and (reason := _cast_loss(ctx, ws, step)):
        return refuse(reason)
    return _store_recipe(ctx, ws, [*derived.recipe_steps(ws), step])


def _filled(ctx: RunContext, ws: Workspace, recipe: TableRecipe, column: str) -> int | None:
    answer = derived.complete_counts(ctx, ws, recipe, [[column]])
    return None if "error" in answer else answer["complete"][0]


def _filled_with_step(
    ctx: RunContext, ws: Workspace, step: RecipeStep
) -> tuple[int | None, int | None]:
    """The filled cells of the step's column under the recipe now, and with the step added."""
    now = derived.recipe_of(ws)
    after = TableRecipe(steps=[*now.steps, step.model_dump(mode="json")], checks=now.checks)
    return _filled(ctx, ws, now, step.column), _filled(ctx, ws, after, step.column)


def _column_cut(ctx: RunContext, ws: Workspace, step: RecipeStep) -> tuple[int | None, int | None]:
    """The filled cells of the step's column before any step cut it (the words the recipe keeps
    are filled), and the cells the recipe with the step added would leave filled: the share a rule
    may cut counts every step on the column, not each step alone."""
    now = derived.recipe_of(ws)
    words = TableRecipe(steps=[s for s in now.steps if s["kind"] == KEEP_WORD])
    after = TableRecipe(steps=[*now.steps, step.model_dump(mode="json")], checks=now.checks)
    return _filled(ctx, ws, words, step.column), _filled(ctx, ws, after, step.column)


def _cast_loss(ctx: RunContext, ws: Workspace, step: RecipeStep) -> str | None:
    """Why a cast would change data: it would empty a filled cell it cannot parse, or read a number
    as a date, which parses every cell and gives dates in 1970. A cast that cannot apply at all is
    reported when the recipe is stored."""
    if step.type == "datetime" and step.column in numeric_columns(ws):
        return (
            f"{step.column} holds numbers: reading them as dates changes what they mean, so the "
            "column keeps its type and the concern stays a finding"
        )
    before, then = _filled_with_step(ctx, ws, step)
    if before is None or then is None or then >= before:
        return None
    return (
        f"reading {step.column} as {step.type} would empty cells it cannot parse: a cast never "
        "changes a value; the column keeps its type and the concern stays a finding"
    )


def _same_step(left: RecipeStep, right: RecipeStep) -> bool:
    """Whether ``right`` sends ``left`` again: every field matches, a code as a level reads it."""

    def key(s: RecipeStep) -> tuple[Any, ...]:
        codes = frozenset(level_text(c) for c in s.codes)
        return (s.kind, s.column, s.cites, codes, s.type, s.check_id)

    return key(left) == key(right)


def _store_recipe(
    ctx: RunContext, ws: Workspace, steps: list[RecipeStep], withdrawn: str | None = None
) -> dict[str, Any]:
    if reason := derived.store_recipe(ctx, ws, steps):
        return refuse(f"the step cannot be applied: {reason}")
    recipe = ws.get("cleaning_recipe")
    result: dict[str, Any] = {
        "ok": True,
        "steps": len(steps),
        "replay_hash_equal": recipe["hash"] == recipe["replayed_hash"],
    }
    if withdrawn:
        result["withdrawn"] = withdrawn
    return result


# -- record_requirement --------------------------------------------------------------------------


class RequirementArgs(BaseModel):
    column: str
    cites: str = Field(
        description="The id of the anomaly: a validity or token_as_missing anomaly of the column."
    )


def _record_requirement(ctx: RunContext, args: RequirementArgs) -> dict[str, Any]:
    ws = current_workspace()
    anomaly = next((a for a in anomalies_of(ws) if a["id"] == args.cites), None)
    if anomaly is None:
        return refuse(f"anomaly {args.cites} does not exist")
    if args.column not in anomaly.get("columns", []):
        return refuse(f"anomaly {args.cites} does not concern {args.column}")
    if anomaly["kind"] not in CUT_BY:
        return refuse(no_authority(args.cites, anomaly["kind"]))
    word = anomaly["kind"] == TOKEN_ANOMALY
    if word and args.column not in anomaly.get("answered_columns", []):
        return refuse(
            f"nobody has said what the word {anomaly['levels'][0]} means in {args.column}: a "
            "requirement of the plan would pass code's or your reading on as the researcher's. "
            "Ask with answer_word; until the researcher answers, the cells stay empty and the "
            "word stays a finding"
        )
    step = "set_missing_codes" if word else "set_invalid_missing"
    on_question = roles_of(ws).get(args.column) in ("exposure", "outcome")
    kind_reason = WORD_REASON if word else RULE_REASON
    requirement = PlanRequirement(
        column=args.column,
        what=f"{step} on {args.column}",
        reason=QUESTION_REASON if on_question else kind_reason,
        anomaly_id=args.cites,
    ).model_dump()
    stored = list(ws.get("plan_requirements") or [])
    if requirement not in stored:
        put(ws, "plan_requirements", [*stored, requirement], Actor.agent)
    return {"ok": True, "recorded": requirement["what"]}


# -- answer_word -----------------------------------------------------------------------------


class AnswerWordArgs(BaseModel):
    word: str = Field(description="The word of the token_as_missing anomaly, as the file has it.")
    answer: Literal["missing", "answer"] = Field(
        "missing",
        description="missing: the word means no answer, and its cells stay empty. answer: the "
        "word is a real answer, and it is kept as a level.",
    )
    columns: list[str] = Field(
        default_factory=list,
        description="The columns the answer is about; none means every column where the word is "
        "still open.",
    )


def _open_word(ws: Workspace, word: str) -> tuple[dict[str, Any], list[str]] | None:
    return next(((a, c) for a, c in open_words(ws) if a["levels"] == [word]), None)


def _describe_answer_word(args: AnswerWordArgs) -> str:
    held = _open_word(current_workspace(), args.word)
    columns = args.columns or (held[1] if held else [])
    place = f"the columns {short_list(columns)}" if len(columns) > 1 else short_list(columns)
    if args.answer == "answer":
        return f"Keep the word {args.word} as a real answer in {place}."
    return f"Read the word {args.word} as no answer in {place}. No cell changes."


def _word_problem(
    ws: Workspace, args: AnswerWordArgs
) -> tuple[tuple[dict[str, Any], list[str]] | None, str]:
    """The open word and the columns the answer is about, or why no question can be asked."""
    held = _open_word(ws, args.word)
    if held is None:
        return None, f"no word {args.word} is waiting for an answer"
    _, waiting = held
    columns = args.columns or waiting
    if not columns:
        return None, f"the word {args.word} has no column that waits for an answer"
    if stray := [c for c in columns if c not in waiting]:
        return None, f"the word {args.word} is not waiting for an answer in {', '.join(stray)}"
    return held, ""


def _precheck_answer_word(args: AnswerWordArgs) -> str | None:
    """Refuse before the researcher is asked: a word nobody waits on, or a column it is not open
    in, would put a question to them that no answer can settle."""
    return _word_problem(current_workspace(), args)[1] or None


def _answer_word(ctx: RunContext, args: AnswerWordArgs) -> dict[str, Any]:
    ws = current_workspace()
    held, problem = _word_problem(ws, args)
    if held is None:
        return refuse(problem)
    anomaly, waiting = held
    columns = args.columns or waiting
    if answered_by() != "researcher":
        # a default or an assumed answer is not the researcher saying what the word means
        close_columns(ws, anomaly, columns, confirmed=False)
        return {
            "ok": True,
            "confirmed": False,
            "note": "the researcher did not answer, so the cells stay empty and the word stays a "
            "finding",
        }
    if args.answer == "missing":
        close_columns(ws, anomaly, columns, confirmed=True, actor=Actor.user)
        return {"ok": True, "confirmed": True, "columns": columns}
    kept = [
        RecipeStep(kind=KEEP_WORD, column=c, cites=anomaly["id"], codes=[args.word])
        for c in columns
    ]
    done = _store_recipe(ctx, ws, [*derived.recipe_steps(ws), *kept])
    return {**done, "confirmed": True, "columns": columns} if done.get("ok") else done


# -- confirm_rule --------------------------------------------------------------------------------


class ConfirmRuleArgs(BaseModel):
    check_id: str = Field(description="The id of the check whose rule the researcher is asked.")


def _stored_check(ws: Workspace, check_id: str) -> dict[str, Any] | None:
    return next(
        (c for c in (ws.get("data_checks") or {}).get("checks", []) if c["id"] == check_id), None
    )


def _describe_confirm_rule(args: ConfirmRuleArgs) -> str:
    """The rule the researcher is asked about. A dictionary row holds one source for all its rules,
    so a yes confirms every rule of the row, and the question shows each of them."""
    ws = current_workspace()
    entry = _stored_check(ws, args.check_id)
    if entry is None:
        return f"The check {args.check_id}, which does not exist."
    if entry["origin"] == derived.CODE_ORIGIN:
        counts = "".join(
            f" {w['text']}" for w in derived.wide_failures(ws) if w["id"] == entry["id"]
        )
        return (
            "The table itself suggests this rule, and nobody has stated it. Is it true of your "
            f"data? {derived.rule_sentence(entry)}.{counts}"
        )
    shown = [entry]
    if entry["origin"] == "dictionary":
        shown = [
            c
            for c in (ws.get("data_checks") or {}).get("checks", [])
            if c["origin"] == "dictionary" and c["columns"][0] == entry["columns"][0]
        ]
    lines = [
        _check_line(CheckArgs.model_validate({**c, "source_mark": "model"})).split(" (source:")[0]
        for c in shown
    ]
    counts = "".join(f" {w['text']}" for w in derived.wide_failures(ws) if w["id"] == entry["id"])
    if len(lines) == 1:
        return f"Is this rule true of your data? {lines[0]}{counts}"
    return "Are these rules true of your data? " + "; ".join(lines) + counts


def _confirm_rule(ctx: RunContext, args: ConfirmRuleArgs) -> dict[str, Any]:
    ws = current_workspace()
    entry = _stored_check(ws, args.check_id)
    if entry is None:
        return refuse(f"there is no check named {args.check_id}")
    if answered_by() != "researcher":
        # a default or an assumed answer is not the researcher stating the rule
        return {
            "ok": True,
            "confirmed": False,
            "note": "the researcher did not answer, so the rule stays a finding",
        }
    if entry["origin"] == derived.CODE_ORIGIN:
        stored = ws.get("cross_rules") or {}
        rules = [
            {**r, "confirmed": True} if r["id"] == args.check_id else r
            for r in stored.get("rules", [])
        ]
        put(ws, "cross_rules", {**stored, "rules": rules}, Actor.user)
        derived.run_checks(ctx, ws)
    elif entry["origin"] == "dictionary":
        rows = [
            {**r, "source_mark": "researcher"} if r["column"] == entry["columns"][0] else r
            for r in dictionary_of(ws)
        ]
        put(ws, "dictionary", rows, Actor.user)
        derived.run_checks(ctx, ws)
    else:
        marked = [
            {**c, "source_mark": "researcher"} if c["id"] == args.check_id else c
            for c in derived.proposed_checks(ws)
        ]
        derived.run_checks(ctx, ws, marked)
    return {"ok": True, "confirmed": True, "check_id": args.check_id}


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
                "replace_check",
                "Replace a check you proposed by a corrected one, for a rule that turned out "
                "wrong. A check from the dictionary is changed through its dictionary row. Code "
                "runs the new check at once, and a recipe step that cut by the old check leaves "
                "the recipe. It changes no value: a value of a question variable is never cut.",
                ReplaceCheckArgs,
                _replace_check,
                mutates=True,
            ),
            REPLACE_CHECK.name,
            describe=_describe_replace,
        ),
        HarnessTool(
            Tool(
                "record_no_rule",
                "Record that a numeric covariate has no valid range (no_bound) or that a "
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
                "Add one step to the cleaning recipe. It must cite an existing anomaly. "
                "Cleaning fixes wrong values only. A step that selects rows, or sets a value of "
                "a question variable (exposure or outcome) to missing, is refused. Only a failing "
                "rule the researcher confirmed can cut a value. A cast, or a set_missing_codes "
                "step for a token_as_missing word, leaves the recipe when you send it with "
                "withdraw true; sent again without it, a step in the recipe is refused.",
                StepArgs,
                _write_recipe_step,
                mutates=True,
            ),
            WRITE_RECIPE_STEP.name,
            describe=_describe_step,
        ),
        HarnessTool(
            Tool(
                "record_requirement",
                "Record for the analysis plan that a rule the researcher confirmed rules "
                "out values of a column the recipe cannot cut, citing its validity or "
                "token_as_missing anomaly. It changes no value.",
                RequirementArgs,
                _record_requirement,
                mutates=True,
            ),
            RECORD_REQUIREMENT.name,
        ),
        HarnessTool(
            Tool(
                "answer_word",
                "Ask the researcher what a word of a token_as_missing anomaly means, in one call "
                "for every column where it is still open. Only their yes keeps a word as an "
                "answer. If they refuse one answer, call again with the other.",
                AnswerWordArgs,
                _answer_word,
                mutates=True,
            ),
            ANSWER_WORD.name,
            describe=_describe_answer_word,
            precheck=_precheck_answer_word,
        ),
        HarnessTool(
            Tool(
                "confirm_rule",
                "Ask the researcher whether the rule of a check is true of the data. Only their "
                "yes gives the rule the authority to cut a value.",
                ConfirmRuleArgs,
                _confirm_rule,
                mutates=True,
            ),
            CONFIRM_RULE.name,
            describe=_describe_confirm_rule,
        ),
    ]
