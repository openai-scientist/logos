"""Data checks and the cleaning recipe.

A check reports counts of failing rows, never the rows. The recipe fixes wrong values only, and
only a rule the researcher confirmed can make it cut one: a statistical doubt keeps the value and
is analysed both ways later, a rule from a codebook does the same until the researcher confirms
it, and a rule only a model states stays a finding. The recipe
never selects rows and never cuts a value of a question variable; a rule that rules such values
out is recorded for the analysis plan with ``record_requirement``."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Literal

from logos_contract import TableRecipe
from logos_contract.actions import ActionGroup, ActionType, Level
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import (
    Actor,
    HarnessTool,
    Workspace,
    answer_ref,
    answered_by,
    current_workspace,
)
from logos_engine.harness.tool_rules import (
    ToolRule,
    accepted,
    describe,
    observation,
    violations,
)
from logos_tables.checks import DataCheck, level_text
from logos_tables.masks import TOKEN_ANOMALY
from logos_tables.quality import names_small, suppress_together
from logos_tables.recipe import DROP_DUPLICATES, KEEP_WORD, RecipeStep
from pydantic import BaseModel, Field, ValidationError

from logos_dataset import derived, documents, screen, tables
from logos_dataset.data.recipe import (
    CUT_BY,
    QUESTION_REASON,
    RULE_REASON,
    STEP_KINDS,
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
    enum_of,
    has_codebook,
    numeric_columns,
    on,
    owned_by_researcher,
    refuse,
    refused_entry,
    rule_refusal,
    unknown_columns,
    wide_rule_refusal,
)
from logos_dataset.words import close_columns, open_words
from logos_dataset.workspace import (
    DOUBTS_ON_VALUES,
    LEAVE_AS_IS,
    anomalies_of,
    columns_of,
    dictionary_of,
    is_exploring,
    limits_of,
    put,
    question_columns,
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
    problem is refused by ``CHECK_RULES``."""
    ws = current_workspace()
    if args.source_mark != "codebook" or not has_codebook(ws) or _quote_refusal(ctx, ws, args):
        return args, None
    what = "the check stays marked model and cuts nothing"
    note = documents.rule_note(ws, args.quote or "", args.columns, what, **_stated_rule(args))
    if note is None:
        return args, None
    return args.model_copy(update={"source_mark": "model", "quote": None}), note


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


_CHECK_SUMMARY = (
    "Add executable data checks on the primary table (validity, consistency, uniqueness or "
    "completeness), one entry per check. Send every check of the item in one call; the contract "
    "status names the columns left. Each entry is checked on its own: the accepted ones are added, "
    "each refused one comes back with its reason. Code runs the checks at once and returns the "
    "counts of failing rows; a failing check becomes an anomaly."
)
_CHECK_EXAMPLE = (
    'propose_check(checks=[{"kind": "range", "columns": ["Age"], "params": {"min": 18, '
    '"max": 100}, "source_mark": "model"}])'
)


@dataclass
class _Check:
    ctx: RunContext
    ws: Workspace
    args: CheckArgs
    taken: set[str]

    @property
    def new_id(self) -> str:
        return self.args.id or _check_label(self.args)


def _in_table(call: _Check) -> str | None:
    if absent := [c for c in call.args.columns if c not in columns_of(call.ws)]:
        return f"these columns are not in the primary table: {', '.join(absent)}"
    return None


def _codebook_read(call: _Check) -> str | None:
    if call.args.source_mark == "codebook" and not has_codebook(call.ws):
        return "no codebook was read for this dataset; use file or model as the source_mark"
    return None


def _codebook_quote(call: _Check) -> str | None:
    if call.args.source_mark != "codebook" or not has_codebook(call.ws):
        return None
    return _quote_refusal(call.ctx, call.ws, call.args)


def _arity(call: _Check) -> str | None:
    args = call.args
    need = 2 if args.kind == "not_greater" else None
    wrong = (need and len(args.columns) != need) or (
        args.kind in ("range", "levels", "not_missing") and len(args.columns) != 1
    )
    return f"a {args.kind} check names {need or 'exactly one'} column(s)" if wrong else None


def _range_bounds(call: _Check) -> str | None:
    if call.args.kind != "range":
        return None
    low, high = (call.args.params.get(k) for k in ("min", "max"))
    if low is None and high is None:
        return "a range check needs min and/or max in params"
    if not all(b is None or _is_number(b) for b in (low, high)):
        return "the min and max of a range check are numbers"
    return None


def _levels_list(call: _Check) -> str | None:
    if call.args.kind != "levels":
        return None
    allowed = call.args.params.get("allowed")
    if not allowed or not isinstance(allowed, list):
        return "a levels check needs a list allowed in params"
    return None


def _file_agrees(call: _Check) -> str | None:
    args = call.args
    if _range_bounds(call) or _levels_list(call):
        return None
    if args.kind == "range":
        low, high = (args.params.get(k) for k in ("min", "max"))
        return rule_refusal(call.ws, args.columns[0], args.source_mark, low=low, high=high)
    if args.kind == "levels":
        allowed = args.params["allowed"]
        return rule_refusal(call.ws, args.columns[0], args.source_mark, levels=allowed)
    return None


def _name_free_of_code(call: _Check) -> str | None:
    return check_name_refusal(call.args.id)


def _id_free(call: _Check) -> str | None:
    if call.new_id in call.taken:
        return f"a check named {call.new_id} exists; use another id"
    return None


def _split_for_outcome(call: _Check) -> str | None:
    """A check that reads an outcome with another column answers from the exploration rows, which
    the split names."""
    probe = tables.call("checks", checks=[{"columns": call.args.columns}])
    if tables.reads_outcome(call.ws, probe) and screen.exploration_rows(call.ws) is None:
        return (
            "the check reads the outcome with another column, which only the exploration rows may "
            "answer, and no split is drawn yet"
        )
    return None


def _built(entry: CheckArgs, check_id: str) -> DataCheck:
    return DataCheck(
        id=check_id,
        kind=entry.kind,
        columns=entry.columns,
        params=entry.params,
        source_mark=entry.source_mark,
    )


def _valid(call: _Check) -> str | None:
    try:
        _built(call.args, call.new_id)
    except ValidationError as exc:
        return f"the check is not valid: {exc.errors()[0]['msg']}"
    return None


#: What a check must hold, for a proposed check and for its replacement alike.
CHECK_RULES = (
    ToolRule(
        "Every column of the check is a column of the primary table.",
        _in_table,
        "name columns of the primary table",
    ),
    ToolRule(
        "A source_mark of codebook needs documentation that was read.",
        _codebook_read,
        "use file or model as the source_mark",
    ),
    ToolRule(
        "With source_mark codebook the quote is a passage of the documentation, copied exactly, "
        "that states the rule: a range its bounds, levels every level.",
        _codebook_quote,
        "copy the passage exactly from read_document, or use file or model as the source_mark",
    ),
    ToolRule(
        "A not_greater check names two columns, the first not above the second; a range, levels "
        "or not_missing check names exactly one.",
        _arity,
        "name the number of columns the kind takes",
    ),
    ToolRule(
        "A range check has min and/or max in params, and they are numbers.",
        _range_bounds,
        "put min and/or max in params as numbers",
    ),
    ToolRule(
        "A levels check has a list allowed in params.",
        _levels_list,
        "put the list of valid values in allowed",
    ),
    ToolRule(
        "A range or levels rule agrees with the file: a range lies on numbers the file holds "
        "and leaves out less than half of the column; levels are values of the column as the "
        "file spells them, not their labels, and leave out less than half of its rows; a rule "
        "marked file lists every value the file holds.",
        _file_agrees,
        "give a range or levels that fit the values of the column, as the file spells them",
    ),
    ToolRule(
        "The id is not a name that code uses for its own checks (positivity, floor_ceiling, "
        "near_copy...).",
        _name_free_of_code,
        "use another id, or leave the id out",
    ),
    ToolRule(
        "The id is not the id of a check that exists.",
        _id_free,
        "use another id, or leave the id out",
    ),
    ToolRule(
        "The check is a valid check of its kind.",
        _valid,
        "state the params the kind needs",
    ),
    ToolRule(
        "A check that reads the outcome with another column needs the split: it counts the "
        "exploration rows only, never the rows that confirm.",
        _split_for_outcome,
        "wait until the split is drawn, or check the outcome alone",
    ),
)


@dataclass
class _Ran:
    ws: Workspace
    check: DataCheck
    run: dict[str, Any]


def _reads_a_row(call: _Ran) -> str | None:
    return NO_ROW_READ if call.run.get("rows_checked") == 0 else None


def _not_wide(call: _Ran) -> str | None:
    if call.check.source_mark in UNBACKED_MARKS and (held := derived.wide_count(call.ws, call.run)):
        return wide_rule_refusal(held, call.check.source_mark)
    return None


#: Held after the run: a check that fails them is not kept.
AFTER_RUN_RULES = (
    ToolRule(
        "A check reads at least one row of its column (a range on a text or date column reads "
        "none) or it is not kept.",
        _reads_a_row,
        "put a levels check on a categorical column, a range on a column of numbers",
    ),
    ToolRule(
        "A rule marked file or model that fails on more than check_fail_share_max of the rows it "
        "reads is not kept.",
        _not_wide,
        "give a rule the values hold, or quote the documentation and mark it codebook",
    ),
)


def _unkept(ws: Workspace, check: DataCheck, run: dict[str, Any]) -> list[tuple[ToolRule, str]]:
    """The rules ``check`` breaks after its ``run``: it reads no row, or it is a rule no passage
    backs and fails on more than ``check_fail_share_max`` of the rows it reads."""
    return violations(AFTER_RUN_RULES, _Ran(ws, check, run))


def _check_schema(ws: Workspace, schema: dict[str, Any]) -> dict[str, Any]:
    columns = columns_of(ws)
    enum_of(schema["$defs"]["CheckArgs"]["properties"]["columns"]["items"], columns)
    return schema


def _propose_schema(ws: Workspace) -> dict[str, Any]:
    return _check_schema(ws, copy.deepcopy(ChecksArgs.model_json_schema()))


PROPOSE_RULES = CHECK_RULES


def _propose_check(ctx: RunContext, raw: Any) -> dict[str, Any]:
    args = raw if isinstance(raw, ChecksArgs) else ChecksArgs.model_validate(raw)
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
        call = _Check(ctx, ws, entry, taken)
        if found := violations(PROPOSE_RULES, call):
            refused.append(refused_entry(check_id, found))
            continue
        taken.add(call.new_id)
        added.append(_built(entry, call.new_id))
        quotes[call.new_id] = entry.quote
    stored: list[dict[str, Any]] = []
    if added:
        kept = derived.proposed_checks(ws)
        derived.run_checks(ctx, ws, [*kept, *(_proposed_entry(ws, c, quotes[c.id]) for c in added)])
        runs = ws.get("data_checks")["runs"]
        # A check that reads no row covers nothing, and an unbacked rule that most rows fail is
        # far likelier wrong than the values: neither is kept.
        dropped = {
            c.id: found for c in added if c.id in runs and (found := _unkept(ws, c, runs[c.id]))
        }
        if dropped:
            added = [c for c in added if c.id not in dropped]
            derived.run_checks(
                ctx, ws, [*kept, *(_proposed_entry(ws, c, quotes[c.id]) for c in added)]
            )
            runs = ws.get("data_checks")["runs"]
            refused.extend(refused_entry(i, found, notes.get(i)) for i, found in dropped.items())
        min_cell = limits_of(ws).min_cell
        for check in added:
            run = runs.get(check.id)
            taken = derived.bounds_from_data(ws, check.model_dump())
            stored.append(
                {
                    "check_id": check.id,
                    **(shown_run(run, min_cell) if run is not None else {"status": "not_computed"}),
                    **(
                        {
                            "bound_from_data": taken,
                            "note_bound": "the bound matches an observed extreme. That match "
                            "alone does not establish a valid range; state the measurement or "
                            "source that justifies the rule",
                        }
                        if taken
                        else {}
                    ),
                    **({"note": notes[check.id]} if check.id in notes else {}),
                }
            )
    return batch_outcome(stored, refused)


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


_REPLACE_SUMMARY = (
    "Replace a check you proposed by a corrected one, for a rule that turned out wrong. A check "
    "from the dictionary is changed through its dictionary row. Code runs the new check at once, "
    "and a recipe step that cut by the old check leaves the recipe. It changes no value: a value "
    "of a question variable is never cut."
)
_REPLACE_EXAMPLE = (
    'replace_check(replaces="range:Age", check={"kind": "range", "columns": ["Age"], '
    '"params": {"min": 16, "max": 100}, "source_mark": "model"})'
)


@dataclass
class _Replace(_Check):
    replaces: str
    old: dict[str, Any] | None

    @property
    def new_id(self) -> str:
        return self.args.id or _fresh_id(_check_label(self.args), self.taken)


def _old_proposed(call: _Replace) -> str | None:
    if call.old is not None:
        return None
    live = (call.ws.get("data_checks") or {}).get("checks", [])
    if any(c["id"] == call.replaces for c in live):
        return (
            f"{call.replaces} comes from the dictionary: only a check you proposed can be "
            "replaced; change its dictionary row instead"
        )
    return f"there is no check named {call.replaces}"


def _old_not_owned(call: _Replace) -> str | None:
    owned = call.old is not None and owned_by_researcher(call.ws, call.old)
    if owned and answered_by() != "researcher":
        return f"{call.replaces}: {OWNED_RULE}"
    return None


def _differs(call: _Replace) -> str | None:
    old, entry = call.old, call.args
    if old is None:
        return None
    stated = {k: v for k, v in old["params"].items() if k != "delimiter"}  # code adds a delimiter
    if (entry.kind, entry.columns, entry.params) == (old["kind"], old["columns"], stated):
        return f"the new check states the same rule as {call.replaces}: change the rule"
    return None


REPLACE_RULES = (
    ToolRule(
        "The check to replace is a check you proposed.",
        _old_proposed,
        "name a check you proposed; change a dictionary check through its dictionary row",
    ),
    ToolRule(
        "A rule the researcher owns (they confirmed it, or a codebook states it and the data "
        "break it) is changed only by the researcher.",
        _old_not_owned,
        "leave the rule, or propose a check under another id and ask the researcher with "
        "confirm_rule",
    ),
    *CHECK_RULES,
    ToolRule(
        "The new check states another rule than the check it replaces.",
        _differs,
        "change the rule: its kind, columns or params",
    ),
)


def _replace_schema(ws: Workspace) -> dict[str, Any]:
    schema = _check_schema(ws, copy.deepcopy(ReplaceCheckArgs.model_json_schema()))
    enum_of(schema["properties"]["replaces"], [c["id"] for c in derived.proposed_checks(ws)])
    return schema


def _replace_check(ctx: RunContext, raw: Any) -> dict[str, Any]:
    args = raw if isinstance(raw, ReplaceCheckArgs) else ReplaceCheckArgs.model_validate(raw)
    ws = current_workspace()
    old = next((c for c in derived.proposed_checks(ws) if c["id"] == args.replaces), None)
    entry, note = _about_its_columns(ctx, args.check)
    taken = {c.id for c in derived.all_checks(ws)}
    call = _Replace(ctx, ws, entry, taken, args.replaces, old)
    if found := violations(REPLACE_RULES, call):
        return observation(found)
    check = _built(entry, call.new_id)
    new = _proposed_entry(ws, check, entry.quote)
    trial = derived.trial_runs(ctx, ws, [new]).get(check.id)
    if trial is None:
        return refuse("the check could not run on the current table and split")
    if after := _unkept(ws, check, trial):
        refused = observation(after)
        return {**refused, "error": f"{note}; {refused['error']}" if note else refused["error"]}
    kept = [c for c in derived.proposed_checks(ws) if c["id"] != args.replaces]
    steps = len(derived.recipe_steps(ws))
    derived.run_checks(ctx, ws, [*kept, new])
    run = ws.get("data_checks")["runs"].get(check.id)
    result = (
        shown_run(run, limits_of(ws).min_cell) if run is not None else {"status": "not_computed"}
    )
    left = steps - len(derived.recipe_steps(ws))
    return accepted(
        replaced=args.replaces,
        check_id=check.id,
        **result,
        **({"note": note} if note else {}),
        **(
            {"withdrawn": f"{left} recipe step(s) that cut by {args.replaces} left the recipe"}
            if left
            else {}
        ),
    )


def _describe_replace(args: ReplaceCheckArgs) -> str:
    return f"Replace the check {args.replaces}. {_check_line(args.check)}"


# -- record_no_rule ------------------------------------------------------------------------------


class NoRuleArgs(BaseModel):
    kind: Literal["no_bound", "no_unit", "leave_as_is"] = Field(
        description="no_bound: no defensible range is known for an exploratory numeric column "
        "or a numeric covariate; no_unit: a numeric column has no unit; leave_as_is: a "
        "suspect_code or extreme_values anomaly of the column (cites) stays in the table as a "
        "limit, with your reason."
    )
    columns: list[str] = Field(min_length=1, max_length=1)
    reason: str = Field(description="Why no such rule holds for the data, or why it is left.")
    cites: str | None = Field(None, description="For leave_as_is: the id of the anomaly.")


class NoRulesArgs(BaseModel):
    entries: list[NoRuleArgs] = Field(
        min_length=1,
        description="One entry per column. Send every column of the item in one call: each entry "
        "is checked on its own, the good ones are recorded and each refused one comes back "
        "with its reason.",
    )


_NO_RULE_SUMMARY = (
    "Record that the available sources do not justify a bound for an exploratory numeric column "
    "or a numeric covariate (no_bound), or that a numeric column has "
    "no unit (no_unit), with the reason, one entry per column. Send every column of the item in "
    "one call. Each entry is checked on its own: the accepted ones are recorded, each refused one "
    "comes back with its reason. Use an entry only when it makes sense for the data."
)
_NO_RULE_EXAMPLE = (
    'record_no_rule(entries=[{"kind": "no_unit", "columns": ["Rank"], "reason": "a rank is a '
    'position, it has no unit"}])'
)


@dataclass(frozen=True)
class _NoRule:
    ws: Workspace
    args: NoRuleArgs


def _no_rule_known(call: _NoRule) -> str | None:
    if unknown := unknown_columns(call.ws, call.args.columns):
        return f"these columns are not in the dictionary: {', '.join(unknown)}"
    return None


def _no_rule_reason(call: _NoRule) -> str | None:
    return None if call.args.reason.strip() else "say in reason why no rule holds"


def _no_bound_off_question(call: _NoRule) -> str | None:
    if call.args.kind != "no_bound":
        return None
    if is_exploring(call.ws) and not question_columns(call.ws):
        return None
    roles = roles_of(call.ws)
    if any(roles.get(c) in ("exposure", "outcome") for c in call.args.columns):
        return "a question variable needs a plausible range; values outside it stay in the table"
    return None


def _leave_cites(call: _NoRule) -> str | None:
    if call.args.kind != LEAVE_AS_IS:
        return None
    found = next((a for a in anomalies_of(call.ws) if a["id"] == call.args.cites), None)
    if found is None or call.args.columns[0] not in found.get("columns", []):
        return "cite the id of an anomaly of this column"
    if found["kind"] not in DOUBTS_ON_VALUES:
        return f"anomaly {call.args.cites} is not a doubt about values: answer it another way"
    return None


NO_RULE_RULES = (
    ToolRule(
        "A leave_as_is entry cites a suspect_code or extreme_values anomaly of its column.",
        _leave_cites,
        "cite the anomaly",
    ),
    ToolRule(
        "The column is a column of the dictionary.",
        _no_rule_known,
        "name a column of the dictionary",
    ),
    ToolRule(
        "The reason says why no such rule holds for the data.",
        _no_rule_reason,
        "write the reason",
    ),
    ToolRule(
        "A mapped exposure or outcome needs a range; exploratory columns can record no_bound.",
        _no_bound_off_question,
        "propose a range check for it, or record no_unit if that is what is missing",
    ),
)


def _no_rule_schema(ws: Workspace) -> dict[str, Any]:
    schema = copy.deepcopy(NoRulesArgs.model_json_schema())
    columns = [r["column"] for r in dictionary_of(ws)]
    enum_of(schema["$defs"]["NoRuleArgs"]["properties"]["columns"]["items"], columns)
    return schema


def _describe_no_rules(args: NoRulesArgs) -> str:
    what = {
        "no_bound": "has no valid range",
        "no_unit": "has no unit",
        LEAVE_AS_IS: "keeps an anomaly as it is",
    }
    return "\n".join(
        f"{'+'.join(e.columns)}: {what[e.kind]} ({e.reason.strip()})" for e in args.entries
    )


def _record_no_rule(ctx: RunContext, raw: Any) -> dict[str, Any]:
    args = raw if isinstance(raw, NoRulesArgs) else NoRulesArgs.model_validate(raw)
    ws = current_workspace()
    waivers = list(ws.get("check_waivers") or [])
    stored: list[dict[str, Any]] = []
    refused: list[dict[str, Any]] = []
    for entry in args.entries:
        label = f"{entry.kind}:{'+'.join(entry.columns)}"
        if found := violations(NO_RULE_RULES, _NoRule(ws, entry)):
            refused.append(refused_entry(label, found))
            continue
        waivers = [
            w
            for w in waivers
            if not (
                w["kind"] == entry.kind
                and set(w["columns"]) == set(entry.columns)
                and w.get("cites") == entry.cites
            )
        ]
        waivers.append(
            {
                "kind": entry.kind,
                "columns": entry.columns,
                "reason": entry.reason.strip(),
                **({"cites": entry.cites} if entry.cites else {}),
            }
        )
        stored.append({"recorded": entry.kind, "columns": entry.columns})
    if stored:
        put(ws, "check_waivers", waivers, Actor.agent)
    return batch_outcome(stored, refused)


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


def _suspect_code_refusal(ws: Workspace, args: StepArgs, cited: dict[str, Any]) -> str | None:
    """Why a suspect code cannot be cut: no standing rule the researcher confirmed rules it out and
    the researcher did not say it is a missing value, so it is a statistical doubt and the value
    stays."""
    return (
        None
        if derived.code_backed(ws, args.column, cited)
        else no_authority(args.cites, SUSPECT_CODE)
    )


def _missing_code_cut_refusal(
    ctx: RunContext, ws: Workspace, args: StepArgs, step: RecipeStep
) -> str | None:
    """Why a missing-code step has no authority, would change nothing, or would cut more of the
    column than a rule may; the share is measured on the table, because a code names values, not a
    count. A word the file reader read as missing is empty already, so only a suspect code can name
    a value no cell holds."""
    cited = next(a for a in anomalies_of(ws) if a["id"] == args.cites)
    if cited["kind"] == SUSPECT_CODE:
        if reason := _suspect_code_refusal(ws, args, cited):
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
    """Take ``step`` out of the recipe; ``STEP_RULES`` held that it is there and may leave."""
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


_STEP_SUMMARY = (
    "Add one step to the cleaning recipe. It must cite an existing anomaly. Cleaning fixes wrong "
    "values only. A step that selects rows, or sets a value of a question variable (exposure or "
    "outcome) to missing, is refused. Only a failing rule the researcher confirmed can cut a "
    "value. A cast, or a set_missing_codes step for a token_as_missing word, leaves the recipe "
    "when you send it with withdraw true; sent again without it, a step in the recipe is refused. "
    "A step the recipe cannot apply is refused with the reason."
)
_STEP_EXAMPLE = (
    'write_recipe_step(kind="set_missing_codes", column="Salary", cites="token_as_missing:N/A", '
    'codes=["N/A"])'
)


@dataclass
class _Step:
    ctx: RunContext
    ws: Workspace
    args: StepArgs

    @property
    def by_id(self) -> dict[str, dict[str, Any]]:
        return {a["id"]: a for a in anomalies_of(self.ws)}

    @property
    def step(self) -> RecipeStep:
        return RecipeStep(**self.args.model_dump(exclude={"withdraw"}))

    @property
    def in_recipe(self) -> bool:
        return any(_same_step(s, self.step) for s in derived.recipe_steps(self.ws))

    @property
    def answered(self) -> str | None:
        """Why the recipe does not allow the step as an answer to its anomaly."""
        if self.args.kind == DROP_DUPLICATES:
            return None
        by_id = self.by_id
        reason = recipe_refusal(self.step, set(by_id), roles_of(self.ws), by_id)
        if reason and self.args.cites not in by_id:
            return f"anomaly {self.args.cites} does not exist; the anomalies are: {sorted(by_id)}"
        return reason


def _step_in_table(call: _Step) -> str | None:
    if call.args.column in columns_of(call.ws):
        return None
    return f"{call.args.column} is not a column of the primary table"


def _no_dropped_rows(call: _Step) -> str | None:
    if call.args.kind == DROP_DUPLICATES:
        return "a duplicate is a finding for the researcher; cleaning never drops rows"
    return None


def _can_withdraw(call: _Step) -> str | None:
    if not call.args.withdraw or call.args.kind == DROP_DUPLICATES:
        return None
    return _withdraw_refusal(call.ws, call.step, call.by_id)


def _allowed(call: _Step) -> str | None:
    if call.args.withdraw or not (reason := call.answered):
        return None
    return f"{reason}; {_WITHDRAW_REFUSED_STEP}" if call.in_recipe else reason


def _not_in_recipe(call: _Step) -> str | None:
    if call.args.withdraw or call.args.kind == DROP_DUPLICATES or call.answered:
        return None
    return "this step is already in the recipe" if call.in_recipe else None


def _researcher_keeps(call: _Step) -> str | None:
    if call.args.withdraw or call.args.kind != KEEP_WORD or answered_by() == "researcher":
        return None
    return (
        "only the researcher can keep a word as an answer, because that fills empty cells: "
        "ask with answer_word"
    )


STEP_RULES = (
    ToolRule(
        "The column is a column of the primary table.",
        _step_in_table,
        "name a column of the primary table",
    ),
    ToolRule(
        "A step never drops duplicate rows: a duplicate is a finding for the researcher.",
        _no_dropped_rows,
        "leave the duplicates as a finding",
    ),
    ToolRule(
        "A withdrawal names a step as it stands in the recipe, and only a cast, a "
        "set_missing_codes step for a token_as_missing word, a step the stage now refuses or a "
        "step whose rule changed can leave it.",
        _can_withdraw,
        "send the step as it stands in the recipe; a cut leaves the recipe when its rule is "
        "corrected with replace_check",
    ),
    ToolRule(
        "A step is one of set_missing_codes, normalise_text, cast, set_invalid_missing or "
        "keep_word_as_level, cites an existing anomaly of its own column and answers it: "
        "set_missing_codes names exactly the word of a token_as_missing anomaly or the value of "
        "a suspect_code anomaly; keep_word_as_level names exactly that word; set_invalid_missing "
        "cites the anomaly of the check it cuts by; normalise_text and cast answer no failing "
        "rule, no word read as missing and no doubt about values. It never sets a value of a key "
        "or of a question variable (exposure or outcome) to missing.",
        _allowed,
        "cite the anomaly of the column and use the step that answers it, or record the rule "
        "with record_requirement",
    ),
    ToolRule(
        "A step that is already in the recipe is not added again.",
        _not_in_recipe,
        "send it with withdraw true to take it out, or add another step",
    ),
    ToolRule(
        "Only the researcher keeps a word as an answer.",
        _researcher_keeps,
        "ask with answer_word",
    ),
)


def _named_step(call: _Step) -> RecipeStep:
    """The step as it is stored: a missing-code step names the values of its anomaly."""
    step = call.step
    if step.kind == "set_missing_codes":
        return step.model_copy(update={"codes": named_values(call.by_id[call.args.cites])})
    return step


def _cuts_within_limits(call: _Step) -> str | None:
    if call.args.withdraw:
        return None
    return _cut_refusal(call.ctx, call.ws, call.args, _named_step(call))


def _cast_keeps_data(call: _Step) -> str | None:
    step = _named_step(call)
    if call.args.withdraw or step.kind != "cast":
        return None
    return _cast_loss(call.ctx, call.ws, step)


#: Held after ``STEP_RULES``: they read the table.
STEP_TABLE_RULES = (
    ToolRule(
        "A step that cuts a value has an authority and leaves the column whole: a "
        "set_missing_codes step for a suspect code needs a failing rule the researcher "
        "confirmed that rules the value out; it names a value some cell holds; a "
        "set_invalid_missing step cites a check that was run and not replaced, whose source may "
        "cut, that at most half of the rows fail; and no cut takes more of the filled values "
        "of a column than a rule may (numeric_cut_share_max for a numeric column, "
        "cut_share_max for another).",
        _cuts_within_limits,
        "correct the rule with replace_check, or leave the values as a finding",
    ),
    ToolRule(
        "A cast never empties a cell it cannot parse and never reads a column of numbers as dates.",
        _cast_keeps_data,
        "keep the type the file gave; the concern stays a finding",
    ),
)


def _step_schema(ws: Workspace) -> dict[str, Any]:
    schema = copy.deepcopy(StepArgs.model_json_schema())
    props = schema["properties"]
    enum_of(props["column"], columns_of(ws))
    # a step of the recipe may cite an anomaly that is gone: it must still be withdrawn
    held = [s.cites for s in derived.recipe_steps(ws) if s.cites]
    enum_of(props["cites"], sorted({*(a["id"] for a in anomalies_of(ws)), *held}))
    enum_of(props["kind"], STEP_KINDS)
    return schema


def _write_recipe_step(ctx: RunContext, raw: Any) -> dict[str, Any]:
    args = raw if isinstance(raw, StepArgs) else StepArgs.model_validate(raw)
    ws = current_workspace()
    call = _Step(ctx, ws, args)
    if found := violations(STEP_RULES, call):
        return observation(found)
    if args.withdraw:
        return _withdraw_step(ctx, ws, call.step, call.by_id)
    if found := violations(STEP_TABLE_RULES, call):
        return observation(found)
    return _store_recipe(ctx, ws, [*derived.recipe_steps(ws), _named_step(call)])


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


_REQUIREMENT_SUMMARY = (
    "Record for the analysis plan that a rule the researcher confirmed rules out values of a "
    "column the recipe cannot cut, citing its validity or token_as_missing anomaly. It changes no "
    "value."
)
_REQUIREMENT_EXAMPLE = 'record_requirement(column="Age", cites="check:range:Age")'


@dataclass(frozen=True)
class _Requirement:
    ws: Workspace
    args: RequirementArgs

    @property
    def anomaly(self) -> dict[str, Any] | None:
        return next((a for a in anomalies_of(self.ws) if a["id"] == self.args.cites), None)


def _anomaly_exists(call: _Requirement) -> str | None:
    if call.anomaly is None:
        return f"anomaly {call.args.cites} does not exist"
    return None


def _anomaly_concerns(call: _Requirement) -> str | None:
    anomaly = call.anomaly
    if anomaly is not None and call.args.column not in anomaly.get("columns", []):
        return f"anomaly {call.args.cites} does not concern {call.args.column}"
    return None


def _anomaly_cuts(call: _Requirement) -> str | None:
    anomaly = call.anomaly
    if anomaly is not None and anomaly["kind"] not in CUT_BY:
        return no_authority(call.args.cites, anomaly["kind"])
    return None


def _word_answered(call: _Requirement) -> str | None:
    anomaly, column = call.anomaly, call.args.column
    if anomaly is None or anomaly["kind"] != TOKEN_ANOMALY:
        return None
    if column in anomaly.get("answered_columns", []):
        return None
    return (
        f"nobody has said what the word {anomaly['levels'][0]} means in {column}: a "
        "requirement of the plan would pass code's or your reading on as the researcher's. "
        "Ask with answer_word; until the researcher answers, the cells stay empty and the "
        "word stays a finding"
    )


REQUIREMENT_RULES = (
    ToolRule(
        "The anomaly cited exists.",
        _anomaly_exists,
        "cite the id of an anomaly",
    ),
    ToolRule(
        "The anomaly concerns the column.",
        _anomaly_concerns,
        "cite an anomaly of the column",
    ),
    ToolRule(
        "The anomaly is a validity or token_as_missing anomaly: any other is a doubt no "
        "researcher has confirmed, and the values stay.",
        _anomaly_cuts,
        "cite a validity or token_as_missing anomaly, or leave the values as a finding",
    ),
    ToolRule(
        "For a token_as_missing anomaly the researcher has said what the word means in the column.",
        _word_answered,
        "ask with answer_word, and record the requirement after the researcher answers",
    ),
)


def _requirement_schema(ws: Workspace) -> dict[str, Any]:
    schema = copy.deepcopy(RequirementArgs.model_json_schema())
    enum_of(schema["properties"]["column"], columns_of(ws))
    enum_of(
        schema["properties"]["cites"], [a["id"] for a in anomalies_of(ws) if a["kind"] in CUT_BY]
    )
    return schema


def _record_requirement(ctx: RunContext, raw: Any) -> dict[str, Any]:
    args = raw if isinstance(raw, RequirementArgs) else RequirementArgs.model_validate(raw)
    ws = current_workspace()
    call = _Requirement(ws, args)
    if found := violations(REQUIREMENT_RULES, call):
        return observation(found)
    anomaly = call.anomaly
    assert anomaly is not None
    word = anomaly["kind"] == TOKEN_ANOMALY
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
    return accepted(recorded=requirement["what"])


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


_ANSWER_WORD_SUMMARY = (
    "Ask the researcher what a word of a token_as_missing anomaly means, in one call for every "
    "column where it is still open. Only their yes keeps a word as an answer. If they refuse one "
    "answer, call again with the other."
)
_ANSWER_WORD_EXAMPLE = 'answer_word(word="NA", answer="missing", columns=["EdLevel", "Country"])'


@dataclass(frozen=True)
class _WordCall:
    """What ``answer_word`` is asked to check: the word and the columns the answer is about."""

    ws: Workspace
    word: str
    columns: list[str]

    @property
    def held(self) -> tuple[dict[str, Any], list[str]] | None:
        return _open_word(self.ws, self.word)

    @property
    def about(self) -> list[str]:
        return self.columns or (self.held[1] if self.held else [])


def _word_open(call: _WordCall) -> str | None:
    return None if call.held else f"no word {call.word} is waiting for an answer"


def _word_has_columns(call: _WordCall) -> str | None:
    if not call.held or call.about:
        return None
    return f"the word {call.word} has no column that waits for an answer"


def _word_columns_open(call: _WordCall) -> str | None:
    if not call.held:
        return None
    stray = [c for c in call.columns if c not in call.held[1]]
    if not stray:
        return None
    return f"the word {call.word} is not waiting for an answer in {', '.join(stray)}"


#: The hard rules of ``answer_word``: the tool description prints them, the same list refuses a
#: call before the researcher is asked and again when the tool runs.
ANSWER_WORD_RULES = (
    ToolRule(
        "The word is the word of a token_as_missing anomaly that still waits for an answer.",
        _word_open,
        "name a word the contract status or an open anomaly lists",
    ),
    ToolRule(
        "The word still waits for an answer in some column.",
        _word_has_columns,
        "leave this word: nothing about it is left to ask",
    ),
    ToolRule(
        "Every column named is one where the word still waits for an answer.",
        _word_columns_open,
        "name only the columns where the word is still open, or none for all of them",
    ),
)


def _word_call(ws: Workspace, raw: Any) -> tuple[AnswerWordArgs, _WordCall]:
    args = raw if isinstance(raw, AnswerWordArgs) else AnswerWordArgs.model_validate(raw)
    return args, _WordCall(ws, args.word, list(args.columns))


def _answer_word_schema(ws: Workspace) -> dict[str, Any]:
    schema = copy.deepcopy(AnswerWordArgs.model_json_schema())
    held = open_words(ws)
    enum_of(schema["properties"]["word"], sorted({a["levels"][0] for a, _ in held}))
    columns = sorted({c for _, cols in held for c in cols})
    if columns:
        schema["properties"]["columns"]["items"] = {"type": "string", "enum": columns}
    return schema


def _precheck_answer_word(raw: Any) -> str | None:
    """Refuse before the researcher is asked: a word nobody waits on, or a column it is not open
    in, would put a question to them that no answer can settle."""
    found = violations(ANSWER_WORD_RULES, _word_call(current_workspace(), raw)[1])
    return "; ".join(f"{error} ({rule.fix})" for rule, error in found) or None


def _answer_word(ctx: RunContext, raw: Any) -> dict[str, Any]:
    ws = current_workspace()
    args, call = _word_call(ws, raw)
    if found := violations(ANSWER_WORD_RULES, call):
        return observation(found)
    assert call.held is not None
    anomaly, _ = call.held
    columns = call.about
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
        close_columns(
            ws, anomaly, columns, confirmed=True, actor=Actor.user, answer_ref=answer_ref()
        )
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


_CONFIRM_RULE_SUMMARY = (
    "Ask the researcher whether the rule of a check is true of the data. Only their yes gives "
    "the rule the authority to cut a value."
)
_CONFIRM_RULE_EXAMPLE = 'confirm_rule(check_id="range:Age")'


def _rule_exists(call: tuple[Workspace, str]) -> str | None:
    ws, check_id = call
    if _stored_check(ws, check_id) is not None:
        return None
    return f"there is no check named {check_id}"


CONFIRM_RULE_RULES = (
    ToolRule(
        "The check is a check that stands now.",
        _rule_exists,
        "name the id of a check of the contract status or of a failing anomaly",
    ),
)


def _confirm_rule_schema(ws: Workspace) -> dict[str, Any]:
    schema = copy.deepcopy(ConfirmRuleArgs.model_json_schema())
    ids = [c["id"] for c in (ws.get("data_checks") or {}).get("checks", [])]
    enum_of(schema["properties"]["check_id"], ids)
    return schema


def _confirm_rule(ctx: RunContext, raw: Any) -> dict[str, Any]:
    args = raw if isinstance(raw, ConfirmRuleArgs) else ConfirmRuleArgs.model_validate(raw)
    ws = current_workspace()
    if found := violations(CONFIRM_RULE_RULES, (ws, args.check_id)):
        return observation(found)
    entry = _stored_check(ws, args.check_id)
    assert entry is not None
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
        put(ws, "cross_rules", {**stored, "rules": rules}, Actor.user, answer_ref=answer_ref())
        derived.run_checks(ctx, ws)
    elif entry["origin"] == "dictionary":
        rows = [
            {**r, "source_mark": "researcher"} if r["column"] == entry["columns"][0] else r
            for r in dictionary_of(ws)
        ]
        put(ws, "dictionary", rows, Actor.user, answer_ref=answer_ref())
        derived.run_checks(ctx, ws)
    else:
        marked = [
            {**c, "source_mark": "researcher"} if c["id"] == args.check_id else c
            for c in derived.proposed_checks(ws)
        ]
        derived.run_checks(ctx, ws, marked)
    return accepted(confirmed=True, check_id=args.check_id)


def cleaning_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "propose_check",
                describe(_CHECK_SUMMARY, PROPOSE_RULES, [_CHECK_EXAMPLE]),
                ChecksArgs,
                _propose_check,
                mutates=True,
            ),
            PROPOSE_CHECK.name,
            describe=on(ChecksArgs, _describe_checks),
            schema=_propose_schema,
        ),
        HarnessTool(
            Tool(
                "replace_check",
                describe(_REPLACE_SUMMARY, (*REPLACE_RULES, *AFTER_RUN_RULES), [_REPLACE_EXAMPLE]),
                ReplaceCheckArgs,
                _replace_check,
                mutates=True,
            ),
            REPLACE_CHECK.name,
            describe=on(ReplaceCheckArgs, _describe_replace),
            schema=_replace_schema,
        ),
        HarnessTool(
            Tool(
                "record_no_rule",
                describe(_NO_RULE_SUMMARY, NO_RULE_RULES, [_NO_RULE_EXAMPLE]),
                NoRulesArgs,
                _record_no_rule,
                mutates=True,
            ),
            RECORD_NO_RULE.name,
            describe=on(NoRulesArgs, _describe_no_rules),
            schema=_no_rule_schema,
        ),
        HarnessTool(
            Tool(
                "write_recipe_step",
                describe(_STEP_SUMMARY, (*STEP_RULES, *STEP_TABLE_RULES), [_STEP_EXAMPLE]),
                StepArgs,
                _write_recipe_step,
                mutates=True,
            ),
            WRITE_RECIPE_STEP.name,
            describe=on(StepArgs, _describe_step),
            schema=_step_schema,
        ),
        HarnessTool(
            Tool(
                "record_requirement",
                describe(_REQUIREMENT_SUMMARY, REQUIREMENT_RULES, [_REQUIREMENT_EXAMPLE]),
                RequirementArgs,
                _record_requirement,
                mutates=True,
            ),
            RECORD_REQUIREMENT.name,
            schema=_requirement_schema,
        ),
        HarnessTool(
            Tool(
                "answer_word",
                describe(_ANSWER_WORD_SUMMARY, ANSWER_WORD_RULES, [_ANSWER_WORD_EXAMPLE]),
                AnswerWordArgs,
                _answer_word,
                mutates=True,
            ),
            ANSWER_WORD.name,
            describe=on(AnswerWordArgs, _describe_answer_word),
            schema=_answer_word_schema,
            precheck=_precheck_answer_word,
        ),
        HarnessTool(
            Tool(
                "confirm_rule",
                describe(_CONFIRM_RULE_SUMMARY, CONFIRM_RULE_RULES, [_CONFIRM_RULE_EXAMPLE]),
                ConfirmRuleArgs,
                _confirm_rule,
                mutates=True,
            ),
            CONFIRM_RULE.name,
            describe=on(ConfirmRuleArgs, _describe_confirm_rule),
            schema=_confirm_rule_schema,
        ),
    ]
