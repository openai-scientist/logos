"""The dictionary tools: meanings from a model, attributes the agent states, the researcher's
confirmation of a key, the source attributes the fitness verdict reads and the researcher's
confirmation of them.

A column starts with the type and the label that code and the file gave. Every attribute that
the agent writes carries the source mark ``model``; the researcher's confirmation of a key
meaning turns that mark into ``researcher``."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Literal

from logos_contract.actions import ActionGroup, ActionType, Level
from logos_contract.handoff_dataset import TIME_TIERS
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
    observation,
    violations,
)
from logos_engine.harness.tool_rules import (
    describe as describe_rules,
)
from logos_tables.checks import compile_dictionary
from pydantic import BaseModel, Field

from logos_dataset import (
    anomalies,
    confirmations,
    derived,
    describe,
    documents,
    kinds,
    progress,
    screen,
)
from logos_dataset.data.pair_fitness import NON_PROBABILITY
from logos_dataset.jsonsafe import to_jsonable
from logos_dataset.prompts import with_lead_feedback
from logos_dataset.tools.common import (
    OWNED_RULE,
    UNBACKED_MARKS,
    already_cut,
    batch_outcome,
    cut_columns,
    has_codebook,
    key_columns,
    numeric_columns,
    on,
    owned_by_researcher,
    profiled_type,
    refused_entry,
    rule_refusal,
    wide_rule_refusal,
)
from logos_dataset.tools.data_source import typed_words
from logos_dataset.workspace import (
    ATTRIBUTE_KEYS,
    PRIMARY,
    dictionary_of,
    outcome_column,
    put,
    question_rows,
    row_of,
)

DESCRIBE_COLUMNS = ActionType(name="dataset.describe_columns", group=ActionGroup.content_judgment)
SET_DICTIONARY_ROW = ActionType(
    name="dataset.set_dictionary_row", group=ActionGroup.content_judgment
)
CONFIRM_KEY_MEANING = ActionType(
    name="dataset.confirm_key_meaning", group=ActionGroup.content_judgment, floor=Level.must_ask
)
SET_SOURCE_ATTRIBUTES = ActionType(
    name="dataset.set_source_attributes", group=ActionGroup.content_judgment
)

_MEANING_MAX = 300
_LARGER_SET_MAX = 200
RuleSource = Literal["file", "codebook", "model"]
#: Where the statements about the source come from: a rule's sources, or the researcher's words.
AttributeSource = Literal["file", "codebook", "model", "researcher"]


# -- describe_columns --------------------------------------------------------------------------


class DescribeArgs(BaseModel):
    columns: list[str] | None = Field(
        None,
        description="Columns to describe; none means every column that lacks a meaning, a time "
        "axis (a key needs none) or the unit of a numeric column. A named column that lacks none "
        "of them is not sent to the model again.",
    )


NO_UNIT_REASON = "the model gave no unit for this column from the data card"


def _unit_waived(ws: Workspace) -> set[str]:
    return {
        column
        for w in ws.get("check_waivers") or []
        if w["kind"] == "no_unit"
        for column in w["columns"]
    }


def _lacks_unit(row: dict[str, Any], waived: set[str], numeric: set[str]) -> bool:
    return (
        row["column"] in numeric
        and row.get("role") != "key"
        and not (row.get("unit") or "").strip()
        and row["column"] not in waived
    )


def undescribed(ws: Workspace) -> list[str]:
    """The columns ``describe_columns`` covers by default, in the order of the dictionary: those
    without a meaning, without a time axis (a key needs none) or numeric without a unit or a
    recorded no_unit."""
    waived = _unit_waived(ws)
    numeric = numeric_columns(ws)
    return [
        r["column"]
        for r in dictionary_of(ws)
        if not (r.get("meaning") or "").strip()
        or (r.get("role") != "key" and r.get("time_axis") is None)
        or _lacks_unit(r, waived, numeric)
    ]


def _with_time_axis(row: dict[str, Any], log: describe.Log) -> dict[str, Any]:
    """The row with the time axis the model gave, marked model; code writes unknown, marked code,
    for a column the model answered without one. A time axis already set is kept: it is the
    agent's correction. The researcher is asked about time only in a later stage."""
    name = row["column"]
    if row.get("role") == "key" or row.get("time_axis") is not None or name not in log.answered:
        return row
    axis, mark = (log.time_axes[name], "model") if name in log.time_axes else ("unknown", "code")
    return {**row, "time_axis": axis, "source_marks": {**row["source_marks"], "time_axis": mark}}


_DESCRIBE_SUMMARY = (
    "Have a model write the meaning, the time axis and the unit of columns, from the data card "
    "(names, labels, types, value counts and summaries; never a row, and no extreme value of an "
    "identifier) and the lines of the documentation that name each column. "
    "One call per batch of columns. With no columns it covers every column without a "
    "meaning, a time axis (a key needs none) or the unit of a numeric column."
)
_DESCRIBE_EXAMPLE = 'describe_columns(columns=["Age", "JobSat"])'


@dataclass(frozen=True)
class _Described:
    ws: Workspace
    columns: list[str]


def _described_known(call: _Described) -> str | None:
    known = {r["column"] for r in dictionary_of(call.ws)}
    if unknown := [n for n in call.columns if n not in known]:
        return f"these columns are not in the dictionary: {', '.join(unknown)}"
    return None


DESCRIBE_RULES = (
    ToolRule(
        "Every column named is a column of the dictionary.",
        _described_known,
        "name columns of the dictionary, or name none to cover every column that lacks a reading",
    ),
)


def _describe_schema(ws: Workspace) -> dict[str, Any]:
    names = [r["column"] for r in dictionary_of(ws)]
    return {
        "type": "object",
        "properties": {
            "columns": {
                "type": ["array", "null"],
                "description": "Columns to describe; none means every column that lacks a "
                "meaning, a time axis (a key needs none) or the unit of a numeric column.",
                "items": {"type": "string", **({"enum": names} if names else {})},
            }
        },
    }


def _describe_columns(ctx: RunContext, raw: Any) -> dict[str, Any]:
    args = raw if isinstance(raw, DescribeArgs) else DescribeArgs.model_validate(raw)
    ws = current_workspace()
    rows = {r["column"]: r for r in dictionary_of(ws)}
    if found := violations(DESCRIBE_RULES, _Described(ws, args.columns or [])):
        return observation(found)
    # a column that holds a meaning, a time axis and a unit takes nothing from a second answer
    # (an answer fills only what is empty), so naming it asks the model for nothing
    left = set(undescribed(ws))
    wanted = left & set(args.columns) if args.columns else left
    names = [c for c in rows if c in wanted]  # the order of the file: the same table, same batches
    if not names:
        return {
            "described": 0,
            "note": "every column named has a meaning, a time axis and a unit; correct a row "
            "with set_dictionary_row",
        }
    card = copy.deepcopy(ws.get("data_card"))
    log = describe.Log()
    client = ctx.llm("stage")
    # as few batches as ``describe_batch`` allows, of even size: the batches wait side by side, so
    # the largest one sets the time, and 37 columns go as 19 and 18, not as 30 and 7
    count = -(-len(names) // ctx.settings.describe_batch)
    size = -(-len(names) // count)
    notes = with_lead_feedback("", ctx)
    batches = [names[start : start + size] for start in range(0, len(names), size)]
    logs = [describe.Log() for _ in batches]
    documentation = documents.passages_about(
        ws,
        names,
        limit=ctx.settings.dating_passages,
        max_chars=ctx.settings.dating_passage_chars,
    )

    # a batch shows the model only its own columns and changes only them, so the batches wait for
    # the model side by side (``describe_parallel`` at once); what each answered goes into the card
    # in the order of the file, as when one follows the other
    with progress.reporting(ctx, progress.DESCRIBING):
        describe.describe_batches(
            ctx, client, card, batches, notes, logs, documentation=documentation
        )
    for part in logs:
        log.merge(part)
    if not card.get("unit_of_observation"):
        ctx.checkpoint()
        prose = documents.prose_of(ws, names, max_chars=ctx.settings.describe_prose_chars)
        describe.dataset_fields(ctx, client, card, log, prose)
    by_name = {v["name"]: v for v in card["variables"]}
    numeric = numeric_columns(ws)
    described = []
    for name in names:
        v, row = by_name[name], dict(rows[name])
        meaning = (v.get("description") or v.get("label") or "").strip()
        if meaning and not (row.get("meaning") or "").strip():
            row["meaning"] = meaning
            row["source_marks"] = {**row["source_marks"], "meaning": "model"}
            described.append(name)
        if name in numeric and not (row.get("unit") or "").strip() and name in log.units:
            row["unit"] = log.units[name]
            row["source_marks"] = {**row["source_marks"], "unit": "model"}
        if v.get("measure") != row.get("measure"):
            row["measure"] = v["measure"]
            row["source_marks"] = {**row["source_marks"], "measure": "model"}
        if v.get("measure_source") == "llm" and v.get("measure_reason"):
            # the model's reading of what whole numbers are, with its reason, as later stages read
            row["measure_reason"] = v["measure_reason"]
            row["source_marks"] = {**row["source_marks"], "measure": "model"}
        rows[name] = _with_time_axis(row, log)
    anomalies.restate_measures(ws, [by_name[n] for n in names])
    waived = _unit_waived(ws)
    # a unit that was sent and refused is no statement that the values have none: it stays a gap
    no_unit = [
        n
        for n in names
        if n in log.answered
        and n not in log.refused_units
        and _lacks_unit(rows[n], waived, numeric)
    ]
    # a column answered now drops the gap an earlier failed call left on it
    answered = tuple(f"describe: {n}:" for n in log.answered)
    kept = [g for g in card["gaps"] if not g.startswith(answered)]
    card["gaps"] = list(dict.fromkeys([*kept, *log.gaps]))
    if log.answered and describe.ACCESS not in card["access"]:  # a kept part is model text too
        card["access"].append(describe.ACCESS)
    # the split may join the card while the model answered: keep it, whichever came last
    ws.update(
        "data_card",
        lambda held: to_jsonable({**card, "split": (held or {}).get("split", card.get("split"))}),
        Actor.agent,
    )
    put(ws, "dictionary", list(rows.values()), Actor.agent)
    if no_unit:  # the prompt asks for no unit where the values have none
        entries = [{"kind": "no_unit", "columns": [n], "reason": NO_UNIT_REASON} for n in no_unit]
        put(ws, "check_waivers", [*(ws.get("check_waivers") or []), *entries], Actor.agent)
    # code judges each kind the model named and applies the limits of those that fit
    kinds.store(ctx, ws, {n: log.kinds[n] for n in names if n in log.kinds})
    if log.orders:  # a proposal: the researcher is asked it when it would move a ceiling
        held_orders = ws.get(confirmations.ORDER_PROPOSALS) or {}
        put(ws, confirmations.ORDER_PROPOSALS, {**held_orders, **log.orders}, Actor.agent)
    derived.refresh_cross_rules(ctx, ws)
    # the draft of the question map is written once, here: when the last columns are described
    from logos_dataset import mapping  # a late import: mapping reads the tools of the question

    mapping.draft(ctx, ws)
    held = kinds.records(ws)
    return accepted(
        described=len(described),
        not_described=[n for n in names if n not in described],
        no_unit=no_unit,
        kinds_refused=[n for n in names if n in held and not held[n].get("fit")],
        values_fixed_by_code=kinds.undoable(ws),
        gaps=log.gaps[:5],
    )


# -- set_dictionary_row ------------------------------------------------------------------------


class SetRowArgs(BaseModel):
    column: str
    meaning: str | None = Field(None, description="What the column holds, in words.")
    type: Literal["numeric", "string", "date", "categorical", "ordinal", "boolean"] | None = None
    unit: str | None = None
    unit_quote: str | None = Field(
        None,
        description="With unit: copy the passage from read_document that states this column's "
        "unit, including any denominator or normalization. Leave out when the source is unknown.",
    )
    measure: Literal["ordinal", "count", "scale", "nominal"] | None = Field(
        None,
        description="What the numbers of a numeric column are, read from its meaning and unit: "
        "scale for a measured quantity (a concentration, a pressure, a thickness, a score in "
        "points), count for a count of things or events, ordinal for ordered levels, nominal for "
        "codes with no order. Whole numbers do not make a count. Needs reason; a measure the "
        "file or the researcher gave is not changed.",
    )
    role: Literal["key", "exposure", "outcome", "covariate", "filter", "other"] | None = None
    time_axis: Literal["before", "concurrent", "after", "unknown"] | None = Field(
        None,
        description=(
            "Could any exposure have changed this column? before: fixed, or earlier than any "
            "exposure can act. concurrent: an exposure may have changed it. after: later than, "
            "or derived from, an outcome. unknown: no reading is possible."
        ),
    )
    min: float | None = Field(
        None, description="Lowest valid value; a rule that needs rule_source."
    )
    max: float | None = Field(
        None, description="Highest valid value; a rule that needs rule_source."
    )
    levels: list[str] | None = Field(
        None, description="The valid values of a categorical column; needs rule_source."
    )
    unique: bool | None = Field(None, description="Every value occurs once; needs rule_source.")
    rule_source: RuleSource | None = Field(
        None, description="Where the rule comes from: the data file, a codebook, or your reading."
    )
    quote: str | None = Field(
        None,
        description="With rule_source codebook: the exact passage of the documentation that "
        "states the whole rule of this row, copied from read_document.",
    )
    time_quote: str | None = Field(
        None,
        description="With a time_axis of before, concurrent or after: the exact passage of the "
        "documentation, or the whole label the file gives the column, that says it. It names the "
        "column or its label. It is kept as evidence for the researcher; the time axis stays a "
        "proposal until the researcher confirms it.",
    )
    key_scope: Literal["within_source", "across_sources"] | None = None
    series: str | None = Field(
        None,
        description="A short label shared by the columns that measure one quantity on different "
        "occasions. Give it only to columns you know measure the same quantity; leave it out "
        "when you do not know.",
    )
    occasion: int | None = Field(
        None,
        ge=1,
        description="With a series: the order of this column's measurement within the series, "
        "1 for the first. Give it only when the documentation or the researcher states which "
        "was measured first; the position of a column in the file and its name say nothing "
        "about it.",
    )
    reason: str = Field(
        "",
        description="Why you read the meaning, role or time axis of this entry so, in one "
        "sentence. With a reason your reading stands as your judgment, and later stages act on it "
        "until the researcher objects; without one it stays a proposal nobody stands behind.",
    )


_ATTRIBUTES = (
    "meaning",
    "type",
    "unit",
    "measure",
    "role",
    "time_axis",
    "key_scope",
    "series",
    "occasion",
)
_RULES = ("min", "max", "levels", "unique")


def _rules_given(args: SetRowArgs) -> bool:
    """Whether the entry sets a rule. A rule field sent as null sets nothing, so it needs no
    rule_source and leaves the row's rules and their source as they were."""
    return any(getattr(args, rule) is not None for rule in _RULES)


def _rule_refusal(ws: Workspace, args: SetRowArgs) -> str | None:
    """Why the file contradicts the range or the levels of the row; a codebook may rule out most
    of a column."""
    return rule_refusal(
        ws, args.column, args.rule_source or "", low=args.min, high=args.max, levels=args.levels
    )


def _wide_refusal(
    ctx: RunContext, ws: Workspace, args: SetRowArgs, row: dict[str, Any]
) -> str | None:
    """Why the rules the row would hold are not kept: no passage backs them and one fails on more
    than ``check_fail_share_max`` of the rows it reads. The row has one source for all its rules,
    so each of them is run."""
    if not _rules_given(args) or args.rule_source not in UNBACKED_MARKS:
        return None
    checks = [c.model_dump(mode="json") for c in compile_dictionary([_apply_row(ws, args, row)])]
    for run in derived.trial_runs(ctx, ws, checks).values():
        if held := derived.wide_count(ws, run):
            return wide_rule_refusal(held, args.rule_source)
    return None


def _held_rule(args: SetRowArgs, row: dict[str, Any]) -> dict[str, Any]:
    """The bounds and the levels the row will hold. A row has one source for all its rules, so its
    quote states the ones it keeps as well as the new ones."""
    return {
        "low": args.min if args.min is not None else row.get("min"),
        "high": args.max if args.max is not None else row.get("max"),
        "levels": args.levels if args.levels is not None else row.get("levels"),
    }


def _quote_refusal(
    ctx: RunContext, ws: Workspace, args: SetRowArgs, row: dict[str, Any]
) -> str | None:
    """Why the quote does not back the rule the row will hold."""
    return documents.quote_refusal(
        ws, args.quote, ctx.settings.quote_min_chars, **_held_rule(args, row)
    )


def _lowered(ws: Workspace, args: SetRowArgs, row: dict[str, Any]) -> tuple[SetRowArgs, str | None]:
    """The entry with the source its passage supports. A passage that does not state the rule of
    this column cannot back it, so the rule is the model's, and the note says so."""
    if args.rule_source != "codebook" or not has_codebook(ws):
        return args, None
    what = "the rule stays marked model and cuts nothing"
    note = documents.rule_note(ws, args.quote or "", [args.column], what, **_held_rule(args, row))
    if note is None and args.unique and not documents.states_unique(args.quote or ""):
        note = f"this passage does not say that each value is unique, so {what}"
    if note is None:
        return args, None
    return args.model_copy(update={"rule_source": "model", "quote": None}), note


def _about_its_column(
    ctx: RunContext, ws: Workspace, args: SetRowArgs, row: dict[str, Any]
) -> tuple[SetRowArgs, str | None]:
    """The entry as it stands; every other quote problem is refused by ``ROW_RULES``."""
    if _quote_refusal(ctx, ws, args, row):
        return args, None
    return _lowered(ws, args, row)


def _time_refusal(ctx: RunContext, ws: Workspace, args: SetRowArgs) -> str | None:
    if args.time_quote is None:
        return None
    if args.time_axis not in TIME_TIERS:
        return "time_quote backs a time_axis of before, concurrent or after"
    return documents.time_quote_refusal(
        ws, args.column, args.time_quote, ctx.settings.quote_min_chars
    )


_NUMERIC_TYPES = ("numeric", "ordinal")
_MAP_ROLES = ("exposure", "outcome", "filter")


def _question_variables(ws: Workspace) -> set[str]:
    """The exposure and outcome columns of the question map, and the chosen outcome."""
    mapped = {r["column"] for r in question_rows(ws) if r["kind"] in ("exposure", "outcome")}
    return (mapped | {outcome_column(ws)}) - {None}


def _owned_rule(ws: Workspace, column: str) -> bool:
    """Whether a rule of this dictionary row is the researcher's to change."""
    return any(
        c["origin"] == "dictionary" and c["columns"][0] == column and owned_by_researcher(ws, c)
        for c in (ws.get("data_checks") or {}).get("checks", [])
    )


class SetRowsArgs(BaseModel):
    rows: list[SetRowArgs] = Field(
        min_length=1,
        description="One entry per column. Send every column of the item in one call: each entry "
        "is checked on its own, the good ones are stored and each refused one comes back with "
        "its reason.",
    )


_ROW_SUMMARY = (
    "Set attributes of dictionary rows, one entry per column: meaning, type, unit, role, time "
    "axis, a valid range or levels or uniqueness (with rule_source), the scope of a key, and the "
    "series and occasion of a column that measures one quantity on several occasions. Send "
    "every column of the item in one call; the contract status names the columns left. Each entry "
    "is checked on its own: the accepted ones are stored, each refused one comes back with its "
    "reason. A rule is run at once as a data check."
)
_ROW_EXAMPLE = (
    'set_dictionary_row(rows=[{"column": "Age", "meaning": "Age of the respondent in years", '
    '"type": "numeric", "unit": "years", "time_axis": "before", "min": 18, "max": 100, '
    '"rule_source": "model"}])'
)


@dataclass
class _Row:
    ctx: RunContext
    ws: Workspace
    args: SetRowArgs
    row: dict[str, Any] | None

    @property
    def column(self) -> str:
        return self.args.column


def _in_dictionary(call: _Row) -> str | None:
    return None if call.row is not None else f"{call.column} is not in the dictionary"


def _gives_a_field(call: _Row) -> str | None:
    args = call.args
    given = {f for f in args.model_fields_set - {"column"} if getattr(args, f) is not None}
    return None if given else "give at least one field to set"


def _meaning_length(call: _Row) -> str | None:
    meaning = call.args.meaning
    if meaning is not None and not 0 < len(meaning.strip()) <= _MEANING_MAX:
        return f"meaning has 1 to {_MEANING_MAX} characters"
    return None


def _numeric_type(call: _Row) -> str | None:
    kind = call.args.type
    if kind not in (None, *_NUMERIC_TYPES) and profiled_type(call.ws, call.column) == "numeric":
        # a numeric column needs a unit and a range; another type would drop both unchecked
        return (
            f"{call.column} holds numbers in the file, so its type is numeric (ordinal for an "
            "ordered scale); a code that stands for a category stays numeric and is a finding"
        )
    return None


def _date_type(call: _Row) -> str | None:
    if call.args.type == "date" and profiled_type(call.ws, call.column) != "date":
        # a date type drops the column from the adjustment set and feeds the longitudinal reading
        return (
            f"{call.column} is not read as dates in the file, so its type stays what the profile "
            "gave it; a column of dates is typed by code"
        )
    return None


def _time_quote(call: _Row) -> str | None:
    return _time_refusal(call.ctx, call.ws, call.args)


def _card_variable(ws: Workspace, column: str) -> dict[str, Any] | None:
    return next(
        (v for v in (ws.get("data_card") or {}).get("variables", []) if v["name"] == column), None
    )


def _measure_reading(call: _Row) -> str | None:
    """A measure is the agent's reading of a numeric column, with its reason; code proposed one
    from the values, and only the file or the researcher can state it over the agent."""
    if call.args.measure is None:
        return None
    v = _card_variable(call.ws, call.column)
    if v is None or v["type"] != "numeric" or v["kind"] != "single":
        return f"{call.column} is not a single numeric column: its measure is not set here"
    if v.get("measure_source") not in ("code", "llm"):
        return f"the measure of {call.column} is stated by {v.get('measure_source')}; it stays"
    if not call.args.reason.strip():
        return "a measure needs a reason: what the numbers are, read from the meaning and the unit"
    if len(call.args.reason.strip()) > _MEANING_MAX:
        return f"the reason has at most {_MEANING_MAX} characters"
    return None


def _unit_quote(call: _Row) -> str | None:
    quote = call.args.unit_quote
    if quote is None:
        return None
    if not (call.args.unit or "").strip():
        return "unit_quote backs a unit: give the unit stated in the passage"
    if reason := documents.quote_refusal(call.ws, quote, call.ctx.settings.quote_min_chars):
        return reason
    if not documents.names_columns(call.ws, quote, [call.column]):
        return f"unit_quote must name {call.column}: quote the passage of this column"
    return None


def _rule_has_source(call: _Row) -> str | None:
    if _rules_given(call.args) and call.args.rule_source is None:
        return "a rule (min, max, levels, unique) needs a rule_source"
    return None


def _codebook_read(call: _Row) -> str | None:
    if call.args.rule_source == "codebook" and not has_codebook(call.ws):
        return "no codebook was read for this dataset; use file or model as the rule_source"
    return None


def _codebook_quote(call: _Row) -> str | None:
    if call.args.rule_source != "codebook" or not has_codebook(call.ws) or call.row is None:
        return None
    return _quote_refusal(call.ctx, call.ws, call.args, call.row)


def _not_owned(call: _Row) -> str | None:
    mine = _rules_given(call.args) and answered_by() != "researcher"
    if mine and _owned_rule(call.ws, call.column):
        return OWNED_RULE[0].upper() + OWNED_RULE[1:]
    return None


def _bounds_ordered(call: _Row) -> str | None:
    if call.row is None:
        return None
    held = _held_rule(call.args, call.row)
    if held["low"] is not None and held["high"] is not None and held["low"] > held["high"]:
        return "min is above max (with the bound the row already holds)"
    return None


def _file_agrees(call: _Row) -> str | None:
    return _rule_refusal(call.ws, call.args)


def _question_role_not_cut(call: _Row) -> str | None:
    if call.args.role in ("exposure", "outcome") and call.column in cut_columns(call.ws):
        return already_cut([call.column])
    return None


def _map_names_it(call: _Row) -> str | None:
    role = call.args.role
    if role not in (None, "exposure", "outcome") and call.column in _question_variables(call.ws):
        return (
            f"the question map names {call.column} as an exposure or an outcome; change the map "
            "to give it another role"
        )
    return None


def _role_from_map(call: _Row) -> str | None:
    if call.args.role in _MAP_ROLES:
        return (
            f"the role {call.args.role} comes from the question map, not from the "
            "dictionary; map the question with map_question and the role follows"
        )
    return None


def _key_found(call: _Row) -> str | None:
    unproven = call.args.role == "key" and answered_by() != "researcher"
    if unproven and call.column not in key_columns(call.ws):
        return (
            "code found no identifier here, and a repeated or ordinary column "
            "stays out of the key role (a key leaves the leakage screen, the adjustment set "
            "and the negative controls); give it another role, or leave it for the researcher"
        )
    return None


def _key_not_numbering(call: _Row) -> str | None:
    if call.row is None:
        return None
    args, row = call.args, call.row
    scope = args.key_scope or row.get("key_scope")
    report = next(
        (
            k
            for k in (call.ws.get("table_model") or {}).get("keys", [])
            if k["source_id"] == PRIMARY and k["column"] == call.column
        ),
        {},
    )
    across = (args.role or row.get("role")) == "key" and scope == "across_sources"
    if across and report.get("row_sequence"):
        return f"{call.column} is row numbering, not an identifier across sources"
    return None


def _not_wide(call: _Row) -> str | None:
    if call.row is None:
        return None
    return _wide_refusal(call.ctx, call.ws, call.args, call.row)


ROW_RULES = (
    ToolRule(
        "The column is a column of the dictionary.",
        _in_dictionary,
        "name a column of the dictionary",
    ),
    ToolRule(
        "An entry sets at least one field besides the column.",
        _gives_a_field,
        "set a field of the row",
    ),
    ToolRule(
        f"The meaning has 1 to {_MEANING_MAX} characters.",
        _meaning_length,
        "write the meaning in one or two sentences",
    ),
    ToolRule(
        "A column that holds numbers in the file has the type numeric (ordinal for an ordered "
        "scale); a code that stands for a category stays numeric.",
        _numeric_type,
        "keep the type numeric or ordinal and say in the meaning what the codes stand for",
    ),
    ToolRule(
        "The type date goes only to a column the file reads as dates.",
        _date_type,
        "leave the type of the column as the profile gave it",
    ),
    ToolRule(
        "A measure goes to a single numeric column whose measure code read from the values, "
        "with a reason that reads what the numbers are from the meaning and the unit.",
        _measure_reading,
        "give the reason, or leave measure out",
    ),
    ToolRule(
        "A time_quote backs a time_axis of before, concurrent or after, and is the whole label "
        "the file gives the column or a passage of the documentation, copied exactly.",
        _time_quote,
        "copy the passage exactly from read_document, or leave time_quote out",
    ),
    ToolRule(
        "A unit_quote accompanies a unit and quotes the documentation of that column.",
        _unit_quote,
        "copy the passage exactly from read_document, or leave unit_quote out",
    ),
    ToolRule(
        "A rule (min, max, levels, unique) needs a rule_source.",
        _rule_has_source,
        "add the rule_source: file, codebook or model",
    ),
    ToolRule(
        "A rule_source of codebook needs documentation that was read.",
        _codebook_read,
        "use file or model as the rule_source",
    ),
    ToolRule(
        "With rule_source codebook the quote is a passage of the documentation, copied exactly, "
        "that states the whole rule of the row (its bounds and levels, with those the row "
        "already holds).",
        _codebook_quote,
        "copy the passage that states the rule exactly from read_document, or mark the rule model",
    ),
    ToolRule(
        "A rule the researcher owns (they confirmed it, or a codebook states it and the data "
        "break it) is changed only by the researcher.",
        _not_owned,
        "leave the rule, or propose a check under another id and ask the researcher with "
        "confirm_rule",
    ),
    ToolRule("min is not above max.", _bounds_ordered, "give min at most max"),
    ToolRule(
        "A range or levels rule agrees with the file: a range lies on numbers the file holds "
        "and leaves out less than half of the column; levels are values of the column as the "
        "file spells them, not their labels, and leave out less than half of its rows; a rule "
        "marked file lists every value the file holds.",
        _file_agrees,
        "give a range or levels that fit the values of the column, as the file spells them",
    ),
    ToolRule(
        "A column the recipe already cuts is not given the role exposure or outcome.",
        _question_role_not_cut,
        "take the cut back with write_recipe_step withdraw, or ask about another column",
    ),
    ToolRule(
        "A column the question map names as an exposure or an outcome keeps that role.",
        _map_names_it,
        "change the question map to give the column another role",
    ),
    ToolRule(
        "The roles exposure, outcome and filter come from the question map, not from the "
        "dictionary.",
        _role_from_map,
        "map the question with map_question and the role follows",
    ),
    ToolRule(
        "The role key goes only to a column in which code found an identifier.",
        _key_found,
        "give the column another role, or leave it for the researcher",
    ),
    ToolRule(
        "A key across sources is an identifier, not row numbering.",
        _key_not_numbering,
        "use within_source as the key_scope, or give the column another role",
    ),
)
#: Run only when ``ROW_RULES`` all hold: it reads the table.
ROW_WIDE_RULES = (
    ToolRule(
        "A rule marked file or model that fails on more than check_fail_share_max of the rows it "
        "reads is not kept.",
        _not_wide,
        "give a rule that the values hold, or quote the documentation and mark it codebook",
    ),
)


def _row_schema(ws: Workspace) -> dict[str, Any]:
    schema = copy.deepcopy(SetRowsArgs.model_json_schema())
    columns = [r["column"] for r in dictionary_of(ws)]
    if columns:
        schema["$defs"]["SetRowArgs"]["properties"]["column"]["enum"] = columns
    return schema


def _apply_row(ws: Workspace, args: SetRowArgs, row: dict[str, Any]) -> dict[str, Any]:
    new, marks = dict(row), dict(row["source_marks"])
    reasons = dict(row.get("reasons") or {})
    for attr in _ATTRIBUTES:
        value = getattr(args, attr)
        if value is not None:
            new[attr] = value.strip() if isinstance(value, str) else value
            marks[attr] = "model"
            # the reason of this entry is the reason of each reading it sets, and of no other
            reasons[attr] = args.reason.strip()
    new["reasons"] = {k: v for k, v in reasons.items() if v}
    if args.meaning is not None:
        new["key_confirmed"] = False  # a new meaning is confirmed again
        new["key_assumed"] = False
    if args.measure is not None:
        new["measure_reason"] = args.reason.strip()
    if args.unit_quote:
        new["unit_claim"] = documents.claim_of(ws, args.column, args.unit_quote)
    elif args.unit is not None and new["unit"] != row.get("unit"):
        new.pop("unit_claim", None)
    if args.time_axis is not None:
        new.pop("time_claim", None)  # a new reading stands on its own passage or on none
        claim = documents.claim_of(ws, args.column, args.time_quote) if args.time_quote else None
        if claim is not None:  # the tier stays marked model: the passage is only its evidence
            new["time_claim"] = claim
    if args.role == "key" and not new.get("key_scope"):
        new["key_scope"], marks["key_scope"] = "within_source", "model"
    for rule in _RULES:
        value = getattr(args, rule)
        if value is not None:
            new[rule] = value
    if _rules_given(args):
        new["source_mark"] = args.rule_source
        new.pop("rule_evidence", None)
        if args.rule_source == "codebook":
            new["rule_evidence"] = documents.evidence_of(ws, args.quote or "")
    new["source_marks"] = marks
    return new


_TIMING = {
    "before": "fixed, or earlier than any exposure can act",
    "concurrent": "an exposure may have changed it",
    "after": "later than, or derived from, an outcome",
    "unknown": "no reading of whether an exposure could change it",
}
_SOURCES = {"file": "the data file", "codebook": "the codebook", "model": "the assistant's reading"}
_ROLE_WORDS = {"other": "no analysis role", "filter": "used as a filter"}


def _bounds(entry: SetRowArgs) -> str:
    if entry.min is not None and entry.max is not None:
        return f"valid from {entry.min:g} to {entry.max:g}"
    if entry.min is not None:
        return f"valid from {entry.min:g} up"
    return f"valid up to {entry.max:g}"


def _row_line(entry: SetRowArgs) -> str:
    parts: list[str] = []
    if entry.meaning:
        parts.append(entry.meaning.strip())
    if entry.type:
        parts.append(f"type {entry.type}")
    if entry.unit:
        parts.append(entry.unit.strip())
    if entry.measure:
        parts.append(f"measure {entry.measure}")
    if entry.role:
        parts.append(_ROLE_WORDS.get(entry.role, entry.role))
    if entry.time_axis:
        parts.append(_TIMING[entry.time_axis])
    if entry.min is not None or entry.max is not None:
        parts.append(_bounds(entry))
    if entry.levels:
        parts.append(f"only these values: {', '.join(entry.levels)}")
    if entry.unique:
        parts.append("every value occurs once")
    if entry.key_scope:
        parts.append(f"key {entry.key_scope.replace('_', ' ')}")
    if entry.series:
        place = f", occasion {entry.occasion}" if entry.occasion else ""
        parts.append(f"measures the quantity {entry.series.strip()}{place}")
    if entry.rule_source:
        parts.append(f"source: {_SOURCES[entry.rule_source]}")
    return f"{entry.column}: {', '.join(parts)}"


def _describe_rows(args: SetRowsArgs) -> str:
    """The rows as they would be stored: a rule its passage cannot back shows as the model's."""
    if all(entry.rule_source != "codebook" for entry in args.rows):
        return "\n".join(_row_line(entry) for entry in args.rows)
    ws = current_workspace()
    rows = {r["column"]: r for r in dictionary_of(ws)}
    return "\n".join(
        _row_line(_lowered(ws, entry, rows.get(entry.column, {}))[0]) for entry in args.rows
    )


def _set_dictionary_row(ctx: RunContext, raw: Any) -> dict[str, Any]:
    args = raw if isinstance(raw, SetRowsArgs) else SetRowsArgs.model_validate(raw)
    ws = current_workspace()
    rows = {r["column"]: r for r in dictionary_of(ws)}
    stored: list[dict[str, Any]] = []
    refused: list[dict[str, Any]] = []
    ruled: list[str] = []
    reorder = False
    for entry in args.rows:
        row = rows.get(entry.column)
        note = None
        if row is not None:
            entry, note = _about_its_column(ctx, ws, entry, row)  # noqa: PLW2901
        call = _Row(ctx, ws, entry, row)
        found = violations(ROW_RULES, call)
        if found:
            refused.append(refused_entry(entry.column, found))
            continue
        if wide := violations(ROW_WIDE_RULES, call):
            refused.append(refused_entry(entry.column, wide, note))
            continue
        assert row is not None
        rows[entry.column] = _apply_row(ws, entry, row)
        if entry.time_quote and "time_claim" not in rows[entry.column]:
            unkept = documents.not_about([entry.column], "the passage is not kept as its evidence")
            note = f"{note}; {unkept}" if note else unkept
        stored.append({"column": entry.column, **({"note": note} if note else {})})
        reorder = reorder or bool({"unit", "type", "role"} & entry.model_fields_set)
        if entry.model_fields_set & set(_RULES):
            ruled.append(entry.column)
    if stored:
        put(ws, "dictionary", [rows[r["column"]] for r in dictionary_of(ws)])
        kept = {r["column"] for r in stored}
        if measured := [e.column for e in args.rows if e.measure and e.column in kept]:
            _restate_measures(ws, rows, measured)
        if reorder:
            derived.refresh_cross_rules(ctx, ws)
        if ruled:
            derived.run_checks(ctx, ws)
            for item in stored:
                if item["column"] in ruled:
                    item["checks"] = _runs_of(ws, item["column"])
    return batch_outcome(stored, refused)


def _restate_measures(ws: Workspace, rows: dict[str, dict[str, Any]], columns: list[str]) -> None:
    """The measure the agent set goes onto the card variable, marked the model's, with its reason:
    the card, the checks and the later stages read the one measure of the column."""
    named = [c for c in columns if rows[c].get("measure_reason")]

    def mark(held: dict[str, Any] | None) -> dict[str, Any]:
        card = copy.deepcopy(held or {})
        for v in card.get("variables", []):
            if v["name"] in named and v.get("measure_source") in ("code", "llm"):
                v["measure"] = rows[v["name"]]["measure"]
                v["measure_source"] = "llm"
                v["measure_reason"] = rows[v["name"]]["measure_reason"]
        return card

    ws.update("data_card", mark, Actor.agent)
    anomalies.restate_measures(
        ws, [v for v in (ws.get("data_card") or {}).get("variables", []) if v["name"] in named]
    )


def _runs_of(ws: Any, column: str) -> list[dict[str, Any]]:
    stored = ws.get("data_checks") or {"checks": [], "runs": {}}
    return [
        {"check_id": c["id"], "status": stored["runs"][c["id"]]["status"]}
        for c in stored["checks"]
        if column in c["columns"] and c["id"] in stored["runs"]
    ]


# -- confirm_key_meaning -----------------------------------------------------------------------


class ConfirmArgs(BaseModel):
    column: str


def _describe_key(args: ConfirmArgs) -> str:
    """The meaning to confirm, so the researcher approves what they read."""
    row = row_of(current_workspace(), args.column) or {}
    meaning = (row.get("meaning") or "").strip() or "no meaning is written yet"
    return f"{args.column}: {meaning}"


_KEY_SUMMARY = (
    "Ask the researcher to confirm the meaning a model wrote for a key column. Code puts every "
    "key meaning on the card of readings first; call this only for a key the researcher put "
    "aside there."
)
_KEY_EXAMPLE = 'confirm_key_meaning(column="ResponseId")'


@dataclass(frozen=True)
class _Key:
    ws: Workspace
    column: str


def _key_listed(call: _Key) -> str | None:
    if row_of(call.ws, call.column) is not None:
        return None
    return f"{call.column} is not in the dictionary"


def _is_key(call: _Key) -> str | None:
    row = row_of(call.ws, call.column)
    if row is None or row.get("role") == "key":
        return None
    return f"{call.column} is not a key; there is nothing to confirm"


def _key_open(call: _Key) -> str | None:
    row = row_of(call.ws, call.column)
    if row is None or not row.get("key_confirmed"):
        return None
    return f"the researcher confirmed the meaning of {call.column} already; nothing is left to ask"


KEY_RULES = (
    ToolRule(
        "The column is a column of the dictionary.",
        _key_listed,
        "name a column of the dictionary",
    ),
    ToolRule(
        "The column has the role key.",
        _is_key,
        "name a column whose role is key",
    ),
    ToolRule(
        "The meaning of the key is not confirmed by the researcher yet.",
        _key_open,
        "leave this key: its meaning stands as they confirmed it",
    ),
)


def _key_schema(ws: Workspace) -> dict[str, Any]:
    keys = [r["column"] for r in dictionary_of(ws) if r.get("role") == "key"]
    return {
        "type": "object",
        "properties": {"column": {"type": "string", **({"enum": keys} if keys else {})}},
        "required": ["column"],
    }


def _precheck_key(raw: Any) -> str | None:
    """Refuse before the researcher is asked: a key they confirmed on the card needs no question."""
    args = raw if isinstance(raw, ConfirmArgs) else ConfirmArgs.model_validate(raw)
    found = violations(KEY_RULES, _Key(current_workspace(), args.column))
    return "; ".join(f"{error} ({rule.fix})" for rule, error in found) or None


def _confirm_key_meaning(ctx: RunContext, raw: Any) -> dict[str, Any]:
    args = raw if isinstance(raw, ConfirmArgs) else ConfirmArgs.model_validate(raw)
    ws = current_workspace()
    if found := violations(KEY_RULES, _Key(ws, args.column)):
        return observation(found)
    row = row_of(ws, args.column)
    assert row is not None
    if answered_by() != "researcher":
        # a default or an assumed answer is not the researcher saying it
        return {
            "ok": True,
            "confirmed": False,
            "note": "the researcher did not answer, so the key meaning stays a proposal",
        }
    new = {**row, "key_confirmed": True}
    new["source_marks"] = {**row["source_marks"], "meaning": "researcher"}
    # The researcher approved this call, so the new version is theirs.
    put(
        ws,
        "dictionary",
        [new if r["column"] == args.column else r for r in dictionary_of(ws)],
        Actor.user,
        answer_ref=answer_ref(),
    )
    return accepted(column=args.column, meaning=new["meaning"])


# -- set_source_attributes ---------------------------------------------------------------------


Measurement = Literal["self_report", "instrument", "administrative"]


class MeasurementGroup(BaseModel):
    columns: list[str] = Field(min_length=1, description="Dictionary columns made the same way.")
    measurement: Measurement


class AttributesArgs(BaseModel):
    measurement: Measurement = Field(
        description="How the table as a whole was measured: self_report when any column is."
    )
    measurement_groups: list[MeasurementGroup] = Field(
        default_factory=list,
        description="Columns made in different ways, each group with its measurement (for "
        "example grades from school records, the other columns from a questionnaire). Leave "
        "empty when one way made the whole table.",
    )
    design: Literal["cross_section", "panel", "repeated_cross_section"]
    sampling: Literal["probability", "self_selected", "convenience", "census", "unknown"]
    larger_set: str = Field(
        "",
        max_length=_LARGER_SET_MAX,
        description="The larger set the sample is drawn from, in plain words, for example "
        "'all Stack Overflow users in 2025'. Empty only when the table is a census.",
    )
    represents: Literal["yes", "no", "unknown"] = Field(
        "unknown", description="Whether the sample represents the larger set."
    )
    groupings: list[str] = Field(
        default_factory=list,
        description="Dictionary columns that group rows: rows with the same value share a "
        "context (units observed within the same larger unit, such as members of one household "
        "or one site), so they may resemble each other more than other rows do. Name a column "
        "only when the documentation, the researcher or the structure of the data says it groups "
        "rows; a column that merely holds categories is not one. Leave empty when none is known.",
    )
    source: AttributeSource = Field(description="Where these statements come from.")
    quote: str | None = Field(
        None,
        description="With source codebook: the exact passage of the documentation that states "
        "them, copied from read_document. With source researcher: their own typed words that "
        "state them, copied exactly.",
    )
    stated: list[
        Literal["measurement", "design", "sampling", "larger_set", "represents", "groupings"]
    ] = Field(
        default_factory=list,
        description="With source researcher: the statements their quoted words state. Only these "
        "are recorded as theirs; the others stay your reading, to confirm.",
    )


_ATTRIBUTES_SUMMARY = (
    "State how the primary source was measured (self_report, instrument or administrative; "
    "measurement_groups when columns were made in different ways), its design and its sampling "
    "(convenience when the people were those within reach), the larger set the sample is drawn "
    "from (empty only for a census) and whether the sample represents it (yes, no or unknown; a "
    "self-selected or convenience sample is never yes), the columns that group rows when "
    "something states them, with where the statements come from. When "
    "the researcher typed them, use source researcher with their words copied exactly and the "
    "statements those words state: those are recorded as theirs, not as your reading. The "
    "fitness verdict reads them."
)
_ATTRIBUTES_EXAMPLE = (
    'set_source_attributes(measurement="self_report", design="cross_section", '
    'sampling="self_selected", larger_set="all Stack Overflow users in 2025", '
    'represents="unknown", source="model")'
)


@dataclass(frozen=True)
class _Attributes:
    ctx: RunContext
    ws: Workspace
    args: AttributesArgs


def _attributes_codebook(call: _Attributes) -> str | None:
    if call.args.source == "codebook" and not has_codebook(call.ws):
        return "no codebook was read for this dataset; use file or model as the source"
    return None


def _attributes_quote(call: _Attributes) -> str | None:
    if call.args.source != "codebook" or not has_codebook(call.ws):
        return None
    return documents.quote_refusal(call.ws, call.args.quote, call.ctx.settings.quote_min_chars)


def _self_selected(call: _Attributes) -> str | None:
    if call.args.sampling in NON_PROBABILITY and call.args.represents == "yes":
        return (
            "a self-selected or convenience sample cannot be said to represent the larger set: "
            "use represents no or unknown, or change the sampling"
        )
    return None


def _groups(call: _Attributes) -> str | None:
    groups = call.args.measurement_groups
    if not groups:
        return None
    known = {r["column"] for r in dictionary_of(call.ws)}
    columns = [c for g in groups for c in g.columns]
    if unknown := sorted({c for c in columns if c not in known}):
        return f"these columns are not in the dictionary: {', '.join(unknown)}"
    if twice := sorted({c for c in columns if columns.count(c) > 1}):
        return f"a column belongs to one group: {', '.join(twice)} are in several"
    if call.args.measurement != "self_report" and any(
        g.measurement == "self_report" for g in groups
    ):
        return "a group is self-reported, so the measurement of the whole table is self_report"
    return None


def _groupings(call: _Attributes) -> str | None:
    known = {r["column"] for r in dictionary_of(call.ws)}
    if unknown := sorted({c for c in call.args.groupings if c not in known}):
        return f"these columns are not in the dictionary: {', '.join(unknown)}"
    return None


def _attributes_typed(call: _Attributes) -> str | None:
    if call.args.source != "researcher":
        return None
    quote = " ".join((call.args.quote or "").split()).casefold()
    said = [" ".join(w.split()).casefold() for w in typed_words(call.ws)]
    if not quote or not any(quote in w for w in said):
        return "the quote is not words the researcher typed"
    return None if call.args.stated else "name the statements their words state"


ATTRIBUTES_RULES = (
    ToolRule(
        "With source researcher the quote is words the researcher typed, copied exactly, and the "
        "statements it states are named.",
        _attributes_typed,
        "copy their words again without a change, and name what they state",
    ),
    ToolRule(
        "A source of codebook needs documentation that was read.",
        _attributes_codebook,
        "use file or model as the source",
    ),
    ToolRule(
        "With source codebook the quote is a passage of the documentation, copied exactly, long "
        "enough to stand for a passage.",
        _attributes_quote,
        "copy the passage exactly from read_document, or use file or model as the source",
    ),
    ToolRule(
        "A self-selected or convenience sample is never said to represent the larger set.",
        _self_selected,
        "use represents no or unknown, or change the sampling",
    ),
    ToolRule(
        "Each group of measurement names dictionary columns that no other group names, and the "
        "measurement of the whole table is self_report when any group is.",
        _groups,
        "name each column once, in columns of the dictionary, and keep the whole table "
        "self_report while a group is",
    ),
    ToolRule(
        "Each grouping is a column of the dictionary.",
        _groupings,
        "name columns of the dictionary",
    ),
)


def _set_source_attributes(ctx: RunContext, raw: Any) -> dict[str, Any]:
    args = raw if isinstance(raw, AttributesArgs) else AttributesArgs.model_validate(raw)
    ws = current_workspace()
    if found := violations(ATTRIBUTES_RULES, _Attributes(ctx, ws, args)):
        return observation(found)
    evidence = documents.evidence_of(ws, args.quote or "") if args.source == "codebook" else None
    if args.source == "researcher":
        evidence = {"quote": (args.quote or "").strip(), "locator": "the researcher's own words"}
    groups = [g.model_dump() for g in args.measurement_groups]
    before = ws.get("source_attributes") or {}
    groupings = list(dict.fromkeys(args.groupings))
    regrouped = groups != (before.get("measurement_groups") or []) or groupings != (
        before.get("groupings") or []
    )
    stated = {
        "measurement": args.measurement,
        "measurement_groups": groups,
        "design": args.design,
        "sampling": args.sampling,
        "larger_set": args.larger_set.strip(),
        "represents": args.represents,
        "groupings": groupings,
    }
    # code cannot tell whether a passage states these, so they stay the agent's reading and are
    # confirmed again; where it says they come from is shown to the researcher with the passage.
    # The researcher's own typed words are their statement: the ones those words state are theirs,
    # and the set is confirmed when they state every one that is known
    own = set(args.stated) - _not_known(stated) if args.source == "researcher" else set()
    put(
        ws,
        "source_attributes",
        {
            **stated,
            "source_marks": {
                k: "researcher" if k in own else "model" for k in (*ATTRIBUTE_KEYS, "groupings")
            },
            "stated_from": args.source,
            "confirmed": own - {"groupings"} == set(ATTRIBUTE_KEYS),
            **({"evidence": evidence} if evidence else {}),
        },
    )
    if regrouped:
        # the groups say which columns come before an outcome in the same measure, and the
        # screening reads them: a screening that ran before them must run again
        screen.defer(ws)
    return accepted()


# -- what the one question about the source shows and confirms ---------------------------------


class ConfirmAttributesArgs(BaseModel):
    pass


_MEASUREMENT = {
    "self_report": "what people said about themselves (self-report)",
    "instrument": "an instrument or test",
    "administrative": "records kept for another purpose (administrative data)",
}
_DESIGN = {
    "cross_section": "one point in time: each unit once",
    "panel": "the same units followed over time",
    "repeated_cross_section": "different units at several points in time",
}
_SAMPLING = {
    "probability": "a random draw from the larger group",
    "self_selected": "people chose to take part",
    "convenience": "the people who were within reach",
    "census": "every unit of the group",
    "unknown": "not known",
}
_REPRESENTS = {"yes": "yes", "no": "no", "unknown": "not known"}
_ORIGIN = {
    "model": "the agent's reading of the data card",
    "file": "the file itself",
    "codebook": "the codebook",
    "researcher": "you",
}


def _describe_attributes(args: ConfirmAttributesArgs) -> str:
    """The stated source attributes in plain words, so the researcher confirms what they read."""
    stored = current_workspace().get("source_attributes")
    if not stored:
        return "the source attributes (none are stated yet)"
    stated_from = stored.get("stated_from", "model")
    origin = _ORIGIN.get(stated_from, "the agent")
    if stated_from == "researcher":
        origin += ", in your own words as the agent read them"
    elif stated_from != "model":
        origin += ", as the agent read it; code did not check it"
    passage = (stored.get("evidence") or {}).get("quote")
    measurement = _MEASUREMENT.get(stored.get("measurement"), stored.get("measurement"))
    not_known = "unknown" in (stored.get("sampling"), stored.get("represents"))
    how_to_answer = (
        [
            "A statement above says 'not known' or 'none stated'. If you know the answer, "
            "answer no and type it, for example 'the sample is every student of one school'. "
            "If you do not know it "
            "either, approve: each statement about the sample stays marked as not known, the "
            "data card keeps it as not confirmed and you make no claim about the larger group."
        ]
        if not_known or not stored.get("larger_set")
        else []
    )
    return "\n".join(
        [
            # the table-level word is the fallback for columns no group names: with groups, the
            # groups' kinds are what is shown
            "Collected by, per group of columns:"
            if stored.get("measurement_groups")
            else f"Collected by: {measurement}.",
            *[
                f"  {', '.join(g['columns'])}: {_MEASUREMENT.get(g['measurement'])}."
                for g in stored.get("measurement_groups") or []
            ],
            f"Timing: {_DESIGN.get(stored.get('design'), stored.get('design'))}.",
            f"Sample: {_SAMPLING.get(stored.get('sampling'), stored.get('sampling'))}.",
            f"Larger group: {stored.get('larger_set') or 'none stated'}.",
            "Sample stands for that group: "
            f"{_REPRESENTS.get(stored.get('represents'), stored.get('represents'))}.",
            *(
                [f"Columns that group rows: {', '.join(stored['groupings'])}."]
                if stored.get("groupings")
                else []
            ),
            f"These come from {origin}. They are a proposal until you confirm them.",
            *([f'The passage cited: "{passage}"'] if passage else []),
            *how_to_answer,
        ]
    )


def attributes_question() -> str:
    """The stated source attributes in plain words, for a question that also asks about them."""
    return _describe_attributes(ConfirmAttributesArgs())


def confirm_attributes(
    ws: Workspace, stored: dict[str, Any], **given: Any
) -> tuple[dict[str, Any], set[str]]:
    """Store the statements as the researcher's, who saw them in the question and approved them,
    and the statements that stay open. Approving a sample that is not known makes no claim about
    the larger group, so those statements stay open."""
    open_ = _not_known(stored)
    confirmed = {
        **stored,
        "confirmed": not open_,
        "source_marks": {
            k: "model" if k in open_ else "researcher" for k in (*ATTRIBUTE_KEYS, "groupings")
        },
    }
    put(ws, "source_attributes", confirmed, Actor.user, **given)
    return confirmed, open_


_SAMPLE_KEYS = ("sampling", "larger_set", "represents")


def _not_known(stored: dict[str, Any]) -> set[str]:
    """The statements about the sample that stay open when the researcher approves: all three
    while the sampling or the representativeness is not known, or the larger set is not named. A
    census is the whole set, so whether it represents that set is not open."""
    census = stored.get("sampling") == "census"
    unknown = stored.get("sampling") == "unknown" or (
        stored.get("represents") == "unknown" and not census
    )
    unnamed = not stored.get("larger_set") and not census
    return set(_SAMPLE_KEYS) if unknown or unnamed else set()


def dictionary_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "describe_columns",
                describe_rules(_DESCRIBE_SUMMARY, DESCRIBE_RULES, [_DESCRIBE_EXAMPLE]),
                DescribeArgs,
                _describe_columns,
                mutates=True,
            ),
            DESCRIBE_COLUMNS.name,
            schema=_describe_schema,
        ),
        HarnessTool(
            Tool(
                "set_dictionary_row",
                describe_rules(_ROW_SUMMARY, (*ROW_RULES, *ROW_WIDE_RULES), [_ROW_EXAMPLE]),
                SetRowsArgs,
                _set_dictionary_row,
                mutates=True,
            ),
            SET_DICTIONARY_ROW.name,
            describe=on(SetRowsArgs, _describe_rows),
            schema=_row_schema,
        ),
        HarnessTool(
            Tool(
                "confirm_key_meaning",
                describe_rules(_KEY_SUMMARY, KEY_RULES, [_KEY_EXAMPLE]),
                ConfirmArgs,
                _confirm_key_meaning,
                mutates=True,
            ),
            CONFIRM_KEY_MEANING.name,
            describe=on(ConfirmArgs, _describe_key),
            schema=_key_schema,
            precheck=_precheck_key,
        ),
        HarnessTool(
            Tool(
                "set_source_attributes",
                describe_rules(_ATTRIBUTES_SUMMARY, ATTRIBUTES_RULES, [_ATTRIBUTES_EXAMPLE]),
                AttributesArgs,
                _set_source_attributes,
                mutates=True,
            ),
            SET_SOURCE_ATTRIBUTES.name,
        ),
    ]
