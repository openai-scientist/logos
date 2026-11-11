"""The dictionary tools: meanings from a model, attributes the agent states, the researcher's
confirmation of a key, the source attributes the fitness verdict reads and the researcher's
confirmation of them.

A column starts with the type and the label that code and the file gave. Every attribute that
the agent writes carries the source mark ``model``; the researcher's confirmation of a key
meaning turns that mark into ``researcher``."""

from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal

from logos_contract.actions import ActionGroup, ActionType, Level
from logos_contract.handoff_dataset import TIME_TIERS
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import (
    Actor,
    HarnessTool,
    Workspace,
    answered_by,
    current_workspace,
)
from logos_tables.checks import compile_dictionary
from pydantic import BaseModel, Field

from logos_dataset import derived, describe, documents, kinds, progress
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
    owned_by_researcher,
    profiled_type,
    refusal_of,
    refuse,
    rule_refusal,
    wide_rule_refusal,
)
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

CONFIRM_SOURCE_ATTRIBUTES = ActionType(
    name="dataset.confirm_source_attributes",
    group=ActionGroup.content_judgment,
    floor=Level.must_ask,
)

_MEANING_MAX = 300
_LARGER_SET_MAX = 200
RuleSource = Literal["file", "codebook", "model"]


# -- describe_columns --------------------------------------------------------------------------


class DescribeArgs(BaseModel):
    columns: list[str] | None = Field(
        None,
        description="Columns to describe; none means every column that lacks a meaning, a time "
        "axis (a key needs none) or the unit of a numeric column.",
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


def _describe_columns(ctx: RunContext, args: DescribeArgs) -> dict[str, Any]:
    ws = current_workspace()
    rows = {r["column"]: r for r in dictionary_of(ws)}
    if unknown := [n for n in args.columns or [] if n not in rows]:
        return refuse(f"these columns are not in the dictionary: {', '.join(unknown)}")
    wanted = set(args.columns or undescribed(ws))
    names = [c for c in rows if c in wanted]  # the order of the file: the same table, same batches
    if not names:
        return {"described": 0, "note": "every column has a meaning, a time axis and a unit"}
    card = copy.deepcopy(ws.get("data_card"))
    log = describe.Log()
    client = ctx.llm("stage")
    size = ctx.settings.describe_batch
    notes = with_lead_feedback("", ctx)
    batches = [names[start : start + size] for start in range(0, len(names), size)]
    logs = [describe.Log() for _ in batches]

    def read(position: int) -> None:
        ctx.checkpoint()
        describe.describe_batch(ctx, client, card, batches[position], notes, logs[position])

    # a batch shows the model only its own columns and changes only them, so the batches can wait
    # for the model side by side; their records are joined in the order of the file, as when one
    # follows the other
    threads = min(ctx.settings.describe_parallel, len(batches))
    with progress.reporting(ctx, progress.DESCRIBING):
        if threads > 1:
            with ThreadPoolExecutor(max_workers=threads) as pool:
                list(pool.map(read, range(len(batches))))
        else:
            for position in range(len(batches)):
                read(position)
    for part in logs:
        log.merge(part)
    if not card.get("unit_of_observation"):
        ctx.checkpoint()
        describe.dataset_fields(ctx, client, card, log)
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
        rows[name] = _with_time_axis(row, log)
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
    put(ws, "data_card", card, Actor.agent)
    put(ws, "dictionary", list(rows.values()), Actor.agent)
    if no_unit:  # the prompt asks for no unit where the values have none
        entries = [{"kind": "no_unit", "columns": [n], "reason": NO_UNIT_REASON} for n in no_unit]
        put(ws, "check_waivers", [*(ws.get("check_waivers") or []), *entries], Actor.agent)
    # code judges each kind the model named and applies the limits of those that fit
    kinds.store(ctx, ws, {n: log.kinds[n] for n in names if n in log.kinds})
    derived.refresh_order_candidates(ctx, ws)
    # the draft of the question map is written once, here: when the last columns are described
    from logos_dataset import mapping  # a late import: mapping reads the tools of the question

    mapping.draft(ctx, ws)
    held = kinds.records(ws)
    return {
        "described": len(described),
        "not_described": [n for n in names if n not in described],
        "no_unit": no_unit,
        "kinds_refused": [n for n in names if n in held and not held[n].get("fit")],
        "values_fixed_by_code": kinds.undoable(ws),
        "gaps": log.gaps[:5],
    }


# -- set_dictionary_row ------------------------------------------------------------------------


class SetRowArgs(BaseModel):
    column: str
    meaning: str | None = Field(None, description="What the column holds, in words.")
    type: Literal["numeric", "string", "date", "categorical", "ordinal", "boolean"] | None = None
    unit: str | None = None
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


_ATTRIBUTES = ("meaning", "type", "unit", "role", "time_axis", "key_scope")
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
    runs = derived.trial_runs(ctx, ws, checks)
    for check in checks:
        if held := derived.wide_count(ws, runs[check["id"]]):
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
    """The entry as it stands; every other quote problem is refused by ``_refusal``."""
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


def _refusal(ctx: RunContext, args: SetRowArgs, row: dict[str, Any]) -> str | None:
    ws = current_workspace()
    given = {f for f in args.model_fields_set - {"column"} if getattr(args, f) is not None}
    if not given:
        return "give at least one field to set"
    if args.meaning is not None and not 0 < len(args.meaning.strip()) <= _MEANING_MAX:
        return f"meaning has 1 to {_MEANING_MAX} characters"
    if args.type not in (None, *_NUMERIC_TYPES) and profiled_type(ws, args.column) == "numeric":
        # a numeric column needs a unit and a range; another type would drop both unchecked
        return (
            f"{args.column} holds numbers in the file, so its type is numeric (ordinal for an "
            "ordered scale); a code that stands for a category stays numeric and is a finding"
        )
    if args.type == "date" and profiled_type(ws, args.column) != "date":
        # a date type drops the column from the adjustment set and feeds the longitudinal reading
        return (
            f"{args.column} is not read as dates in the file, so its type stays what the profile "
            "gave it; a column of dates is typed by code"
        )
    if reason := _time_refusal(ctx, ws, args):
        return reason
    if _rules_given(args) and args.rule_source is None:
        return "a rule (min, max, levels, unique) needs a rule_source"
    if args.rule_source == "codebook" and not has_codebook(ws):
        return "no codebook was read for this dataset; use file or model as the rule_source"
    if args.rule_source == "codebook" and (reason := _quote_refusal(ctx, ws, args, row)):
        return reason
    if _rules_given(args) and answered_by() != "researcher" and _owned_rule(ws, args.column):
        return OWNED_RULE[0].upper() + OWNED_RULE[1:]
    held = _held_rule(args, row)
    if held["low"] is not None and held["high"] is not None and held["low"] > held["high"]:
        return "min is above max (with the bound the row already holds)"
    if refused := _rule_refusal(ws, args):
        return refused
    if args.role in ("exposure", "outcome") and args.column in cut_columns(ws):
        return already_cut([args.column])
    if args.role not in (None, "exposure", "outcome") and args.column in _question_variables(ws):
        return (
            f"the question map names {args.column} as an exposure or an outcome; change the map "
            "to give it another role"
        )
    if args.role in _MAP_ROLES:
        return (
            f"the role {args.role} comes from the question map, not from the "
            "dictionary; map the question with map_question and the role follows"
        )
    if args.role == "key" and answered_by() != "researcher" and args.column not in key_columns(ws):
        return (
            "code found no identifier here, and a repeated or ordinary column "
            "stays out of the key role (a key leaves the leakage screen, the adjustment set and "
            "the negative controls); give it another role, or leave it for the researcher"
        )
    scope = args.key_scope or row.get("key_scope")
    report = next(
        (
            k
            for k in (ws.get("table_model") or {}).get("keys", [])
            if k["source_id"] == PRIMARY and k["column"] == args.column
        ),
        {},
    )
    if (
        (args.role or row.get("role")) == "key"
        and scope == "across_sources"
        and report.get("row_sequence")
    ):
        return f"{args.column} is row numbering, not an identifier across sources"
    return None


class SetRowsArgs(BaseModel):
    rows: list[SetRowArgs] = Field(
        min_length=1,
        description="One entry per column. Send every column of the item in one call: each entry "
        "is checked on its own, the good ones are stored and each refused one comes back with "
        "its reason.",
    )


def _apply_row(ws: Workspace, args: SetRowArgs, row: dict[str, Any]) -> dict[str, Any]:
    new, marks = dict(row), dict(row["source_marks"])
    for attr in _ATTRIBUTES:
        value = getattr(args, attr)
        if value is not None:
            new[attr] = value.strip() if isinstance(value, str) else value
            marks[attr] = "model"
    if args.meaning is not None:
        new["key_confirmed"] = False  # a new meaning is confirmed again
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


def _set_dictionary_row(ctx: RunContext, args: SetRowsArgs) -> dict[str, Any]:
    ws = current_workspace()
    rows = {r["column"]: r for r in dictionary_of(ws)}
    accepted: list[dict[str, Any]] = []
    refused: list[dict[str, Any]] = []
    ruled: list[str] = []
    reorder = False
    for entry in args.rows:
        row = rows.get(entry.column)
        if row is None:
            refused.append(refusal_of(entry.column, f"{entry.column} is not in the dictionary"))
            continue
        entry, note = _about_its_column(ctx, ws, entry, row)  # noqa: PLW2901
        reason = _refusal(ctx, entry, row)
        if reason is None and (wide := _wide_refusal(ctx, ws, entry, row)):
            reason = f"{note}; {wide}" if note else wide  # the note says why it is marked model
        if reason:
            refused.append(refusal_of(entry.column, reason))
            continue
        rows[entry.column] = _apply_row(ws, entry, row)
        if entry.time_quote and "time_claim" not in rows[entry.column]:
            unkept = documents.not_about([entry.column], "the passage is not kept as its evidence")
            note = f"{note}; {unkept}" if note else unkept
        accepted.append({"column": entry.column, **({"note": note} if note else {})})
        reorder = reorder or bool({"unit", "type", "role"} & entry.model_fields_set)
        if entry.model_fields_set & set(_RULES):
            ruled.append(entry.column)
    if accepted:
        put(ws, "dictionary", [rows[r["column"]] for r in dictionary_of(ws)])
        if reorder:
            derived.refresh_order_candidates(ctx, ws)
        if ruled:
            derived.run_checks(ctx, ws)
            for item in accepted:
                if item["column"] in ruled:
                    item["checks"] = _runs_of(ws, item["column"])
    return batch_outcome(accepted, refused)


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


def _confirm_key_meaning(ctx: RunContext, args: ConfirmArgs) -> dict[str, Any]:
    ws = current_workspace()
    row = row_of(ws, args.column)
    if row is None:
        return refuse(f"{args.column} is not in the dictionary")
    if row.get("role") != "key":
        return refuse(f"{args.column} is not a key; there is nothing to confirm")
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
    )
    return {"ok": True, "column": args.column, "meaning": new["meaning"]}


# -- set_source_attributes ---------------------------------------------------------------------


class AttributesArgs(BaseModel):
    measurement: Literal["self_report", "instrument", "administrative"]
    design: Literal["cross_section", "panel", "repeated_cross_section"]
    sampling: Literal["probability", "self_selected", "census", "unknown"]
    larger_set: str = Field(
        "",
        max_length=_LARGER_SET_MAX,
        description="The larger set the sample is drawn from, in plain words, for example "
        "'all Stack Overflow users in 2025'. Empty only when the table is a census.",
    )
    represents: Literal["yes", "no", "unknown"] = Field(
        "unknown", description="Whether the sample represents the larger set."
    )
    source: RuleSource = Field(description="Where these statements come from.")
    quote: str | None = Field(
        None,
        description="With source codebook: the exact passage of the documentation that states "
        "them, copied from read_document.",
    )


def _attributes_refusal(ctx: RunContext, args: AttributesArgs, ws: Any) -> str | None:
    if args.source == "codebook" and not has_codebook(ws):
        return "no codebook was read for this dataset; use file or model as the source"
    if args.source == "codebook" and (
        reason := documents.quote_refusal(ws, args.quote, ctx.settings.quote_min_chars)
    ):
        return reason
    if args.sampling == "self_selected" and args.represents == "yes":
        return (
            "a self-selected sample cannot be said to represent the larger set: use represents "
            "no or unknown, or change the sampling"
        )
    return None


def _set_source_attributes(ctx: RunContext, args: AttributesArgs) -> dict[str, Any]:
    ws = current_workspace()
    if reason := _attributes_refusal(ctx, args, ws):
        return refuse(reason)
    evidence = documents.evidence_of(ws, args.quote or "") if args.source == "codebook" else None
    put(
        ws,
        "source_attributes",
        {
            "measurement": args.measurement,
            "design": args.design,
            "sampling": args.sampling,
            "larger_set": args.larger_set.strip(),
            "represents": args.represents,
            # code cannot tell whether a passage states these, so they stay the agent's reading;
            # where it says they come from is shown to the researcher with the passage
            "source_marks": {k: "model" for k in ATTRIBUTE_KEYS},
            "stated_from": args.source,
            "confirmed": False,  # new statements are confirmed again
            **({"evidence": evidence} if evidence else {}),
        },
    )
    return {"ok": True}


# -- confirm_source_attributes -----------------------------------------------------------------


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
    if stated_from != "model":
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
            f"Collected by: {measurement}.",
            f"Timing: {_DESIGN.get(stored.get('design'), stored.get('design'))}.",
            f"Sample: {_SAMPLING.get(stored.get('sampling'), stored.get('sampling'))}.",
            f"Larger group: {stored.get('larger_set') or 'none stated'}.",
            "Sample stands for that group: "
            f"{_REPRESENTS.get(stored.get('represents'), stored.get('represents'))}.",
            f"These come from {origin}. They are a proposal until you confirm them.",
            *([f'The passage cited: "{passage}"'] if passage else []),
            *how_to_answer,
        ]
    )


def _confirm_source_attributes(ctx: RunContext, args: ConfirmAttributesArgs) -> dict[str, Any]:
    ws = current_workspace()
    stored = ws.get("source_attributes")
    if stored is None:
        return refuse("no source attributes are stated yet; call set_source_attributes first")
    if answered_by() != "researcher":
        # a default or an assumed answer is not the researcher reading the statements
        return {
            "ok": True,
            "confirmed": False,
            "note": "the researcher did not answer, so the statements stay a proposal",
        }
    open_ = _not_known(stored)
    confirmed = {
        **stored,
        "confirmed": not open_,
        "source_marks": {k: "model" if k in open_ else "researcher" for k in ATTRIBUTE_KEYS},
    }
    # The researcher saw these statements in the question and approved them. Approving a sample
    # that is not known makes no claim about the larger group, so those statements stay open.
    put(ws, "source_attributes", confirmed, Actor.user)
    return {
        "ok": True,
        "confirmed": not open_,
        **({"not_known": sorted(open_)} if open_ else {}),
        **{k: confirmed.get(k) for k in ATTRIBUTE_KEYS},
    }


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
                "Have a model write the meaning, the time axis and the unit of columns, from "
                "the data card (names, labels, types, value counts and summaries; never a row, "
                "and no extreme value of an identifier). One call per batch of columns. With no "
                "columns it covers every column without a meaning, a time axis (a key needs "
                "none) or the unit of a numeric column.",
                DescribeArgs,
                _describe_columns,
                mutates=True,
            ),
            DESCRIBE_COLUMNS.name,
        ),
        HarnessTool(
            Tool(
                "set_dictionary_row",
                "Set attributes of dictionary rows, one entry per column: meaning, type, unit, "
                "role, time axis, a valid range or levels or uniqueness (with rule_source) and "
                "the scope of a key. Send every column of the item in one call; the contract "
                "status names the columns left. Each entry is checked on its own: the accepted "
                "ones are stored, each refused one comes back with its reason. A rule is run at "
                "once as a data check.",
                SetRowsArgs,
                _set_dictionary_row,
                mutates=True,
            ),
            SET_DICTIONARY_ROW.name,
            describe=_describe_rows,
        ),
        HarnessTool(
            Tool(
                "confirm_key_meaning",
                "Ask the researcher to confirm the meaning a model wrote for a key column.",
                ConfirmArgs,
                _confirm_key_meaning,
                mutates=True,
            ),
            CONFIRM_KEY_MEANING.name,
            describe=_describe_key,
        ),
        HarnessTool(
            Tool(
                "set_source_attributes",
                "State how the primary source was measured (self_report, instrument or "
                "administrative), its design and its sampling, the larger set the sample is "
                "drawn from (empty only for a census) and whether the sample represents it "
                "(yes, no or unknown; a self-selected sample is never yes), with where the "
                "statements come from. The fitness verdict reads them.",
                AttributesArgs,
                _set_source_attributes,
                mutates=True,
            ),
            SET_SOURCE_ATTRIBUTES.name,
        ),
        HarnessTool(
            Tool(
                "confirm_source_attributes",
                "Ask the researcher to confirm the measurement, design, sampling, larger set and "
                "representativeness you stated with set_source_attributes. Until they confirm, the "
                "data card marks the statements as not confirmed.",
                ConfirmAttributesArgs,
                _confirm_source_attributes,
                mutates=True,
            ),
            CONFIRM_SOURCE_ATTRIBUTES.name,
            describe=_describe_attributes,
        ),
    ]
