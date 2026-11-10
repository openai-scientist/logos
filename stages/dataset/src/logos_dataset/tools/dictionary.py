"""The dictionary tools: meanings from a model, attributes the agent states, the researcher's
confirmation of a key, the source attributes the fitness verdict reads and the researcher's
confirmation of them.

A column starts with the type and the label that code and the file gave. Every attribute that
the agent writes carries the source mark ``model``; the researcher's confirmation of a key
meaning turns that mark into ``researcher``."""

from __future__ import annotations

import copy
from typing import Any, Literal

from logos_contract.actions import ActionGroup, ActionType, Level
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import (
    Actor,
    HarnessTool,
    Workspace,
    answered_by,
    current_workspace,
)
from pydantic import BaseModel, Field

from logos_dataset import derived, describe, documents
from logos_dataset.prompts import with_lead_feedback
from logos_dataset.tools.common import (
    batch_outcome,
    cut_columns,
    has_codebook,
    refusal_of,
    refuse,
    rule_refusal,
)
from logos_dataset.workspace import (
    ATTRIBUTE_KEYS,
    PRIMARY,
    dictionary_of,
    put,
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
        None, description="Columns to describe; none means every column without a meaning."
    )


def _describe_columns(ctx: RunContext, args: DescribeArgs) -> dict[str, Any]:
    ws = current_workspace()
    rows = {r["column"]: r for r in dictionary_of(ws)}
    names = args.columns or [c for c, r in rows.items() if not (r.get("meaning") or "").strip()]
    if unknown := [n for n in names if n not in rows]:
        return refuse(f"these columns are not in the dictionary: {', '.join(unknown)}")
    if not names:
        return {"described": 0, "note": "every column has a meaning"}
    card = copy.deepcopy(ws.get("data_card"))
    log = describe.Log()
    client = ctx.llm("stage")
    size = ctx.settings.describe_batch
    notes = with_lead_feedback("", ctx)
    for start in range(0, len(names), size):
        ctx.checkpoint()
        describe.describe_batch(ctx, client, card, names[start : start + size], notes, log)
    if not card.get("unit_of_observation"):
        ctx.checkpoint()
        describe.dataset_fields(ctx, client, card, log)
    by_name = {v["name"]: v for v in card["variables"]}
    described = []
    for name in names:
        v, row = by_name[name], dict(rows[name])
        meaning = (v.get("description") or v.get("label") or "").strip()
        if meaning and not (row.get("meaning") or "").strip():
            row["meaning"] = meaning
            row["source_marks"] = {**row["source_marks"], "meaning": "model"}
            described.append(name)
        if (
            row.get("type") == "numeric"
            and not (row.get("unit") or "").strip()
            and name in log.units
        ):
            row["unit"] = log.units[name]
            row["source_marks"] = {**row["source_marks"], "unit": "model"}
        if v.get("measure") != row.get("measure"):
            row["measure"] = v["measure"]
            row["source_marks"] = {**row["source_marks"], "measure": "model"}
        rows[name] = row
    card["gaps"] = list(dict.fromkeys([*card["gaps"], *log.gaps]))
    if log.replies and describe.ACCESS not in card["access"]:
        card["access"].append(describe.ACCESS)
    put(ws, "data_card", card, Actor.agent)
    put(ws, "dictionary", list(rows.values()), Actor.agent)
    derived.refresh_order_candidates(ctx, ws)
    return {
        "described": len(described),
        "not_described": [n for n in names if n not in described],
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


def _quote_refusal(
    ctx: RunContext, ws: Workspace, args: SetRowArgs, row: dict[str, Any]
) -> str | None:
    """Why the quote does not back the rule the row will hold. A row has one source for all its
    rules, so the quote states the bounds and the levels it keeps as well as the new ones."""
    low = args.min if args.min is not None else row.get("min")
    high = args.max if args.max is not None else row.get("max")
    levels = args.levels if args.levels is not None else row.get("levels")
    return documents.quote_refusal(
        ws, args.quote, ctx.settings.quote_min_chars, low=low, high=high, levels=levels
    )


def _refusal(ctx: RunContext, args: SetRowArgs, row: dict[str, Any]) -> str | None:
    ws = current_workspace()
    given = args.model_fields_set - {"column"}
    if not given:
        return "give at least one field to set"
    if args.meaning is not None and not 0 < len(args.meaning.strip()) <= _MEANING_MAX:
        return f"meaning has 1 to {_MEANING_MAX} characters"
    if _rules_given(args) and args.rule_source is None:
        return "a rule (min, max, levels, unique) needs a rule_source"
    if args.rule_source == "codebook" and not has_codebook(ws):
        return "no codebook was read for this dataset; use file or model as the rule_source"
    if args.rule_source == "codebook" and (reason := _quote_refusal(ctx, ws, args, row)):
        return reason
    if args.min is not None and args.max is not None and args.min > args.max:
        return "min is above max"
    if refused := _rule_refusal(ws, args):
        return refused
    if args.role in ("exposure", "outcome") and args.column in cut_columns(ws):
        return f"the recipe already cuts values of {args.column}; a question column is never cut"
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
    return "\n".join(_row_line(entry) for entry in args.rows)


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
        if reason := _refusal(ctx, entry, row):
            refused.append(refusal_of(entry.column, reason))
            continue
        rows[entry.column] = _apply_row(ws, entry, row)
        accepted.append({"column": entry.column})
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


def _confirm_key_meaning(ctx: RunContext, args: ConfirmArgs) -> dict[str, Any]:
    ws = current_workspace()
    row = row_of(ws, args.column)
    if row is None:
        return refuse(f"{args.column} is not in the dictionary")
    if row.get("role") != "key":
        return refuse(f"{args.column} is not a key; there is nothing to confirm")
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
            "source_marks": {k: args.source for k in ATTRIBUTE_KEYS},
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
    marks = stored.get("source_marks") or {}
    origin = _ORIGIN.get(marks.get("measurement", "model"), "the agent")
    measurement = _MEASUREMENT.get(stored.get("measurement"), stored.get("measurement"))
    not_known = "unknown" in (stored.get("sampling"), stored.get("represents"))
    how_to_answer = (
        [
            "A statement above says 'not known' or 'none stated'. If you know the answer, "
            "answer no and type it, for example 'the sample is every student of one school'. "
            "If you do not know it "
            "either, approve: the statement stays marked as not known and you make no claim "
            "about the larger group."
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
    confirmed = {
        **stored,
        "confirmed": True,
        "source_marks": {k: "researcher" for k in ATTRIBUTE_KEYS},
    }
    # The researcher saw these statements in the question and approved them.
    put(ws, "source_attributes", confirmed, Actor.user)
    return {"ok": True, "confirmed": True, **{k: confirmed.get(k) for k in ATTRIBUTE_KEYS}}


def dictionary_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "describe_columns",
                "Have a model write the meaning of columns that have none, from the data card "
                "(names, labels, types, value counts; never a row). Plain code first, then one "
                "call per batch of columns. With no columns it covers every column without a "
                "meaning.",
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
