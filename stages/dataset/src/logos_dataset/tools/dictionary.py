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
from logos_engine.harness import Actor, HarnessTool, current_workspace
from pydantic import BaseModel, Field

from logos_dataset import derived, describe
from logos_dataset.prompts import with_lead_feedback
from logos_dataset.tools.common import cut_columns, has_codebook, refuse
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
        None, description="When the column is measured relative to the outcome."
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
    key_scope: Literal["within_source", "across_sources"] | None = None


_ATTRIBUTES = ("meaning", "type", "unit", "role", "time_axis", "key_scope")
_RULES = ("min", "max", "levels", "unique")


def _refusal(ctx: RunContext, args: SetRowArgs, row: dict[str, Any]) -> str | None:
    ws = current_workspace()
    given = args.model_fields_set - {"column"}
    if not given:
        return "give at least one field to set"
    if args.meaning is not None and not 0 < len(args.meaning.strip()) <= _MEANING_MAX:
        return f"meaning has 1 to {_MEANING_MAX} characters"
    rules = given & set(_RULES)
    if rules and args.rule_source is None:
        return "a rule (min, max, levels, unique) needs a rule_source"
    if args.rule_source == "codebook" and not has_codebook(ws):
        return "no codebook was read for this dataset; use file or model as the rule_source"
    if args.min is not None and args.max is not None and args.min > args.max:
        return "min is above max"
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


def _set_dictionary_row(ctx: RunContext, args: SetRowArgs) -> dict[str, Any]:
    ws = current_workspace()
    row = row_of(ws, args.column)
    if row is None:
        return refuse(f"{args.column} is not in the dictionary")
    if reason := _refusal(ctx, args, row):
        return refuse(reason)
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
    if args.model_fields_set & set(_RULES):
        new["source_mark"] = args.rule_source
    new["source_marks"] = marks
    put(ws, "dictionary", [new if r["column"] == args.column else r for r in dictionary_of(ws)])
    if {"unit", "type", "role"} & args.model_fields_set:
        derived.refresh_order_candidates(ctx, ws)
    result: dict[str, Any] = {"ok": True, "column": args.column}
    if args.model_fields_set & set(_RULES):
        derived.run_checks(ctx, ws)
        result["checks"] = _runs_of(ws, args.column)
    return result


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


def _attributes_refusal(args: AttributesArgs, ws: Any) -> str | None:
    if args.source == "codebook" and not has_codebook(ws):
        return "no codebook was read for this dataset; use file or model as the source"
    if args.sampling == "self_selected" and args.represents == "yes":
        return (
            "a self-selected sample cannot be said to represent the larger set: use represents "
            "no or unknown, or change the sampling"
        )
    return None


def _set_source_attributes(ctx: RunContext, args: AttributesArgs) -> dict[str, Any]:
    ws = current_workspace()
    if reason := _attributes_refusal(args, ws):
        return refuse(reason)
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
        },
    )
    return {"ok": True}


# -- confirm_source_attributes -----------------------------------------------------------------


class ConfirmAttributesArgs(BaseModel):
    pass


def _confirm_source_attributes(ctx: RunContext, args: ConfirmAttributesArgs) -> dict[str, Any]:
    ws = current_workspace()
    stored = ws.get("source_attributes")
    if stored is None:
        return refuse("no source attributes are stated yet; call set_source_attributes first")
    confirmed = {
        **stored,
        "confirmed": True,
        "source_marks": {k: "researcher" for k in ATTRIBUTE_KEYS},
    }
    # The researcher approved this call, so the new version is theirs.
    put(ws, "source_attributes", confirmed, Actor.user)
    return {"ok": True, **{k: confirmed.get(k) for k in ATTRIBUTE_KEYS}}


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
                "Set attributes of one dictionary row: meaning, type, unit, role, time axis, a "
                "valid range or levels or uniqueness (with rule_source) and the scope of a key. "
                "A rule is run at once as a data check.",
                SetRowArgs,
                _set_dictionary_row,
                mutates=True,
            ),
            SET_DICTIONARY_ROW.name,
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
        ),
    ]
