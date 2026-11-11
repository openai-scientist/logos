"""Tools over more than one source: record a join, and harmonise a validation source.

A validation source is never joined; its columns are paired with the primary's and the overlap of
their levels is computed by code, where the primary table is: the validation's levels travel to
the primary, never the other way."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import Actor, HarnessTool, Workspace, current_workspace
from logos_engine.harness.tool_rules import ToolRule, accepted, describe, observation, violations
from logos_tables.harmonise import is_numeric, level_set, normalise_text, validation_levels
from pydantic import BaseModel, Field

from logos_dataset import tables
from logos_dataset.data.sources import SourceInfo
from logos_dataset.data.table_model import evaluate_join
from logos_dataset.tools.common import enum_of, refuse
from logos_dataset.workspace import (
    PRIMARY,
    columns_of,
    join_shown,
    limits_of,
    put,
    source_ids,
    sources_of,
)

JOIN_PUBLIC_DATA = "dataset.join_public_data"
HARMONISE_PAIR = ActionType(name="dataset.harmonise_pair", group=ActionGroup.content_judgment)

_JOIN_SUMMARY = (
    "Record a join of two sources on a key. Code checks the key first: row numbering, a missing "
    "key column and a validation source are refused without asking the researcher. An allowed "
    "join needs the researcher's approval; its cardinality, match rate and orphan rows are "
    "computed by code."
)
_JOIN_EXAMPLE = 'propose_join(left="primary", right="source2", key="ResponseId")'
_HARMONISE_SUMMARY = (
    "Pair a primary column with the validation source's column (never a join). With a value_map "
    "from the primary's levels to the validation spelling. Code returns the share of the "
    "primary's levels the validation column also has; below harmonise_min_overlap it also returns "
    "the validation column's levels (labels only) to map to. With no validation_column it records "
    "that there is none."
)
_HARMONISE_EXAMPLE = (
    'harmonise_pair(primary_column="Country", validation_column="country_name", '
    'value_map={"USA": "United States"})'
)


class JoinArgs(BaseModel):
    left: str = Field(description="Id of a source, for example primary.")
    right: str = Field(description="Id of another source.")
    key: str = Field(description="The column that identifies the same unit in both.")


@dataclass
class _Join:
    ctx: RunContext
    ws: Any
    args: dict[str, Any]
    verdict: dict[str, Any] = field(default_factory=dict)

    @property
    def info(self) -> dict[str, SourceInfo]:
        return {s["id"]: SourceInfo.model_validate(s) for s in sources_of(self.ws)}


def _sources_known(call: _Join) -> str | None:
    ids = source_ids(call.ws)
    if absent := [s for s in (call.args.get("left"), call.args.get("right")) if s not in ids]:
        return f"unknown source: {', '.join(str(a) for a in absent)}; sources are {ids}"
    return None


def _two_sources(call: _Join) -> str | None:
    if call.args.get("left") == call.args.get("right"):
        return "a join needs two different sources"
    return None


def _not_local(call: _Join) -> str | None:
    if _sources_known(call):
        return None
    info = call.info
    if any(info[side].location == "local" for side in (call.args["left"], call.args["right"])):
        return (
            "a join with a dataset on the researcher's machine is not supported: its key values "
            "would have to leave that machine"
        )
    return None


def _key_allowed(call: _Join) -> str | None:
    args, info = call.args, call.info
    verdict = evaluate_join(
        tables.read_table(call.ctx, args["left"]),
        tables.read_table(call.ctx, args["right"]),
        info[args["left"]],
        info[args["right"]],
        args["key"],
    )
    call.verdict = verdict.model_dump(mode="json")
    return None if verdict.allowed else verdict.reason


JOIN_RULES = (
    ToolRule(
        "Both sources are sources of the run.",
        _sources_known,
        "name two source ids from the list",
    ),
    ToolRule("A join needs two different sources.", _two_sources, "name another source"),
    ToolRule(
        "A dataset on the researcher's machine is never joined: its key values would have to "
        "leave that machine.",
        _not_local,
        "leave this dataset out of the join",
    ),
)
#: Held after ``JOIN_RULES``: they read both tables.
JOIN_KEY_RULES = (
    ToolRule(
        "A validation source is never joined; the key is a column of both sources and is not row "
        "numbering.",
        _key_allowed,
        "harmonise a validation source instead; name a key column both sources hold",
    ),
)


def join_refusal(ctx: RunContext, ws: Any, args: dict[str, Any]) -> tuple[str | None, dict]:
    """The reason a join is not allowed (or None) and the verdict of code on it."""
    call = _Join(ctx, ws, args)
    found = violations(JOIN_RULES, call) or violations(JOIN_KEY_RULES, call)
    return (found[0][1] if found else None), call.verdict


def _join_schema(ws: Workspace) -> dict[str, Any]:
    schema = copy.deepcopy(JoinArgs.model_json_schema())
    for side in ("left", "right"):
        enum_of(schema["properties"][side], source_ids(ws))
    return schema


def _propose_join(ctx: RunContext, raw: Any) -> dict[str, Any]:
    args = raw if isinstance(raw, JoinArgs) else JoinArgs.model_validate(raw)
    ws = current_workspace()
    call = _Join(ctx, ws, args.model_dump())
    if found := violations(JOIN_RULES, call) or violations(JOIN_KEY_RULES, call):
        return observation(found)
    verdict = call.verdict
    model = dict(ws.get("table_model"))
    joins = [*model.get("joins", []), {"left": args.left, "right": args.right, "key": args.key}]
    joins[-1].update(
        {k: verdict[k] for k in ("cardinality", "match_rate", "orphans_left", "orphans_right")}
    )
    put(ws, "table_model", {**model, "joins": joins}, Actor.agent)
    return accepted(**join_shown(ws, {**verdict, "left": args.left}))


class HarmoniseArgs(BaseModel):
    primary_column: str
    validation_column: str | None = Field(
        None, description="The validation column; none records that it has no counterpart."
    )
    value_map: dict[str, str] = Field(
        default_factory=dict,
        description="Levels of the primary column mapped to the validation column's spelling.",
    )
    note: str = Field(
        "",
        description="Why there is no counterpart, when there is none; or why the value_map gives "
        "two levels of the primary one label, when it does.",
    )


def _merged(ws: Any, column: str, value_map: dict[str, str]) -> list[str]:
    """The labels a value map gives to two or more levels of the primary column, counting a level
    it leaves as it is: a merge makes the levels look shared without comparing them."""
    keys = {normalise_text(k) for k in value_map}
    variables = (ws.get("data_card") or {}).get("variables") or []
    found = next((v for v in variables if v["name"] == column), {})
    kept = [
        normalise_text(str(x["value"]))
        for x in found.get("values") or []
        if not x.get("missing") and normalise_text(str(x["value"])) not in keys
    ]
    labels = [normalise_text(v) for v in value_map.values()] + kept
    return sorted({label for label in labels if labels.count(label) > 1})


def _moved_levels(theirs: Any, value_map: dict[str, str]) -> list[str]:
    """The keys of a value map that send a level the validation column holds onto another level
    that the map itself sends elsewhere: a swap, a rotation or a shift of levels. Such a map keeps
    a full overlap and changes what each validation level means; a note cannot excuse it. A
    merge onto a level that stays as it is, which needs a note, is not one."""
    held = level_set(theirs)
    moves = {
        normalise_text(k): normalise_text(v)
        for k, v in value_map.items()
        if normalise_text(k) in held and normalise_text(v) != normalise_text(k)
    }
    return [k for k, v in moves.items() if v in moves]


@dataclass
class _Pair:
    ctx: RunContext
    ws: Workspace
    args: HarmoniseArgs

    @property
    def state(self) -> dict[str, Any] | None:
        return self.ws.get("harmonisation")


def _has_validation(call: _Pair) -> str | None:
    return None if call.state is not None else "this run has no validation source"


def _primary_known(call: _Pair) -> str | None:
    if call.args.primary_column in columns_of(call.ws):
        return None
    return f"{call.args.primary_column} is not a column of the primary table"


def _absence_explained(call: _Pair) -> str | None:
    if call.args.validation_column is None and not call.args.note.strip():
        return "say in note why the validation source has no counterpart"
    return None


def _validation_known(call: _Pair) -> str | None:
    state, column = call.state, call.args.validation_column
    if state is None or column is None or column in state["validation_columns"]:
        return None
    return f"{column} is not a column of {state['source_id']}"


def _merge_explained(call: _Pair) -> str | None:
    args = call.args
    if args.validation_column is None or args.note.strip():
        return None
    if merged := _merged(call.ws, args.primary_column, args.value_map):
        return (
            f"the value_map merges levels of {args.primary_column} into {', '.join(merged)}, "
            "which makes them look shared without comparing them: map each level to its own "
            "label, or say in note why those levels are one"
        )
    return None


def _levels_kept(call: _Pair) -> str | None:
    state, args = call.state, call.args
    if state is None or args.validation_column not in state["validation_columns"]:
        return None
    # The validation source is a Platform file: its levels are read here and sent to the primary.
    theirs = tables.read_table(call.ctx, state["source_id"])[args.validation_column]
    if moved := _moved_levels(theirs, args.value_map):
        return (
            f"the value_map sends {', '.join(moved)} onto a level that it sends elsewhere in "
            "turn, so it swaps or shifts levels the validation source holds and changes what "
            "they mean: a note cannot excuse that. Map only the spellings the validation source "
            "lacks, or merge levels onto one that stays as it is"
        )
    return None


HARMONISE_RULES = (
    ToolRule(
        "The run has a validation source.",
        _has_validation,
        "pair nothing: harmonisation needs a validation source",
    ),
    ToolRule(
        "The primary column is a column of the primary table.",
        _primary_known,
        "name a column of the primary table",
    ),
    ToolRule(
        "With no validation_column, the note says why the validation source has no counterpart.",
        _absence_explained,
        "write the reason in note",
    ),
    ToolRule(
        "The validation column is a column of the validation source.",
        _validation_known,
        "name a column of the validation source",
    ),
    ToolRule(
        "A value_map that gives two levels of the primary column one label has a note that says "
        "why those levels are one.",
        _merge_explained,
        "map each level to its own label, or say in note why those levels are one",
    ),
)
#: Held after ``HARMONISE_RULES``: it reads the validation table.
HARMONISE_TABLE_RULES = (
    ToolRule(
        "A value_map never swaps or shifts the levels the validation source holds: a level it "
        "holds is not sent onto a level that the map sends elsewhere. A note cannot excuse it.",
        _levels_kept,
        "map only the spellings the validation source lacks, or merge levels onto one that "
        "stays as it is",
    ),
)


def _harmonise_schema(ws: Workspace) -> dict[str, Any]:
    schema = copy.deepcopy(HarmoniseArgs.model_json_schema())
    enum_of(schema["properties"]["primary_column"], columns_of(ws))
    state = ws.get("harmonisation")
    if state and state["validation_columns"]:
        schema["properties"]["validation_column"] = {
            "type": ["string", "null"],
            "enum": [*state["validation_columns"], None],
            "description": "The validation column; none records that it has no counterpart.",
        }
    return schema


def _harmonise_pair(ctx: RunContext, raw: Any) -> dict[str, Any]:
    args = raw if isinstance(raw, HarmoniseArgs) else HarmoniseArgs.model_validate(raw)
    ws = current_workspace()
    call = _Pair(ctx, ws, args)
    if found := violations(HARMONISE_RULES, call) or violations(HARMONISE_TABLE_RULES, call):
        return observation(found)
    state = call.state
    assert state is not None
    pairs = [p for p in state["pairs"] if p["primary_column"] != args.primary_column]
    absent = [a for a in state["absent"] if a["column"] != args.primary_column]
    if args.validation_column is None:
        absent.append({"column": args.primary_column, "reason": args.note.strip()})
        put(ws, "harmonisation", {**state, "pairs": pairs, "absent": absent}, Actor.agent)
        return accepted(recorded="absence")
    theirs = tables.read_table(ctx, state["source_id"])[args.validation_column]
    answer = tables.ask_one(
        ctx,
        ws,
        PRIMARY,
        "overlap",
        column=args.primary_column,
        levels=sorted(level_set(theirs)),
        numeric=is_numeric(theirs),
        value_map=args.value_map,
    )
    if "error" in answer:
        return refuse(f"the primary table cannot be read: {answer['error']}")
    overlap = answer["overlap"]
    pairs.append(
        {
            "primary_column": args.primary_column,
            "validation_column": args.validation_column,
            "value_map": args.value_map,
            "overlap": overlap,
            **({"note": args.note.strip()} if args.note.strip() else {}),
        }
    )
    put(ws, "harmonisation", {**state, "pairs": pairs, "absent": absent}, Actor.agent)
    result: dict[str, Any] = accepted(overlap=overlap)
    limits = limits_of(ws)
    if overlap < limits.harmonise_min_overlap:
        result["validation_levels"] = validation_levels(theirs, limits.min_cell, limits.max_levels)
        result["hint"] = (
            "the overlap is below harmonise_min_overlap; map the primary's levels to these "
            "validation labels with value_map, or record that there is no counterpart"
        )
    return result


def source_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "propose_join",
                describe(_JOIN_SUMMARY, (*JOIN_RULES, *JOIN_KEY_RULES), [_JOIN_EXAMPLE]),
                JoinArgs,
                _propose_join,
                mutates=True,
            ),
            JOIN_PUBLIC_DATA,
            schema=_join_schema,
        ),
        HarnessTool(
            Tool(
                "harmonise_pair",
                describe(
                    _HARMONISE_SUMMARY,
                    (*HARMONISE_RULES, *HARMONISE_TABLE_RULES),
                    [_HARMONISE_EXAMPLE],
                ),
                HarmoniseArgs,
                _harmonise_pair,
                mutates=True,
            ),
            HARMONISE_PAIR.name,
            schema=_harmonise_schema,
        ),
    ]
