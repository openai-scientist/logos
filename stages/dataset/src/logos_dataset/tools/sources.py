"""Tools over more than one source: record a join, and harmonise a validation source.

A validation source is never joined; its columns are paired with the primary's and the overlap of
their levels is computed by code, where the primary table is: the validation's levels travel to
the primary, never the other way."""

from __future__ import annotations

from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import Actor, HarnessTool, current_workspace
from logos_tables.harmonise import is_numeric, level_set, normalise_text, validation_levels
from pydantic import BaseModel, Field

from logos_dataset import tables
from logos_dataset.data.sources import SourceInfo
from logos_dataset.data.table_model import evaluate_join
from logos_dataset.tools.common import refuse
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


class JoinArgs(BaseModel):
    left: str = Field(description="Id of a source, for example primary.")
    right: str = Field(description="Id of another source.")
    key: str = Field(description="The column that identifies the same unit in both.")


def join_refusal(ctx: RunContext, ws: Any, args: dict[str, Any]) -> tuple[str | None, dict]:
    """The reason a join is not allowed (or None) and the verdict of code on it."""
    ids = source_ids(ws)
    if absent := [s for s in (args.get("left"), args.get("right")) if s not in ids]:
        return f"unknown source: {', '.join(str(a) for a in absent)}; sources are {ids}", {}
    if args["left"] == args["right"]:
        return "a join needs two different sources", {}
    info = {s["id"]: SourceInfo.model_validate(s) for s in sources_of(ws)}
    if any(info[side].location == "local" for side in (args["left"], args["right"])):
        return (
            "a join with a dataset on the researcher's machine is not supported: its key values "
            "would have to leave that machine"
        ), {}
    verdict = evaluate_join(
        tables.read_table(ctx, args["left"]),
        tables.read_table(ctx, args["right"]),
        info[args["left"]],
        info[args["right"]],
        args["key"],
    )
    return (None if verdict.allowed else verdict.reason), verdict.model_dump(mode="json")


def _propose_join(ctx: RunContext, args: JoinArgs) -> dict[str, Any]:
    ws = current_workspace()
    reason, verdict = join_refusal(ctx, ws, args.model_dump())
    if reason:
        return refuse(reason)
    model = dict(ws.get("table_model"))
    joins = [*model.get("joins", []), {"left": args.left, "right": args.right, "key": args.key}]
    joins[-1].update(
        {k: verdict[k] for k in ("cardinality", "match_rate", "orphans_left", "orphans_right")}
    )
    put(ws, "table_model", {**model, "joins": joins}, Actor.agent)
    return {"ok": True, **join_shown(ws, {**verdict, "left": args.left})}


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


def _harmonise_pair(ctx: RunContext, args: HarmoniseArgs) -> dict[str, Any]:
    ws = current_workspace()
    state = ws.get("harmonisation")
    if state is None:
        return refuse("this run has no validation source")
    if args.primary_column not in columns_of(ws):
        return refuse(f"{args.primary_column} is not a column of the primary table")
    pairs = [p for p in state["pairs"] if p["primary_column"] != args.primary_column]
    absent = [a for a in state["absent"] if a["column"] != args.primary_column]
    if args.validation_column is None:
        if not args.note.strip():
            return refuse("say in note why the validation source has no counterpart")
        absent.append({"column": args.primary_column, "reason": args.note.strip()})
        put(ws, "harmonisation", {**state, "pairs": pairs, "absent": absent}, Actor.agent)
        return {"ok": True, "recorded": "absence"}
    if args.validation_column not in state["validation_columns"]:
        return refuse(f"{args.validation_column} is not a column of {state['source_id']}")
    if (merged := _merged(ws, args.primary_column, args.value_map)) and not args.note.strip():
        return refuse(
            f"the value_map merges levels of {args.primary_column} into {', '.join(merged)}, which "
            "makes them look shared without comparing them: map each level to its own label, or "
            "say in note why those levels are one"
        )
    # The validation source is a Platform file: its levels are read here and sent to the primary.
    theirs = tables.read_table(ctx, state["source_id"])[args.validation_column]
    if moved := _moved_levels(theirs, args.value_map):
        return refuse(
            f"the value_map sends {', '.join(moved)} onto a level that it sends elsewhere in turn, "
            "so it swaps or shifts levels the validation source holds and changes what they mean: "
            "a note cannot excuse that. Map only the spellings the validation source lacks, or "
            "merge levels onto one that stays as it is"
        )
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
    result: dict[str, Any] = {"ok": True, "overlap": overlap}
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
                "Record a join of two sources on a key. Code checks the key first: row "
                "numbering, a missing key column and a validation source are refused without "
                "asking the researcher. An allowed join needs the researcher's approval; its "
                "cardinality, match rate and orphan rows are computed by code.",
                JoinArgs,
                _propose_join,
                mutates=True,
            ),
            JOIN_PUBLIC_DATA,
        ),
        HarnessTool(
            Tool(
                "harmonise_pair",
                "Pair a primary column with the validation source's column (never a join). With a "
                "value_map from the primary's levels to the validation spelling. Code returns the "
                "share of the primary's levels the validation column also has; below "
                "harmonise_min_overlap it also returns the validation column's levels (labels "
                "only) to map to. With no validation_column it records that there is none.",
                HarmoniseArgs,
                _harmonise_pair,
                mutates=True,
            ),
            HARMONISE_PAIR.name,
        ),
    ]
