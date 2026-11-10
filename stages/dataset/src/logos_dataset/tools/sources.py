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
from logos_tables.harmonise import is_numeric, level_set, validation_levels
from pydantic import BaseModel, Field

from logos_dataset import tables
from logos_dataset.data.sources import SourceInfo
from logos_dataset.data.table_model import evaluate_join
from logos_dataset.tools.common import refuse
from logos_dataset.workspace import PRIMARY, columns_of, limits_of, put, source_ids, sources_of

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
    return {"ok": True, **verdict}


class HarmoniseArgs(BaseModel):
    primary_column: str
    validation_column: str | None = Field(
        None, description="The validation column; none records that it has no counterpart."
    )
    value_map: dict[str, str] = Field(
        default_factory=dict,
        description="Levels of the primary column mapped to the validation column's spelling.",
    )
    note: str = Field("", description="Why there is no counterpart, when there is none.")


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
    # The validation source is a Platform file: its levels are read here and sent to the primary.
    theirs = tables.read_table(ctx, state["source_id"])[args.validation_column]
    overlap = tables.ask_one(
        ctx,
        ws,
        PRIMARY,
        "overlap",
        column=args.primary_column,
        levels=sorted(level_set(theirs)),
        numeric=is_numeric(theirs),
        value_map=args.value_map,
    )["overlap"]
    pairs.append(
        {
            "primary_column": args.primary_column,
            "validation_column": args.validation_column,
            "value_map": args.value_map,
            "overlap": overlap,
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
