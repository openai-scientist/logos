"""set_external_validation: pair a hypothesis's variables with the validation source's columns."""

from __future__ import annotations

from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import HarnessTool, Workspace, current_workspace
from pydantic import BaseModel, Field

from logos_experiment_design import programs
from logos_experiment_design.pairing import unpaired
from logos_experiment_design.tools.common import first, refuse, unknown_hypothesis
from logos_experiment_design.workspace import (
    mapping,
    put,
    validation_sources_of,
    variables_of,
)

SET_EXTERNAL_VALIDATION = ActionType(
    name="experiment_design.set_external_validation", group=ActionGroup.object_drafting
)
AFTER_PRIMARY = "after_primary_result"


class ValidationArgs(BaseModel):
    hypothesis_id: str
    source_id: str = Field(description="The validation source of the snapshot.")
    column_map: dict[str, str] = Field(
        description="Each variable of the program mapped to the validation source's column."
    )


def unadjusted_for(ws: Workspace, hid: str, source_id: str | None = None) -> list[str]:
    """The covariates the external validation of ``hid`` runs without: the validation source has
    no column for them."""
    return unpaired(ws, hid, source_id)[1]


def validation_problems(ws: Workspace, hid: str, entry: dict[str, Any] | None) -> list[str]:
    """What is wrong with the external validation of ``hid``, against the snapshot's
    harmonisation of the validation source when it has one. A hypothesis whose exposure, outcome
    or filter has no counterpart in the validation source needs none; a covariate without one is
    left out of the validation, recorded by code."""
    if unpaired(ws, hid, (entry or {}).get("source_id"))[0]:
        return []
    if entry is None:
        return [f"{hid}: it has no external validation"]
    source = next((s for s in validation_sources_of(ws) if s["id"] == entry.get("source_id")), None)
    if source is None:
        ids = ", ".join(s["id"] for s in validation_sources_of(ws))
        return [f"{hid}: {entry.get('source_id')} is not a validation source ({ids})"]
    found: list[str] = []
    columns = entry.get("column_map") or {}
    harmonisation = source.get("harmonisation")
    program = mapping(ws, "programs").get(hid)
    absent = {a["column"] for a in (harmonisation or {}).get("absent", [])}
    if program is not None:
        skipped = absent | set(unadjusted_for(ws, hid, source["id"]))
        missing = [
            v
            for v in programs.read_columns(program, variables_of(ws))
            if v not in columns and v not in skipped
        ]
        if missing:
            found.append(f"{hid}: the column map leaves out {', '.join(missing)}")
    if harmonisation:
        pairs = {p["primary_column"]: p["validation_column"] for p in harmonisation["pairs"]}
        for primary, theirs in columns.items():
            if primary in absent:
                found.append(f"{hid}: {primary} has no counterpart in {source['id']}")
            elif pairs.get(primary) != theirs:
                found.append(
                    f"{hid}: {primary} is paired with {pairs.get(primary)} in the snapshot, "
                    f"not {theirs}"
                )
    if entry.get("when") != AFTER_PRIMARY:
        found.append(f"{hid}: external validation runs {AFTER_PRIMARY}")
    return found


def _set(ctx: RunContext, args: ValidationArgs) -> dict[str, Any]:
    ws = current_workspace()
    hid = args.hypothesis_id
    if not validation_sources_of(ws):
        return refuse("the snapshot has no validation source")
    if reason := unknown_hypothesis(ws, hid):
        return refuse(reason)
    if essential := unpaired(ws, hid, args.source_id)[0]:
        return refuse(
            f"{hid}: {', '.join(essential)} has no counterpart in {args.source_id}, so this "
            "hypothesis is not validated there; set no external validation for it"
        )
    entry = {
        "source_id": args.source_id,
        "column_map": args.column_map,
        "when": AFTER_PRIMARY,
        "unadjusted_for": unadjusted_for(ws, hid, args.source_id),
    }
    if found := validation_problems(ws, hid, entry):
        return refuse(first(found))
    put(ws, "external_validation", {**mapping(ws, "external_validation"), hid: entry})
    return {"ok": True, "hypothesis_id": hid, "unadjusted_for": entry["unadjusted_for"]}


def validation_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "set_external_validation",
                "Pair the variables of a hypothesis's program with the columns of the validation "
                "source, as the snapshot's harmonisation pairs them. The validation runs after "
                "the primary result. A covariate the harmonisation does not pair is left out of "
                "the validation (code records it as unadjusted_for); a hypothesis whose exposure, "
                "outcome or filter has no counterpart needs no external validation.",
                ValidationArgs,
                _set,
                mutates=True,
            ),
            SET_EXTERNAL_VALIDATION.name,
        )
    ]
