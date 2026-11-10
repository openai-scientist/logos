"""Table 1 of a run: after the unseal, code describes the rows each main program analysed by
exposure group (``logos_tables.table_one``): the count of each group and, for each covariate of the
program, its mean and spread or the share of each level. The outcome never enters the call, and a
group or a level under ``min_cell`` rows is left out by the operation. The record is kept as the
object ``table_one`` and travels in the bundle's ``tables_and_figures``."""

from __future__ import annotations

from typing import Any

from logos_analysis.program import prepare
from logos_engine import RunContext
from logos_engine.harness import Workspace
from logos_tables.firewall import WITHHELD, screened_call

from logos_execution import names, programs
from logos_execution.data.subgroups import unit_column
from logos_execution.data.tables import part_rows
from logos_execution.workspace import DataUnavailable, held, limits_of, plan_of, put

SLOT_ID = "table_one"


def describe_exposure_groups(ctx: RunContext, ws: Workspace) -> None:
    """Describe the analysed rows of each main program by exposure group, once. A table that
    cannot be read, or a program that cannot be prepared, is recorded with its reason."""
    if ws.get("table_one") is not None:
        return
    plan, min_cell = plan_of(ws), limits_of(ws).min_cell
    try:
        data = held(ctx, ws)
    except DataUnavailable as error:
        put(ws, "table_one", {"ran": False, "gaps": [str(error)], "hypotheses": {}})
        return
    keep = part_rows(data.labels, names.CONFIRMATION)
    found: dict[str, Any] = {}
    gaps: list[str] = []
    for slot in (s for s in programs.slots(plan) if s.kind == programs.MAIN):
        hid = slot.hypothesis_id
        try:
            program, card = programs.resolve(ctx, ws, slot)
        except (DataUnavailable, programs.NotDerived) as error:
            gaps.append(f"{hid}: {error}")
            continue
        if len(program.exposure) != 1:
            gaps.append(f"{hid}: the exposure has more than one column")
            continue
        analysis = prepare(
            program, card, data.primary, programs.seed_of(ws, slot), keep, unit_column(data.primary)
        )
        if isinstance(analysis, str):
            gaps.append(f"{hid}: the program cannot be prepared ({analysis})")
            continue
        exposure = program.exposure[0]
        covariates = [
            c
            for c in program.covariates
            if c in analysis.frame.columns and c != exposure and c not in program.outcome
        ]
        answer = screened_call(
            analysis.frame[[exposure, *covariates]],
            "table_one",
            {"exposure": exposure, "covariates": covariates, "min_cell": min_cell},
        )
        if answer == {"error": WITHHELD}:
            gaps.append(f"{hid}: {WITHHELD}")
            continue
        found[hid] = {"experiment_id": slot.entry_id, **answer["table_one"]}
    put(ws, "table_one", {"ran": True, "gaps": gaps, "hypotheses": found})


def figure_entries(ws: Workspace) -> list[dict[str, Any]]:
    """The entry of ``tables_and_figures`` that carries Table 1; none before it has run or when no
    program has a table."""
    record = ws.get("table_one")
    if not record or not record.get("hypotheses"):
        return []
    return [
        {
            "slot_id": SLOT_ID,
            "chart_key": SLOT_ID,
            "data": {"hypotheses": record["hypotheses"], "gaps": record["gaps"]},
        }
    ]
