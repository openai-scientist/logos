"""Table 1 of a run: after the unseal, code describes the rows each main program analysed by
exposure group (``logos_tables.table_one``): the rows of each group and its cut points, and for
each column its mean and spread or the rows and share of each level. The columns are the outcome,
every covariate of the main program and every other column that a comparison design adjusts for.
The outcome is listed only once the results are unsealed; a run that ends before the unseal
describes the covariates alone. A group or a level under ``min_cell`` rows is left out by the
operation. The record is kept as the object ``table_one`` and travels in the bundle's
``tables_and_figures``."""

from __future__ import annotations

from typing import Any

import pandas as pd
from logos_analysis.frame import build_analysis
from logos_analysis.program import prepare
from logos_engine import RunContext
from logos_engine.harness import Workspace
from logos_tables.firewall import WITHHELD, screened_call

from logos_execution import names, programs
from logos_execution.data.subgroups import unit_column
from logos_execution.data.tables import part_rows
from logos_execution.workspace import (
    DataUnavailable,
    card_for,
    held,
    limits_of,
    plan_of,
    put,
    sealed,
)

SLOT_ID = "table_one"
#: What a column of the table is for: the outcome of the program, a covariate of the program, or a
#: column that only a comparison design adjusts for.
OUTCOME, PLANNED, COMPARISON = "outcome", "planned_covariate", "comparison_covariate"


def _comparison_columns(plan: Any, hid: str, program: Any) -> list[str]:
    """The columns that a comparison design (a fork) of ``hid`` adjusts for and the main program
    does not, in plan order."""
    own = {*program.covariates, *program.exposure, *program.outcome}
    found: list[str] = []
    for fork in (plan.robustness.get(hid) or {}).get("forks") or []:
        for name in (fork.get("program") or {}).get("covariates") or []:
            if name not in own and name not in found:
                found.append(name)
    return found


def _extra_values(
    ctx: RunContext,
    ws: Workspace,
    slot: programs.Slot,
    program: Any,
    keep: Any,
    rows: pd.Index,
    extras: list[str],
) -> pd.DataFrame:
    """The columns ``extras`` as the model reads them, on the rows the main program analysed.
    Raises ``DataUnavailable`` or ``ValueError`` with the reason when they cannot be built."""
    data = held(ctx, ws)
    card = card_for(ctx, ws, slot.hypothesis_id, extras)
    wide = program.model_copy(update={"covariates": [*program.covariates, *extras]})
    prepared: list[pd.DataFrame] = []
    try:
        build_analysis(
            data.primary,
            card,
            wide,
            keep,
            programs.seed_of(ws, slot),
            prepared=prepared,
            unit_column=unit_column(data.primary),
        )
    except Exception as error:  # a column that cannot be built is a gap of the table, not a failure
        raise ValueError(f"{type(error).__name__}") from None
    return prepared[0].loc[rows, extras]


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
        outcome = [] if sealed(ws) or len(program.outcome) != 1 else list(program.outcome)
        columns = analysis.frame[[exposure, *outcome, *covariates]]
        extras = _comparison_columns(plan, hid, program)
        if extras:
            try:
                columns = columns.join(
                    _extra_values(ctx, ws, slot, program, keep, analysis.frame.index, extras)
                )
            except (DataUnavailable, ValueError) as error:
                gaps.append(
                    f"{hid}: the columns {', '.join(extras)}, which a comparison adjusts for, "
                    f"are not described ({error})"
                )
                extras = []
        listed = [*outcome, *covariates, *extras]
        answer = screened_call(
            columns,
            "table_one",
            {"exposure": exposure, "covariates": listed, "min_cell": min_cell},
        )
        if answer == {"error": WITHHELD}:
            gaps.append(f"{hid}: {WITHHELD}")
            continue
        role = {
            **dict.fromkeys(outcome, OUTCOME),
            **dict.fromkeys(covariates, PLANNED),
            **dict.fromkeys(extras, COMPARISON),
        }
        table = answer["table_one"]
        for group in table["groups"]:
            for column in group["columns"]:
                column["role"] = role[column["column"]]
        found[hid] = {"experiment_id": slot.entry_id, **table}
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
