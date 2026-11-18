"""The shape of the exposure of each main program, after the unseal: code fits the planned model
again on the confirmation rows with the exposure as fifths, and with a squared exposure added
(``logos_analysis.shape``), and keeps the adjusted mean outcome of each fifth with its interval and
the straight-line check as the object ``exposure_shape``. It is a diagnostic of the planned model
outside the plan: it has no verdict. When the check finds the line a poor description, the
hypothesis carries the flag ``LINE_POOR`` (it bears on no claim) and a note on its grade. The record
travels in the bundle's ``tables_and_figures``."""

from __future__ import annotations

from typing import Any

from logos_analysis.program import prepare
from logos_analysis.shape import exposure_shape
from logos_engine import RunContext
from logos_engine.harness import Workspace

from logos_execution import branches, names, programs
from logos_execution.data.results import rounded
from logos_execution.data.subgroups import unit_column
from logos_execution.data.tables import part_rows
from logos_execution.workspace import DataUnavailable, held, plan_of, put

KEY = "exposure_shape"
SLOT_ID = "exposure_shape"
#: The flag of a main verdict whose planned model has a straight line that the check rejects.
LINE_POOR = "line_poor"


def describe_shape(ctx: RunContext, ws: Workspace) -> None:
    """Fit the shape of the exposure of each main program, once. A table that cannot be read, a
    program that cannot be prepared and a shape the data cannot give are recorded with their
    reason."""
    if ws.get(KEY) is not None:
        return
    plan = plan_of(ws)
    try:
        data = held(ctx, ws)
    except DataUnavailable as error:
        put(ws, KEY, {"ran": False, "gaps": [str(error)], "hypotheses": {}})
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
        program = branches.merged(ws, slot.entry_id, program)
        analysis = prepare(
            program,
            card,
            data.primary,
            programs.seed_of(ws, slot),
            keep,
            unit_column(data.primary),
            branches.separation_rows(plan),
        )
        if isinstance(analysis, str):
            gaps.append(f"{hid}: the program cannot be prepared ({analysis})")
            continue
        try:
            shape = exposure_shape(analysis)
        except Exception as error:  # noqa: BLE001 - a failed diagnostic is a recorded gap
            shape = {"status": "gap", "gap": f"the shape raised {type(error).__name__}"}
        if shape["status"] == "gap":
            gaps.append(f"{hid}: {shape['gap']}")
            continue
        found[hid] = {"experiment_id": slot.entry_id, **rounded(shape)}
    put(ws, KEY, {"ran": True, "gaps": gaps, "hypotheses": found})


def line_is_poor(ws: Workspace, hid: str) -> dict[str, Any] | None:
    """The straight-line check of ``hid`` when it rejects the line, else None."""
    check = (((ws.get(KEY) or {}).get("hypotheses") or {}).get(hid) or {}).get("straight_line")
    return check if check and check.get("departs") else None


def note_of(check: dict[str, Any]) -> str:
    """The limit of the planned estimate that a rejected line states, for the grade's notes."""
    return (
        "the planned model fits the exposure as a straight line, and the squared exposure added "
        f"to it has a coefficient of {check['squared_coefficient']:.3g} (p = "
        f"{check['p_value']:.2g}), so one slope describes the relation poorly; read the means by "
        "fifth of the exposure"
    )


def figure_entries(ws: Workspace) -> list[dict[str, Any]]:
    """The entry of ``tables_and_figures`` that carries the shape; none before it has run or when
    no program has one."""
    record = ws.get(KEY)
    if not record or not record.get("hypotheses"):
        return []
    return [
        {
            "slot_id": SLOT_ID,
            "chart_key": SLOT_ID,
            "data": {"hypotheses": record["hypotheses"], "gaps": record["gaps"]},
        }
    ]
