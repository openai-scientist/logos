"""The cells equal to 0 of each numeric column, counted in the exploration rows of the run's split
on the table the recipe leaves. Code counts and the firewall guards each answer; whether a 0 is a
real value or stands for a measure nobody took is the agent's reading and the researcher's to
confirm. One scope serves the decision: the agent reads these counts, never the file's own."""

from __future__ import annotations

from typing import Any

from logos_engine import RunContext
from logos_engine.harness import Actor, Workspace

from logos_dataset import screen, tables
from logos_dataset.tables import TableAnswerWithheld
from logos_dataset.tools.leads import what_if
from logos_dataset.workspace import (
    PRIMARY,
    ZERO_COUNTS,
    declared_outcomes,
    limits_of,
    put,
    zero_key,
)


def _marginals(ctx: RunContext, ws: Workspace, columns: list[str], read: dict[str, list[str]]):
    call = tables.call(
        "marginals",
        columns=columns,
        outcomes=declared_outcomes(ws),
        min_cell=limits_of(ws).min_cell,
        rows=screen.exploration_rows(ws),
    )
    (answer,) = tables.ask(ctx, ws, PRIMARY, [call], what_if(ws, read))
    return answer.get("marginals") or {}


def refresh(ctx: RunContext, ws: Workspace) -> None:
    """Count the 0s again when the split or the recipe is not the one the stored counts were made
    for. A column the profile found no 0 in is not asked; an answer the firewall withheld leaves
    the columns uncounted, which reads as no count shown."""
    key = zero_key(ws)
    if key is None or (ws.get(ZERO_COUNTS) or {}).get("key") == key:
        return
    variables = (ws.get("data_card") or {}).get("variables", [])
    barred = set(screen.no_value_names(variables))
    columns = [
        v["name"]
        for v in variables
        if v["type"] == "numeric"
        and v["name"] not in barred
        and ((v.get("summary") or {}).get("n_zero") or 0) > 0
    ]
    counted: dict[str, Any] = {}
    if columns:
        try:
            base = _marginals(ctx, ws, columns, {})
            zeros = _marginals(ctx, ws, columns, {c: ["0"] for c in columns})
        except TableAnswerWithheld:
            base = zeros = {}
        floor = limits_of(ws).min_cell
        for name in columns:
            if name not in base or name not in zeros or base[name].get("n") is None:
                continue
            held = int(zeros[name].get("missing") or 0) - int(base[name].get("missing") or 0)
            counted[name] = {"n_zero": held if held >= floor else None, "n_of": base[name]["n"]}
    put(ws, ZERO_COUNTS, {"key": key, "columns": counted}, Actor.code)
