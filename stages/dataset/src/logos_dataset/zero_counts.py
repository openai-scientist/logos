"""What a model may read of the values of a numeric column before the Lock: its statistics and the
cells equal to 0, counted in the exploration rows of the run's split on the table the recipe
leaves. Code counts and the firewall guards each answer; whether a 0 is a real value or stands for
a measure nobody took is the agent's reading and the researcher's to confirm. One scope serves the
decision: a model reads these, never the file's own, which hold the confirmation rows too."""

from __future__ import annotations

from typing import Any

from logos_engine import RunContext
from logos_engine.harness import Actor, Workspace

from logos_dataset import screen, tables
from logos_dataset.tables import TableAnswerWithheld
from logos_dataset.tools.leads import what_if
from logos_dataset.workspace import (
    PRIMARY,
    STATISTICS,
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


def _signed(number: dict[str, Any] | None) -> float | None:
    """A statistic of a table answer, which gives a size and a sign."""
    if number is None:
        return None
    return -number["abs"] if number["negative"] else number["abs"]


def refresh(ctx: RunContext, ws: Workspace) -> None:
    """Count the 0s again when the split or the recipe is not the one the stored counts were made
    for. A column the profile found no 0 in is not asked; an answer the firewall withheld leaves
    the columns uncounted, which reads as no count shown."""
    key = zero_key(ws)
    if key is None or (ws.get(ZERO_COUNTS) or {}).get("key") == key:
        return
    variables = (ws.get("data_card") or {}).get("variables", [])
    barred = set(screen.no_value_names(variables))
    columns = [v["name"] for v in variables if v["type"] == "numeric" and v["name"] not in barred]
    zeroed = [
        v["name"]
        for v in variables
        if v["name"] in columns and ((v.get("summary") or {}).get("n_zero") or 0) > 0
    ]
    counted: dict[str, Any] = {}
    if columns:
        try:
            base = _marginals(ctx, ws, columns, {})
            zeros = _marginals(ctx, ws, zeroed, {c: ["0"] for c in zeroed}) if zeroed else {}
        except TableAnswerWithheld:
            base = zeros = {}
        floor = limits_of(ws).min_cell
        for name in columns:
            if name not in base or base[name].get("n") is None:
                continue
            stats = base[name].get("statistics") or {}
            entry: dict[str, Any] = {
                "n_zero": None,
                "n_of": base[name]["n"],
                "statistics": {k: _signed(stats.get(k)) for k in STATISTICS},
            }
            if name in zeros:
                held = int(zeros[name].get("missing") or 0) - int(base[name].get("missing") or 0)
                entry["n_zero"] = held if held >= floor else None
            counted[name] = entry
    put(ws, ZERO_COUNTS, {"key": key, "columns": counted}, Actor.code)
