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
from logos_dataset.derived import recipe_of
from logos_dataset.tables import TableAnswerWithheld
from logos_dataset.workspace import (
    PRIMARY,
    STATISTICS,
    ZERO_COUNTS,
    declared_outcomes,
    limits_of,
    put,
    zero_key,
)


def _marginals(ctx: RunContext, ws: Workspace, columns: list[str], mask: str) -> dict[str, Any]:
    """The distribution of ``columns`` in the exploration rows on the stored mask. A call that would
    label the rows otherwise than the stored digest is refused, never redrawn."""
    call = tables.call(
        "marginals",
        columns=columns,
        outcomes=declared_outcomes(ws),
        min_cell=limits_of(ws).min_cell,
        rows=screen.exploration_rows(ws),
    )
    (answer,) = tables.ask(ctx, ws, PRIMARY, [call], recipe_of(ws), mask)
    return answer.get("marginals") or {}


def _signed(number: dict[str, Any] | None) -> float | None:
    """A statistic of a table answer, which gives a size and a sign."""
    if number is None:
        return None
    return -number["abs"] if number["negative"] else number["abs"]


def refresh(ctx: RunContext, ws: Workspace) -> None:
    """Count again when the stored mask or the recipe is not the one the stored counts were made
    for. One call reads each numeric column once, with every 0 a 0 and the table as the recipe
    leaves it; an answer the firewall withheld or refused leaves the columns uncounted, which
    reads as no count shown."""
    key = zero_key(ws)
    if key is None or (ws.get(ZERO_COUNTS) or {}).get("key") == key:
        return
    variables = (ws.get("data_card") or {}).get("variables", [])
    barred = set(screen.no_value_names(variables))
    columns = [v["name"] for v in variables if v["name"] not in barred]
    counted: dict[str, Any] = {}
    if columns:
        try:
            found = _marginals(ctx, ws, columns, ws.get("split")["mask_digest"])
        except TableAnswerWithheld:
            found = {}
        for name in columns:
            entry = found.get(name) or {}
            if entry.get("n") is None:
                continue
            stats = entry.get("statistics") or {}
            counted[name] = {
                "n_zero": entry.get("n_zero"),
                "n_of": entry["n"],
                "missing": entry.get("missing"),
                "distinct": entry.get("distinct"),
                "statistics": {k: _signed(stats.get(k)) for k in STATISTICS},
                "levels": {x["label"]: x["count"] for x in entry.get("levels") or []},
            }
    put(ws, ZERO_COUNTS, {"key": key, "columns": counted}, Actor.code)
