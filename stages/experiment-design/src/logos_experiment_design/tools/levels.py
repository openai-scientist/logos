"""show_levels: the level labels of categorical variables, released by the data host.

The dictionary lists no levels, so a program that names a reference level, an event level or a
population level would guess its spelling. The labels and counts come from the same ``relations``
operation and read the same rows as the diagnosis (those outside the confirmation part), with no
population and no related column, so they pass the same disclosure limits."""

from __future__ import annotations

from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import HarnessTool, current_workspace
from pydantic import BaseModel, Field

from logos_experiment_design import releases
from logos_experiment_design.tools.common import refuse
from logos_experiment_design.workspace import short_list, variables_of

SHOW_LEVELS = ActionType(name="experiment_design.show_levels", group=ActionGroup.read_compute)
VARIABLE_ROWS = ActionType(name="experiment_design.variable_rows", group=ActionGroup.read_compute)


class LevelsArgs(BaseModel):
    variables: list[str] = Field(
        min_length=1, description="Dictionary columns whose level labels you need."
    )


def _shown(ws: Any, name: str) -> dict[str, Any]:
    column = releases.shown_levels(ws, name) or {}
    return {
        "levels": [{"label": x["label"], "count": x["count"]} for x in column.get("levels", [])],
        "rarer_levels_merged": bool(column.get("merged")),
    }


def _show(ctx: RunContext, args: LevelsArgs) -> dict[str, Any]:
    ws = current_workspace()
    known = variables_of(ws)
    if unknown := [v for v in dict.fromkeys(args.variables) if v not in known]:
        return refuse(
            f"these variables are not in the dictionary: {short_list(unknown)}; read the object "
            "'hypothesis_variables' for the columns"
        )
    names = list(dict.fromkeys(args.variables))
    if reason := releases.release_missing(ctx, ws, [releases.levels_args(ws, n) for n in names]):
        return refuse(reason)
    return {"variables": {name: _shown(ws, name) for name in names}}


class RowsArgs(BaseModel):
    variables: list[str] = Field(min_length=1, description="Dictionary columns to describe.")


def _rows(ctx: RunContext, args: RowsArgs) -> dict[str, Any]:
    """The dictionary rows of the named columns: what the dictionary says, never data."""
    known = variables_of(current_workspace())
    names = list(dict.fromkeys(args.variables))
    if unknown := [v for v in names if v not in known]:
        return refuse(
            f"these variables are not in the dictionary: {short_list(unknown)}; the object "
            "'hypothesis_variables' lists every column"
        )
    return {"rows": [known[n] for n in names]}


def levels_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "show_levels",
                "Release the level labels, with counts, of categorical variables (the "
                "dictionary lists none). Call it before a program names a reference level, an "
                "event level or a population level. The counts are of the rows outside the "
                "confirmation part (every row when the run has no split). Levels held by fewer "
                "rows than min_cell are merged and not shown.",
                LevelsArgs,
                _show,
                memo=False,
                mutates=True,
            ),
            SHOW_LEVELS.name,
        ),
        HarnessTool(
            Tool(
                "variable_rows",
                "The dictionary rows (meaning, measure, type, unit, role) of the named columns. "
                "The object 'hypothesis_variables' holds the rows of the hypotheses' variables "
                "and the names of every other column; use this for any other column.",
                RowsArgs,
                _rows,
            ),
            VARIABLE_ROWS.name,
        ),
    ]
