"""A few data rows for a model, only where the data are public and already on the cloud. A model
may read at most ``public_sample_rows`` rows of the exploration part of the primary source, and
only when the source sits on the platform, its licence is open, and the exploration part is
decided; an upload counts only when its licence is open, and a local file stays aggregate only.
Identifiers, free text and columns that look like personal data never leave. Code remembers every
row it showed, and the disclosure check finds a published text that holds one of them."""

from __future__ import annotations

import json
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from typing import Any

import pandas as pd
from logos_engine.context import RunContext
from logos_engine.harness import Workspace
from logos_engine.harness.tool_rules import ToolRule
from logos_tables.ops import cleaned
from logos_tables.recipe import kept_words
from logos_tables.relations import Rows, _part_rows

from logos_dataset import derived, tables
from logos_dataset.jsonsafe import to_jsonable
from logos_dataset.screen import exploration_rows, no_value_names
from logos_dataset.tools.public import is_open_licence
from logos_dataset.workspace import PRIMARY, limits_of, put, sources_of

SHOWN = "sample_shown"  # the rows shown to a model, for the check of the published texts
MAX_CELL = 60  # characters of a cell a model reads


@dataclass
class Call:
    """What ``read_sample`` is asked to check."""

    ws: Workspace
    columns: list[str]
    rows: int


def _primary(ws: Workspace) -> dict[str, Any] | None:
    return next((s for s in sources_of(ws) if s["id"] == PRIMARY), None)


def readable_columns(ws: Workspace) -> list[str]:
    """The columns a sample may hold: not an identifier, free text or personal data, not a key."""
    card = (ws.get("data_card") or {}).get("variables", [])
    barred = set(no_value_names(card))
    return [v["name"] for v in card if v["name"] not in barred]


def _allowed(call: Call) -> str | None:
    cap = limits_of(call.ws).public_sample_rows
    source = _primary(call.ws)
    if not cap or source is None:
        return "this run reads no data row: only aggregates"
    if source.get("location") != "platform":
        return "the data are on the researcher's machine: only aggregates leave it"
    if not is_open_licence(source.get("licence")):
        return "the licence of the source is not open: only aggregates"
    if exploration_rows(call.ws) is None:
        return "the exploration part is not decided yet: ask again after the split"
    return None


def _columns(call: Call) -> str | None:
    barred = [c for c in call.columns if c not in readable_columns(call.ws)]
    return f"these columns may not be read: {', '.join(barred)}" if barred else None


def _count(call: Call) -> str | None:
    cap = limits_of(call.ws).public_sample_rows
    return None if 1 <= call.rows <= cap else f"ask for between 1 and {cap} rows"


#: The hard rules of ``read_sample``: the tool description prints them and the same list checks
#: the call.
RULES = (
    ToolRule(
        "Rows are read only from a source that is on the platform, has an open licence and whose "
        "exploration part is decided; otherwise there are only aggregates.",
        _allowed,
        "use the counts, the levels and the statistics of the data card",
    ),
    ToolRule(
        "A column that holds an identifier, free text or personal data is not read.",
        _columns,
        "name columns from the list the argument offers",
    ),
    ToolRule(
        "Ask for at least one row and at most the cap of this run.",
        _count,
        "ask for fewer rows",
    ),
)


def rows_of(ctx: RunContext, ws: Workspace, columns: list[str], count: int) -> list[dict[str, Any]]:
    """``count`` rows of the exploration part, drawn by the seed of the split, with ``columns``."""
    recipe = derived.recipe_of(ws)
    raw = tables.read_table(ctx, PRIMARY, kept_words(recipe.steps))
    frame = cleaned(raw, recipe)  # the table the operations draw the split over
    part = _part_rows(frame, Rows.model_validate(exploration_rows(ws)))
    seed = int((_primary(ws) or {})["sha256"][:8], 16)
    picked = part.sample(n=min(count, len(part)), random_state=seed)[columns]
    return [{c: _cell(v) for c, v in row.items()} for row in to_jsonable(picked.to_dict("records"))]


def _cell(value: Any) -> Any:
    return value[:MAX_CELL] if isinstance(value, str) else value


def remember(ws: Workspace, shown: Iterable[dict[str, Any]]) -> None:
    """Keep the rows shown, so that a published text can be searched for them."""
    put(ws, SHOWN, [*(ws.get(SHOWN) or []), *(list(r.values()) for r in shown)])


def _forms(row: Collection[Any]) -> list[str]:
    """The ways a row is written when it is copied: as a list in JSON, as a line of a delimited
    file and as a line of a table of text."""
    cells = [None if isinstance(v, float) and pd.isna(v) else v for v in row]
    text = ["" if v is None else str(v) for v in cells]
    return [
        json.dumps(cells, ensure_ascii=False),
        *(sep.join(text) for sep in (",", ";", "\t", " | ", "|")),
    ]


def leaks(ws: Workspace, text: str) -> int:
    """How many rows shown to a model are copied into ``text``. A row of one cell is no row."""
    return sum(
        1
        for row in ws.get(SHOWN) or []
        if len(row) >= 2 and any(form in text for form in _forms(row))
    )
