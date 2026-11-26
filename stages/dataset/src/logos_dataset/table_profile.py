"""The descriptive profile of the table that the snapshot publishes: for each column its kind, the
share of empty cells and, for a number, the mean, SD, quartiles and range, for a label the levels
with their counts.

The profile is computed on the exploration rows of the split and on no others, for every column,
the outcome included: a confirmation row never shapes a number published before the lock. It says
which rows it was computed on. A run with no exploration part has no profile, and says why. The
operation is ``marginals``, which reads each column alone; its disclosure rules (a level under
``min_cell`` rows is not listed, no statistic of a column with few numbers) hold here, and a count
that would give a small one back by subtraction is withheld.

The screening findings follow the tier policy instead (I2: the outcome read alone, on the whole
table), so a count of the outcome's zeros or ends there is taken on every row, while the numbers of
this profile use the exploration rows."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from logos_contract import TableRecipe
from logos_engine import RunContext
from logos_engine.harness import Actor, Workspace
from logos_tables.quality import names_small

from logos_dataset import screen, tables
from logos_dataset.workspace import PRIMARY, declared_outcomes, limits_of, put

#: The workspace object that holds the profile with what it was computed from.
OBJECT = "table_profile"
#: The statistics a number gets, in the order a reader expects them.
_STATISTICS = ("mean", "sd", "min", "p25", "median", "p75", "max")


def _value(entry: Mapping[str, Any] | None) -> float | None:
    """A statistic of an answer: it leaves as a size and a sign, since an answer holds no negative
    number."""
    if entry is None:
        return None
    return -entry["abs"] if entry["negative"] else entry["abs"]


def _levels(entry: Mapping[str, Any], filled: int, min_cell: int) -> dict[str, Any]:
    """The levels an answer lists with their counts. Levels of fewer rows are not listed, so the
    rows they hold are ``filled`` less the listed ones: when that is small, the largest level's
    count goes too, so no small count comes back by subtraction."""
    levels = [dict(level) for level in entry.get("levels") or []]
    unlisted = int(entry.get("unlisted") or 0)
    left = filled - sum(level["count"] for level in levels)
    if levels and unlisted and 0 < left < min_cell:
        max(levels, key=lambda level: level["count"])["count"] = None
    return {"levels": levels, "levels_not_listed": unlisted}


def _column(
    kind: str | None, entry: Mapping[str, Any], min_cell: int, hide_values: bool
) -> dict[str, Any]:
    filled, missing = int(entry["n"]), int(entry["missing"])
    rows = filled + missing
    shown: dict[str, Any] = {"kind": kind or entry["kind"], "measure": entry["kind"]}
    if names_small(missing, rows, min_cell):
        shown["missing_share"] = None  # a share of the rows is the count of its rows again
    else:
        shown["missing_share"] = round(missing / rows, 4) if rows else None
    if hide_values:  # an identifier, free text or personal data: its values do not leave
        return shown
    if entry["kind"] == "numeric":
        stats = entry.get("statistics")
        shown["statistics"] = (
            None if stats is None else {k: _value(stats.get(k)) for k in _STATISTICS}
        )
    else:
        shown |= _levels(entry, filled, min_cell)
    return shown


def refresh(
    ctx: RunContext,
    ws: Workspace,
    recipe: TableRecipe | None,
    inputs: Mapping[str, Any],
    kinds: Mapping[str, str | None],
    no_value: Sequence[str],
) -> None:
    """Profile the table on the exploration rows of the stored split and store the result with the
    inputs of that split. ``kinds`` maps each column of the cleaned table to the kind the data
    card gives it; ``no_value`` names the columns whose values may not leave."""
    rows = screen.exploration_rows(ws)
    split = ws.get("split") or {}
    explored = (split.get("parts") or {}).get("exploration", 0)
    base: dict[str, Any] = {"inputs": dict(inputs), "mask_digest": split.get("mask_digest")}
    if rows is None or "exploration" not in (split.get("fractions") or {}) or not explored:
        why = "the run has no exploration part, so no row may be read before the lock"
        put(ws, OBJECT, {**base, "rows": {"part": None, "reason": why}, "columns": {}}, Actor.code)
        return
    min_cell = limits_of(ws).min_cell
    columns = list(kinds)
    # the operation needs the name of one outcome; it reads each column alone, so the choice of
    # name changes no answer
    outcomes = declared_outcomes(ws) or columns[:1]
    (answer,) = tables.answered(
        ctx,
        ws,
        PRIMARY,
        [
            tables.call(
                "marginals",
                columns=columns,
                outcomes=outcomes,
                min_cell=min_cell,
                rows=rows,
            )
        ],
        recipe,
    )
    where = {
        "part": "exploration",
        "n": explored,
        "of_all_rows": split.get("n_rows"),
        "fraction": split["fractions"]["exploration"],
        "note": "every column, the outcome included, on the exploration rows only; no confirmation "
        "row is read",
        # a 0 or a code the file does not declare is a value here: whether it means a missing
        # value is for the agent to find in the data, not for this count
        "missing_share_counts": "empty cells only",
    }
    if "marginals" not in answer:
        reason = str(answer.get("error") or "the table could not answer")
        put(ws, OBJECT, {**base, "rows": where, "columns": {}, "unavailable": reason}, Actor.code)
        return
    hidden = set(no_value)
    found = {
        name: _column(kinds.get(name), entry, min_cell, name in hidden)
        for name, entry in answer["marginals"].items()
    }
    put(ws, OBJECT, {**base, "rows": where, "columns": found}, Actor.code)


def published(ws: Workspace, inputs: Mapping[str, Any]) -> dict[str, Any]:
    """The profile as the snapshot states it; empty while none was computed or when it was computed
    for a table or a question that no longer stands."""
    stored = ws.get(OBJECT)
    if not stored or stored.get("inputs") != dict(inputs):
        return {}
    return {k: v for k, v in stored.items() if k not in ("inputs", "mask_digest")}
