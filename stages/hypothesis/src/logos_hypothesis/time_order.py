"""What the hypothesis stage reads of the time order and of the ceiling of a claim.

Two columns are ordered only through ``Timeline.precedes``: a claim that is not confirmed orders
nothing, whatever a model proposed. The ceiling of each exposure and outcome pair comes from the
dataset stage; code never raises it here."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from logos_contract.handoff_dataset import (
    ASSOCIATION,
    CAUSAL,
    DESCRIPTIVE,
    INTERNAL_DIMENSIONS,
    Timeline,
)

#: The kind of a column risk that comes from the ceiling of the pair.
CEILING = "claim_ceiling"


def column_fields(row: dict[str, Any], timeline: Timeline) -> dict[str, Any]:
    """A dictionary row as a model reads it: name, type and role, with the tier of the column and
    how far that tier is settled."""
    fields = {k: row[k] for k in ("column", "type", "role") if k in row}
    claim = timeline.columns.get(str(row.get("column")))
    fields["time_tier"] = claim.value if claim else None
    fields["time_status"] = claim.status if claim else "unknown"
    return fields


#: What holds a pair below the claim beside its time order, which the design stage asks about.
_NOT_TIMING = tuple(name for name in INTERNAL_DIMENSIONS if name != "timing")


def _limits(pair: dict[str, Any]) -> str:
    """The reasons of the pair that an answer on timing cannot lift."""
    return "; ".join(
        str(pair[name]["reason"])
        for name in _NOT_TIMING
        if pair[name]["status"] != "ok" and pair[name].get("reason")
    )


def _held_beside_timing(pair: dict[str, Any]) -> bool:
    return any(pair[name]["status"] != "ok" for name in _NOT_TIMING)


def ceiling_risks(
    variables: dict[str, list[str]], claim_type: str, pairs: Sequence[dict[str, Any]]
) -> list[tuple[str, str]]:
    """``(kind, text)`` of each pair whose ceiling is below the claim for a reason an answer on
    timing cannot lift: a pair that can only be described, or a causal claim on a pair that
    something other than its time order holds at an association. A pair held only by its
    unsettled time order is no risk here, because the design stage asks about it."""
    found: list[tuple[str, str]] = []
    for pair in pairs:
        if pair["exposure"] not in variables["exposure"]:
            continue
        if pair["outcome"] not in variables["outcome"]:
            continue
        name = f"{pair['exposure']} and {pair['outcome']}"
        if pair["claim_ceiling"] == DESCRIPTIVE:
            found.append(
                (
                    CEILING,
                    f"the dataset stage says the pair {name} can only be described, not tested as "
                    f"an association: {_limits(pair)}",
                )
            )
        elif (
            claim_type == CAUSAL
            and pair["claim_ceiling"] == ASSOCIATION
            and (pair["timing"]["status"] == "ok" or _held_beside_timing(pair))
        ):
            found.append(
                (
                    CEILING,
                    f"the dataset stage holds the pair {name} at an association, so a causal "
                    f"claim goes further than the table can carry: {_limits(pair)}",
                )
            )
    return found
