"""What the hypothesis stage reads of the time order and of the ceiling of a claim.

Two columns are ordered only through ``Timeline.precedes``: a claim that is not confirmed orders
nothing, whatever a model proposed. The ceiling of each exposure and outcome pair comes from the
dataset stage; code never raises it here.

The dataset stage proposes a tier for each column and the researcher confirms the tiers on one
grouped card; a confirmed tier orders its column, and the refusals that read a confirmed order
refuse on it. A late tier nobody confirmed changes no decision: the researcher reads it as a
risk."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from logos_contract.handoff_dataset import (
    ASSOCIATION,
    CAUSAL,
    DESCRIPTIVE,
    FLOOR_CEILING,
    INTERNAL_DIMENSIONS,
    RARE_EVENT,
    SCALE_SHIFT,
    UNIT_BREAK,
    Timeline,
)
from logos_contract.words import AXIS_LABELS

#: The kind of a column risk that comes from the ceiling of the pair.
CEILING = "claim_ceiling"
#: The kind of a column risk that comes from a late tier nobody confirmed.
UNCONFIRMED_TIME = "time_tier_unconfirmed"
#: The kind of a column risk for a pair the dataset stage wrote no row for.
UNASSESSED_PAIR = "claim_ceiling_unknown"
#: The kind of a column risk for a side of the pair the dataset stage limits.
PAIR_LIMIT = "pair_limit"
#: The kind of a column risk from a finding of the dataset stage on a named column.
COLUMN_FINDING = "column_finding"
#: The risks the researcher reads and the agent is never sent back for.
SHOWN_ONLY = frozenset({UNCONFIRMED_TIME, UNASSESSED_PAIR, PAIR_LIMIT, COLUMN_FINDING})

#: What each finding on a column says, in words without a number of the column.
_FINDING_WORDS = {
    FLOOR_CEILING: "many of its values sit at its lowest or highest value",
    RARE_EVENT: "one of its two values is rare",
    SCALE_SHIFT: "its scale seems to change across the table",
    UNIT_BREAK: "its values seem to change unit",
}


def column_fields(row: dict[str, Any], timeline: Timeline) -> dict[str, Any]:
    """A dictionary row as a model reads it: name, type, role and meaning, with the tier of the
    column and how far that tier is settled."""
    fields = {
        k: row[k]
        for k in ("column", "type", "role", "meaning", "measure", "semantic_type")
        if k in row
    }
    if coding := row.get("order_coding"):
        # the order the dataset stage coded the labels in, and whether anyone confirmed it; the
        # labels only, never a count
        labels = sorted(coding.get("labels") or [], key=lambda item: item.get("value", 0))
        fields["order_coding"] = {
            "status": coding.get("status"),
            "levels_in_order": [item["label"] for item in labels],
        }
    claim = timeline.columns.get(str(row.get("column")))
    fields["time_tier"] = claim.value if claim else None
    fields["time_status"] = claim.status if claim else "unknown"
    return fields


def _late(column_tier: str, outcomes: Sequence[str], timeline: Timeline) -> bool:
    """Whether a tier is the last of the timeline or later than the tier of an outcome."""
    rank = timeline.tiers.index(column_tier)
    claims = (timeline.columns.get(outcome) for outcome in outcomes)
    tiers = [claim.value for claim in claims if claim is not None and claim.value is not None]
    return rank == len(timeline.tiers) - 1 or any(
        rank > timeline.tiers.index(str(t)) for t in tiers
    )


def time_risks(variables: dict[str, list[str]], timeline: Timeline) -> list[tuple[str, str]]:
    """``(kind, text)`` of each exposure column on a late tier that nobody confirmed."""
    found: list[tuple[str, str]] = []
    for column in variables["exposure"]:
        claim = timeline.columns.get(column)
        if claim is None or claim.value is None or claim.status == "confirmed":
            continue
        if _late(str(claim.value), variables["outcome"], timeline):
            found.append(
                (
                    UNCONFIRMED_TIME,
                    f"the tier '{claim.value}' of the exposure {column} is proposed and not "
                    "confirmed: if the column was fixed after the outcome, it cannot be its cause",
                )
            )
    return found


#: What holds a pair below the claim beside its time order, which the design stage asks about.
_NOT_TIMING = tuple(name for name in INTERNAL_DIMENSIONS if name != "timing")


def _limits(pair: dict[str, Any]) -> str:
    """The reasons of the pair that an answer on timing cannot lift."""
    return "; ".join(
        str(pair[name]["reason"])
        for name in _NOT_TIMING
        if pair[name]["status"] != "ok" and pair[name].get("reason")
    )


def _held_sides(pair: dict[str, Any]) -> str:
    """The names of the sides that hold the pair, for a model: a reason can quote a count."""
    return ", ".join(name for name in _NOT_TIMING if pair[name]["status"] != "ok")


def _held_beside_timing(pair: dict[str, Any]) -> bool:
    return any(pair[name]["status"] != "ok" for name in _NOT_TIMING)


def ceiling_risks(
    variables: dict[str, list[str]],
    claim_type: str,
    pairs: Sequence[dict[str, Any]],
    *,
    for_model: bool = False,
) -> list[tuple[str, str]]:
    """``(kind, text)`` of each pair whose ceiling is below the claim for a reason an answer on
    timing cannot lift: a pair that can only be described, or a causal claim on a pair that
    something other than its time order holds at an association. A pair held only by its
    unsettled time order is no risk here, because the design stage asks about it. The researcher
    reads the reasons of the dataset stage; ``for_model`` names only the sides they are about."""
    why = _held_sides if for_model else _limits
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
                    f"an association: {why(pair)}",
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
                    f"claim goes further than the table can carry: {why(pair)}",
                )
            )
        elif limited := [side for side in _NOT_TIMING if pair[side]["status"] == "limited"]:
            named = ", ".join(AXIS_LABELS.get(side, side).lower() for side in limited)
            found.append((PAIR_LIMIT, f"the dataset stage limits the pair {name} on: {named}"))
    return found


def unassessed_risks(
    variables: dict[str, list[str]], pairs: Sequence[dict[str, Any]]
) -> list[tuple[str, str]]:
    """``(kind, text)`` of each exposure and outcome pair that the dataset stage wrote no row for,
    an empty list of rows included: what the table can carry for it is not known, which is not the
    same as nothing holding it."""
    assessed = {(pair["exposure"], pair["outcome"]) for pair in pairs}
    return [
        (
            UNASSESSED_PAIR,
            f"the dataset stage did not assess the pair {exposure} and {outcome}, so what the "
            "table can carry for it is not known",
        )
        for exposure in variables["exposure"]
        for outcome in variables["outcome"]
        if (exposure, outcome) not in assessed
    ]


def finding_risks(
    variables: dict[str, list[str]], findings: Sequence[dict[str, Any]]
) -> list[tuple[str, str]]:
    """``(kind, text)`` of what the dataset stage found on a column the claim names, once each. A
    finding judges its first column; the columns after it are what it was compared with."""
    named = {*variables["exposure"], *variables["outcome"]}
    found: dict[tuple[str, str], None] = {}
    for finding in findings:
        words = _FINDING_WORDS.get(str(finding.get("check_id")))
        for column in (finding.get("columns") or [])[:1]:
            if words is not None and column in named:
                text = f"the dataset stage found on {column} that {words}"
                found[(COLUMN_FINDING, text)] = None
    return list(found)


def table_risks(
    variables: dict[str, list[str]],
    claim_type: str,
    snapshot: dict[str, Any],
    *,
    for_model: bool = False,
) -> list[tuple[str, str]]:
    """Every risk of a claim that comes from what the dataset stage says of its pairs, its columns
    and their time order. ``for_model`` leaves out the reasons, which can quote a count."""
    pairs = snapshot.get("pair_fitness") or []
    return (
        ceiling_risks(variables, claim_type, pairs, for_model=for_model)
        + unassessed_risks(variables, pairs)
        + finding_risks(variables, snapshot.get("findings") or [])
        + time_risks(variables, Timeline.of_snapshot(snapshot))
    )
