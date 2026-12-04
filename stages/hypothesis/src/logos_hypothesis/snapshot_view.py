"""How the hypothesis stage reads the dataset snapshot.

Guards read the snapshot through these functions. A model reads only ``agent_view``: what each
column is and what the question asks, and what the dataset stage says of each pair, its leads and
which check found something on which columns. Ranges and the statistics of a finding stay out of
it, because they can carry statistics of an outcome."""

from __future__ import annotations

from collections.abc import Collection
from typing import Any

from logos_contract.handoff_dataset import (
    DESCRIPTIVE,
    LEAKAGE_FLAG,
    NEAR_COPY,
    TIME_TIERS,
    Claim,
    Timeline,
)
from logos_contract.handoff_decisions import COLUMN_TIME
from logos_engine import decisions
from logos_engine.harness import Workspace

from logos_hypothesis.time_order import column_fields

#: What a model reads of a row of the question map.
_QUESTION_FIELDS = ("kind", "column", "requirement", "coverage", "defined_outcome")
#: The dimensions of the fitness of a pair.
_PAIR_SIDES = (
    "timing", "measurement", "sample_strength", "missing", "positivity", "cluster",
    "generalisation",
)  # fmt: skip


def dictionary(snapshot: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The dictionary rows by column name, in dictionary order."""
    return {str(row["column"]): row for row in snapshot.get("dictionary") or [] if "column" in row}


def leaking(snapshot: dict[str, Any]) -> set[str]:
    """The columns a data check flags as possibly carrying the outcome."""
    return {
        column
        for check in snapshot.get("data_checks") or []
        if check.get("kind") == LEAKAGE_FLAG
        for column in check.get("columns") or []
    }


def leakage_judged(snapshot: dict[str, Any]) -> bool:
    """Whether the dataset stage could look for leakage. It reads the exploration rows only, so a
    snapshot with no split, or a split that leaves no exploration part, has no leakage flag because
    nothing was read, not because every column is clean."""
    checks = (snapshot.get("ida_summary") or {}).get("checks") or []
    if leakage := next((check for check in checks if check.get("check_id") == "leakage"), None):
        return leakage.get("result") in ("found", "none_found")
    fractions = (snapshot.get("split") or {}).get("fractions") or {}
    return float(fractions.get("exploration") or 0) > 0


def near_copies(snapshot: dict[str, Any], outcomes: Collection[str]) -> dict[str, str]:
    """The columns that a ``near_copy`` finding pairs with an outcome, each with the outcome it
    copies."""
    found: dict[str, str] = {}
    for finding in snapshot.get("findings") or []:
        pair = list(finding.get("columns") or []) if finding.get("check_id") == NEAR_COPY else []
        if len(pair) != 2:
            continue
        for column, other in ((pair[0], pair[1]), (pair[1], pair[0])):
            if other in outcomes and column not in outcomes:
                found.setdefault(column, other)
    return found


def current_timeline(ws: Workspace | None, snapshot: dict[str, Any]) -> Timeline:
    """The timeline as it stands now: the snapshot's, with the tier of each column the researcher
    confirmed since (the ledger holds it, the snapshot is the stage's start). A model that reads
    the snapshot's tier alone is told a column is unplaced after the researcher placed it."""
    timeline = Timeline.of_snapshot(snapshot)
    if ws is None:
        return timeline
    records = decisions.of_workspace(ws, snapshot.get("decisions") or [])
    columns = dict(timeline.columns)
    for column in dict.fromkeys(r.subject for r in records if r.kind == COLUMN_TIME):
        said = decisions.researcher_answer(records, COLUMN_TIME, column)
        if said is not None and said.value in TIME_TIERS and said.value in timeline.tiers:
            columns[column] = Claim(value=said.value, source="researcher", status="confirmed")
    return timeline.model_copy(update={"columns": columns})


def dictionary_rows(
    snapshot: dict[str, Any], timeline: Timeline | None = None
) -> list[dict[str, Any]]:
    """Each column as a model reads it, with the fields that have a value."""
    timeline = timeline or Timeline.of_snapshot(snapshot)
    return [
        {k: v for k, v in column_fields(row, timeline).items() if v is not None}
        for row in dictionary(snapshot).values()
    ]


ANSWERABLE, PARTIAL, UNKNOWN, DESCRIBABLE, NOT_ANSWERABLE = (
    "answerable",
    "partial",
    "unknown",
    "describable",
    "not_answerable",
)
#: The feasibility of a pair, from what the table can answer best to what it cannot. A pair at
#: the ``descriptive`` ceiling is describable: the table gives an estimate with its interval, not
#: a test of an association, so the direction stays a gap that ranks after those it can test.
FEASIBILITY_ORDER = (ANSWERABLE, PARTIAL, UNKNOWN, DESCRIBABLE, NOT_ANSWERABLE)
#: The sides of a pair that limit what the table can answer when the dataset stage limits them.
_LIMITING_SIDES = ("measurement", "missing", "positivity", "cluster")


def feasibility(snapshot: dict[str, Any], exposure: str, outcome: str) -> tuple[str, str]:
    """What the table can answer for one column pair, and why. Code reads it from what the dataset
    stage wrote of the pair and its columns; nothing here reads a value of the table."""
    row = next(
        (
            p
            for p in snapshot.get("pair_fitness") or []
            if (p.get("exposure"), p.get("outcome")) == (exposure, outcome)
        ),
        None,
    )
    if near_copies(snapshot, [outcome]).get(exposure) == outcome:
        return NOT_ANSWERABLE, f"{exposure} is a near copy of {outcome}"
    if exposure in leaking(snapshot):
        return NOT_ANSWERABLE, f"a data check says {exposure} may carry the outcome"
    if Timeline.of_snapshot(snapshot).precedes(outcome, exposure):
        return NOT_ANSWERABLE, f"{outcome} is confirmed to come before {exposure}"
    if row is not None and row.get("claim_ceiling") == DESCRIPTIVE:
        return (
            DESCRIBABLE,
            f"the dataset stage says {exposure} and {outcome} can only be described or estimated",
        )
    held = [s for s in _LIMITING_SIDES if row is not None and row[s]["status"] == "limited"]
    if row is not None and row["sample_strength"]["status"] != "ok":
        held.append("sample strength")
    doubted = {r.get("column") for r in snapshot.get("sensitivity_requests") or []}
    held += [f"a doubt about the values of {c}" for c in (exposure, outcome) if c in doubted]
    unjudged = [] if leakage_judged(snapshot) else [f"leakage of {exposure} is not judged"]
    if held:
        return PARTIAL, ", ".join(held + unjudged)
    if row is None:  # a pair the dataset stage did not assess stays unknown, whatever else is said
        return UNKNOWN, ", ".join(
            [f"the dataset stage did not assess {exposure} and {outcome}", *unjudged]
        )
    if unjudged:
        return PARTIAL, unjudged[0]
    return ANSWERABLE, ""


def _question_row(row: dict[str, Any]) -> dict[str, Any]:
    """A row of the question map as a model reads it. A population row also gives the levels
    that name the people (labels, never counts) and whether the researcher confirmed it: the
    population is part of the question, and an unconfirmed one is run as every row."""
    shown = {k: row[k] for k in _QUESTION_FIELDS if row.get(k) is not None}
    if row.get("kind") == "population":
        shown["levels"] = list(row.get("levels") or [])
        shown["confirmed_by_researcher"] = row.get("coverage_by") == "researcher"
    return shown


def _pair_row(row: dict[str, Any]) -> dict[str, Any]:
    """What the dataset stage says of a pair: the status and the reason of each dimension, and
    the strongest claim the pair can carry. The dataset stage wrote each reason with a count below
    the minimum cell left unsaid; the effect the rows detect (``mde``) is not shown."""
    shown = {
        k: row[k]
        for k in ("exposure", "outcome", "claim_ceiling", "exploratory_lead_id")
        if k in row
    }
    for side in _PAIR_SIDES:
        if isinstance(row.get(side), dict):
            shown[side] = {k: row[side][k] for k in ("status", "reason") if k in row[side]}
    return shown


def _validity_rows(snapshot: dict[str, Any]) -> list[dict[str, Any]]:
    """Agent-stated range limits and the outcomes of checks known to use exploration rows."""
    rows = []
    for check in snapshot.get("data_checks") or []:
        run = check.get("run") or {}
        shown = {k: check[k] for k in ("id", "kind", "columns", "source_mark") if k in check}
        if check.get("kind") == "no_bound":
            rows.append({**shown, "reason": check.get("reason", "")})
        elif run.get("rows") == "exploration":
            counts = {k: run[k] for k in ("rows", "status", "rows_checked", "failing") if k in run}
            rows.append({**shown, "run": counts})
    return rows


def agent_view(ws: Workspace, snapshot: dict[str, Any]) -> dict[str, Any]:
    """The snapshot as a model reads it, with exploration results and no individual cell values."""
    timeline = current_timeline(ws, snapshot)
    view = {
        "dictionary": dictionary_rows(snapshot, timeline),
        "question_map": [_question_row(row) for row in snapshot.get("question_map") or []],
        "table_limits": list(snapshot.get("table_limits") or []),
    }
    if reading := snapshot.get("question_reading"):
        view["question_reading"] = reading
    if audit := snapshot.get("dataset_review"):
        view["dataset_review"] = audit
    if pairs := snapshot.get("pair_fitness"):
        view["pair_fitness"] = [_pair_row(row) for row in pairs if isinstance(row, dict)]
    if timeline.measurement_timing:
        view["measurement_timing"] = [
            {
                "reference": item.reference,
                "asked": item.asked,
                "columns": {
                    name: claim.model_dump(mode="json", exclude={"evidence"})
                    for name, claim in item.columns.items()
                },
            }
            for item in timeline.measurement_timing
        ]
    if checks := _validity_rows(snapshot):
        view["data_checks"] = checks
    if found := snapshot.get("findings"):
        # which check found something on which columns, by id, so a rival or a claim can cite it
        # as its ground; the statistic and the counts stay out
        view["findings"] = [
            {k: f[k] for k in ("id", "check_id", "category", "columns", "severity") if f.get(k)}
            for f in found
            if isinstance(f, dict)
        ]
    if leads := snapshot.get("leads"):
        view["leads"] = [
            {k: v for k, v in lead.items() if k not in ("call", "given_call")}
            for lead in leads
            if isinstance(lead, dict)
        ]
    return view
