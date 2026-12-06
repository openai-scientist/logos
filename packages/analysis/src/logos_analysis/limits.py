"""The limits of the data as a package states them: each limit record of the snapshot is read
again against the plan and the statements of the source, so a limit that a later record settles is
dropped or reworded from data. A text with no record, or whose kind has no settler, stays as it
was: nothing is dropped that this module does not understand."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from logos_analysis.planned_power import planned_power

Record = Mapping[str, Any]
Programs = Sequence[Mapping[str, Any]]


def _names(programs: Programs, key: str) -> set[str]:
    return {str(c) for p in programs for c in p.get(key) or []}


def _measurement(
    record: Record, snapshot: Mapping[str, Any], programs: Programs, hypotheses: Programs = ()
) -> str | None:
    """Self-report limits only the columns of the claim that the researcher-confirmed groups of the
    source call self-report. A table-level word with no confirmed groups stays."""
    attributes = next(
        (s["attributes"] for s in snapshot.get("sources") or [] if s.get("attributes")), {}
    )
    groups = attributes.get("measurement_groups") or []
    columns = sorted(_names(programs, "exposure") | _names(programs, "outcome"))
    if not groups or not attributes.get("confirmed") or not columns:
        return str(record["text"])
    by_column = {c: g["measurement"] for g in groups for c in g["columns"]}
    table = attributes.get("measurement")
    reported = [c for c in columns if by_column.get(c, table) == "self_report"]
    return f"self-reported answers ({', '.join(reported)})" if reported else None


def _covariates(
    record: Record, snapshot: Mapping[str, Any], programs: Programs, hypotheses: Programs = ()
) -> str | None:
    """A pair whose positivity waited for covariates: once a plan names them for the pair, the limit
    says that no check ran against them, which is what is known."""
    exposure, _, outcome = str(record["subject"]).partition("/")
    of_pair = [
        p
        for p in programs
        if exposure in (p.get("exposure") or []) and outcome in (p.get("outcome") or [])
    ]
    named = sorted(_names(of_pair, "covariates"))
    if not named:
        return str(record["text"])
    return (
        f"whether every kind of row could have received each level of {exposure} was not checked "
        f"against the planned covariates ({', '.join(named)})"
    )


def _allocation(
    record: Record, snapshot: Mapping[str, Any], programs: Programs, hypotheses: Programs = ()
) -> str | None:
    """The allocation limit, once the researcher answered the split question: the plan holds the
    power at the smallest effect of interest the design computed (``planned_power``; the weakest
    point when none is stated). The limit then states the real groups of the weakest comparison,
    that power and how much a significant estimate would exaggerate, or drops when the power meets
    ``min_power`` (the plan's ``decision_rule.mde_power``, the threshold the diagnosis uses). With
    no power or no recorded groups it stays as the record states it."""
    arms = record.get("arms")
    held = [found["points"] for h in hypotheses if (found := planned_power(h)) is not None]
    points = [p for each in held for p in each]
    if not arms or len(arms) != 2 or not points:
        return str(record["text"])
    weakest = min(points, key=lambda p: p["power"])
    power = weakest["power"]
    needed = [
        float(m)
        for h in hypotheses
        if isinstance(m := (h.get("decision_rule") or {}).get("mde_power"), int | float)
    ]
    if needed and power >= max(needed):
        return None
    ratio = weakest["type_m"]
    exaggerated = (
        f" and a significant estimate would exaggerate a true effect of that size by about "
        f"{ratio:.1f}x"
        if ratio is not None
        else ""
    )
    return (
        f"the groups of the weakest comparison are {arms[0]} and {arms[1]} rows; the confirmation "
        f"power is {power:g} at an effect of {weakest['value']:g}, so a test may miss a real "
        "effect" + exaggerated
    )


def _placement(column: str, program: Mapping[str, Any]) -> str | None:
    """How one program places the levels of ``column``: through a filter of its rows or a binarize
    of the column, as the words a reader needs; None when the program reads the column as it is,
    and empty when it does not read the column at all."""
    if any(f.get("variable") == column for f in program.get("population") or []):
        return f"the plan keeps the rows of chosen levels of {column}"
    for t in program.get("transforms") or []:
        if column not in (t.get("variables") or []):
            continue
        levels = ", ".join(str(v) for v in t.get("levels") or [])
        if t.get("kind") == "binarize" and levels:
            against = [str(v) for v in t.get("against") or []]
            return (
                f"the plan compares {levels} of {column} against {', '.join(against)} and leaves "
                "the rows of any other level out"
                if against
                else f"the plan compares {levels} of {column} against every other level"
            )
        return f"the plan recodes {column} before the test reads it"
    read = {str(c) for key in ("exposure", "outcome", "covariates") for c in program.get(key) or []}
    return None if column in read else ""


def _plan_requirement(
    record: Record, snapshot: Mapping[str, Any], programs: Programs, hypotheses: Programs = ()
) -> str | None:
    """A requirement recorded on a column of the question: once every program that reads the column
    places its levels (a filter or a binarize), the limit states how the plan placed them; a program
    that reads the column as it is keeps the requirement as the record states it."""
    columns = [c for c in str(record["subject"]).split(",") if c]
    if not columns or not programs:
        return str(record["text"])
    said: list[str] = []
    for column in columns:
        for program in programs:
            placed = _placement(column, program)
            if placed is None:
                return str(record["text"])
            if placed:
                said.append(placed)
    return "; ".join(dict.fromkeys(said)) or None


#: The settler of each kind of limit record: the new text, or None when the limit no longer holds.
_SETTLERS: dict[str, Callable[[Record, Mapping[str, Any], Programs, Programs], str | None]] = {
    "measurement": _measurement,
    "covariates": _covariates,
    "allocation": _allocation,
    "plan_requirement": _plan_requirement,
}


def limits_in_force(
    snapshot: Mapping[str, Any],
    plan: Mapping[str, Any],
    hids: Sequence[str],
    texts: Sequence[str],
) -> list[tuple[str, Record | None]]:
    """Each of ``texts`` (limits of the data as the snapshot states them) that still holds for the
    hypotheses ``hids`` of ``plan``, with its limit record when it has one. A reworded limit
    keeps its record."""
    records = {
        str(r.get("text")): r for r in snapshot.get("limit_records") or [] if isinstance(r, Mapping)
    }
    chosen = [h for h in plan.get("hypotheses") or [] if h.get("id") in hids]
    programs = [h.get("program") or {} for h in chosen]
    found: list[tuple[str, Record | None]] = []
    for text in texts:
        record = records.get(text)
        settle = _SETTLERS.get(str(record.get("kind"))) if record else None
        new = settle(record, snapshot, programs, chosen) if record and settle else text
        if new is not None:
            found.append((new, record))
    return found
