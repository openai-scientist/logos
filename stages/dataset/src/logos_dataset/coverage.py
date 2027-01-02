"""The coverage card: for each kind of error of the catalogue, whether it was checked (by which
checks), does not apply to this table (why), or was not checked. What no check covers is listed
as not checked, never left out, so a gap shows on the card instead of passing in silence.

A check that ran and found nothing leaves no finding: the suite says which checks it ran. A check
skipped as a whole (a finding ``skipped`` with no column) does not apply when its reason says the
table has nothing for it to read, and is not checked when it failed or waits for the seal.

An unknown finding limits the label only when it touches the question: the outcome, a column a
purpose view hands over, or the unit of observation (``columns_in_use``). The others are on the
card under ``see_also``. Which columns those are is read from the record, never from the kind of
the check that found something."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Literal

from logos_data.kinds import NOT_PROBLEMS
from logos_data.objects import Coverage, Finding, Limitation, PurposeView, Seal
from logos_dataset.findings import CHECKS, NEEDS, ON_REQUEST, SKIPPED, no_role
from logos_dataset.seal import UNITS_SPLIT

State = Literal["checked", "not_applicable", "unchecked"]

#: Each kind of error: its name, as far as its checks reach, and the checks that look for it. One
#: with no check is not looked for by the library: the agent's own check may cover it (``COVERS``).
CATALOGUE: dict[str, tuple[str, tuple[str, ...]]] = {
    "missing": ("Missing", ("co_missing", "little_mcar")),
    "disguised_missing": (
        "Disguised missing codes: words, and numbers far past the others",
        ("missing_words", "end_codes"),
    ),
    "duplicates": ("Duplicates", ("exact_duplicates",)),
    "repeated_units": (
        "Repeated identifiers",
        ("key_candidates", "unit_candidates", "repeated_configuration"),
    ),
    "unit_errors": ("Unit errors by a power of ten, no other factor", ("unit_scale",)),
    "out_of_range": ("Values far from the others or outside what is possible", ()),
    "far_dates": ("Dates far from all the others", ("far_dates",)),
    "label_errors": ("Label errors", ("label_issues",)),
    "careless_responding": ("Careless survey responding", ("careless",)),
    "leakage": ("Leakage", ("leakage",)),
    "sorted_by_outcome": ("File sorted by the outcome", ("sorted_by_outcome",)),
    "inconsistency": ("Contradictions between columns", ("cross_rules",)),
    "mixed_types": ("Mixed types in one column", ("mixed_types", "intake_cells")),
    "structured_text": ("Numbers and dates readable two ways", ("structured_text",)),
    "rounding": ("Floors and ceilings", ("floor_ceiling",)),
    "zero_inflation": ("Zeros that carry meaning", ("zero_inflation",)),
    "sparse_levels": ("Rare levels", ("sparse_levels", "rare_event")),
    "label_variants": ("One label written several ways", ("label_variants",)),
    "collinearity": ("Duplicate columns or linear combinations", ("linear_combination",)),
    "clustering": ("Group structure", ("cluster_icc",)),
    "class_imbalance": ("Class imbalance", ("outcome_profile",)),
    "time_gaps": ("Time gaps and steps", ("time_grid",)),
    "unit_time": ("Time order and attrition within a unit", ("unit_time_order", "attrition")),
    "unit_attributes": ("Unit attributes that change within a unit", ("unit_attributes",)),
    "survey_weights": ("Survey weights", ("weights",)),
}

#: Reasons of a whole-check skip that say the table holds nothing for the check to read: among
#: them a role the check needs that no column holds (``findings.NEEDS``).
NOT_APPLICABLE_REASONS = (
    "no_outcome",
    "numeric_outcome",
    "no_item_block",
    "too_few_columns",
    "too_few_rows",
    *sorted({no_role(check) for check in NEEDS}),
)


def _check_state(check: str, findings: list[Finding], ran: set[str]) -> tuple[State, list[str]]:
    own = [f for f in findings if f.check == check]
    if any(f.kind != SKIPPED for f in own):  # it ran, even if an earlier run was skipped
        return "checked", []
    whole = [f for f in own if f.kind == SKIPPED and not f.columns]
    if whole:
        reasons = sorted({str(f.statistics.get("reason")) for f in whole})
        if all(r in NOT_APPLICABLE_REASONS for r in reasons):
            return "not_applicable", reasons
        return "unchecked", reasons
    if own or check in ran:
        return "checked", []
    return "unchecked", ["not_run"]


def not_considered(findings: list[Finding]) -> list[str]:
    """The columns a check of the relation to the outcome left out, with the reason."""
    out: list[str] = []
    for f in findings:
        if f.kind in ("noise_reference", "leakage_reference"):
            for entry in f.statistics.get("skipped", []):
                name = f"{entry['column']} ({entry['reason']})"
                if name not in out:
                    out.append(name)
    return out


#: Kinds that describe the outcome or a relation with it: read in the picture story, never a
#: limitation.
INFORMATIONAL = (*NOT_PROBLEMS, "leakage_signal")


def unknown_findings(findings: Iterable[Finding]) -> list[Finding]:
    return [
        f
        for f in findings
        if f.status == "unknown"
        and f.source != "rejected"
        and f.kind not in INFORMATIONAL
    ]


def columns_in_use(
    views: Iterable[PurposeView],
    *,
    outcome: str | None,
    seal: Seal | None,
    limitations: Iterable[Limitation],
    data_columns: Iterable[str],
    recipe: Iterable[dict[str, Any]] = (),
) -> set[str] | None:
    """The outcome, the columns the views hand over or filter by, and the columns that name the
    unit of observation (a seal by group, a seal that splits units). None with no view: the whole
    table is handed over then. A view column the data version does not hold was made by the
    recipe: every column a step read is in use with it."""
    views = list(views)
    if not views:
        return None
    used = {c for v in views for c in [*v.columns, *(f["column"] for f in v.filters)]}
    if used - set(data_columns):
        used |= {c for step in recipe for c in step.get("columns", [])}
    if outcome is not None:
        used.add(outcome)
    if seal is not None and seal.method == "by_group":
        used |= set(seal.columns)
    used |= {c for x in limitations if x.kind == UNITS_SPLIT for c in x.columns}
    return used


def touches(columns: Iterable[str], reads_outcome: bool, in_use: set[str] | None) -> bool:
    """Whether a finding touches the question. One that names no column is about the rows
    themselves, the unit of observation."""
    columns = set(columns)
    return in_use is None or reads_outcome or not columns or bool(columns & in_use)


def set_aside(findings: Iterable[Finding], in_use: set[str] | None) -> list[dict[str, Any]]:
    """The unknown findings that touch no column in use, as the card lists them."""
    return [
        {"id": f.id, "check": f.check, "finding": f.kind, "columns": list(f.columns)}
        for f in unknown_findings(findings)
        if not touches(f.columns, f.reads_outcome, in_use)
    ]


def suite_checks() -> set[str]:
    return {c for c in CHECKS if c not in ON_REQUEST}


#: The ``params`` key of an agent's finding that names the kind of error of the catalogue its own
#: check looked for (``Cleaning.add_finding``): the card counts that kind checked by it.
COVERS = "covers"


def _covered_by_agent(findings: list[Finding]) -> dict[str, list[str]]:
    """The agent's own checks of each kind of error, by the findings that name it (not rejected)."""
    out: dict[str, list[str]] = {}
    for f in findings:
        kind = f.params.get(COVERS) if f.source == "agent" else None
        if kind in CATALOGUE and f.check not in out.get(kind, []):
            out.setdefault(kind, []).append(f.check)
    return out


def coverage(
    findings: Iterable[Finding],
    *,
    target: str,
    suite_version: str,
    ran: Iterable[str] = (),
    outcome: str | None = None,
    based_on: list[str] | None = None,
    see_also: list[dict[str, Any]] | None = None,
) -> Coverage:
    """The card for the findings of one table. ``ran``: the checks run over it (the suite's
    when it ran). Without an outcome, the kinds that need one do not apply. A kind the agent's
    own check looked for (``COVERS``) is checked by it, whatever the library ran."""
    findings = list(findings)
    ran_set = set(ran)
    own = _covered_by_agent(findings)
    entries: list[dict[str, Any]] = []
    for kind, (name, checks) in CATALOGUE.items():
        entry: dict[str, Any] = {"kind": kind, "name": name, "checks": []}
        if kind in own:
            entry.update(state="checked", checks=own[kind], reasons=[])
            entries.append(entry)
            continue
        if not checks:
            entry.update(state="unchecked", reasons=["no_check_in_suite"])
            entries.append(entry)
            continue
        if outcome is None and kind in (
            "label_errors",
            "class_imbalance",
            "sorted_by_outcome",
            "leakage",
        ):
            entry.update(state="not_applicable", reasons=["no_outcome"])
            entries.append(entry)
            continue
        states = {c: _check_state(c, findings, ran_set) for c in checks}
        checked = [c for c, (s, _) in states.items() if s == "checked"]
        if checked:
            entry.update(state="checked", checks=checked, reasons=[])
        elif any(s == "not_applicable" for s, _ in states.values()) and all(
            s == "not_applicable" for s, _ in states.values()
        ):
            reasons = sorted({r for _, rs in states.values() for r in rs})
            entry.update(state="not_applicable", reasons=reasons)
        else:
            reasons = sorted({r for _, rs in states.values() for r in rs})
            entry.update(state="unchecked", reasons=reasons)
        entries.append(entry)
    left_out = not_considered(findings)
    for entry in entries:
        if entry["kind"] == "leakage" and left_out:
            entry["not_considered"] = {"n": len(left_out), "columns": left_out}
    return Coverage(
        target=target,
        suite_version=suite_version,
        entries=entries,
        see_also=see_also or [],
        based_on=based_on or [target],
    )


def unchecked(card: Coverage) -> list[dict[str, Any]]:
    return [e for e in card.entries if e["state"] == "unchecked"]
