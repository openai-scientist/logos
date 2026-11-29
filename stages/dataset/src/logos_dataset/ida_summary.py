"""The summary of the data checks that the snapshot publishes: for each check of the screening
whether it found something, found nothing or did not apply, what the profile was computed on, and
the counts of the cleaning.

It is built from what the stage stored (the findings and the skipped checks of the last answered
screening, the published profile and the cleaning recipe); it runs no check. A check that is in the
registry and has neither a finding nor a skipped entry ran and found nothing. Only counts of
findings and of rules leave, no value of a cell. Whether a check reads an outcome is stated per
check, so the summary never says more than the registry does."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from logos_tables.screening.model import Check as ScreeningCheck
from logos_tables.screening.registry import CHECKS

from logos_dataset import screen
from logos_dataset.data.recipe import SUSPICION_KINDS, UNCONFIRMED_RULE
from logos_dataset.workspace import anomalies_of, findings_of, outcome_column

FOUND = "found"
NONE_FOUND = "none_found"
NOT_APPLICABLE = "not_applicable"
LEAKAGE = "leakage"
_KEPT_BOTH_WAYS = (*SUSPICION_KINDS, UNCONFIRMED_RULE)


def _row(
    check: ScreeningCheck, found: int, reasons: list[str], whole: str | None
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "check_id": check.id,
        "category": check.category,
        "reads_outcome": check.reads_outcome,
    }
    if found:
        return {**row, "result": FOUND, "n_findings": found}
    if whole is not None:
        return {**row, "result": NOT_APPLICABLE, "reason": whole}
    if reasons:
        return {**row, "result": NOT_APPLICABLE, "reason": "; ".join(reasons)}
    return {**row, "result": NONE_FOUND}


def _leakage_read(ws: Any) -> list[Any] | None:
    """The leakage flags that ``define_outcome`` computed for the outcome now in force, or None
    when it has not judged them. The screening skips its own leakage check as ``not_read`` while
    no outcome is declared, and that entry is stale once the outcome has read the columns."""
    held = ws.get("leakage") or {}
    if not held.get("judged") or held.get("outcome") != outcome_column(ws):
        return None
    return list(held.get("flags") or [])


def _checks(ws: Any) -> list[dict[str, Any]]:
    skipped = ws.get(screen.SKIPPED_CHECKS)
    if skipped is None:  # no screening has answered: nothing ran, so nothing is said
        return []
    whole = next((s["reason"] for s in skipped if s["check_id"] == screen.WHOLE), None)
    findings = [f for f in findings_of(ws) if str(f["id"]).startswith(screen.PREFIX)]
    rows = []
    for check in CHECKS:
        found = sum(1 for f in findings if f["check_id"] == check.id)
        if check.id == LEAKAGE and not found and (read := _leakage_read(ws)) is not None:
            rows.append(_row(check, len(read), [], None))  # the outcome's own reading stands
            continue
        reasons = list(
            dict.fromkeys(s["reason"] for s in skipped if s["check_id"] == check.id and s["reason"])
        )
        rows.append(_row(check, found, reasons, whole))
    return rows


def _basis(profile: Mapping[str, Any]) -> dict[str, Any]:
    """The rows the profile was computed on and the number of columns it describes, as the profile
    states them; empty while there is no profile."""
    if not profile:
        return {}
    where = profile.get("rows") or {}
    return {
        "part": where.get("part"),
        "rows": where.get("n"),
        "of_all_rows": where.get("of_all_rows"),
        "columns": len(profile.get("columns") or {}),
        **({"reason": where["reason"]} if where.get("reason") else {}),
    }


def _cleaning(ws: Any) -> dict[str, int]:
    return {
        "rules_applied": len((ws.get("cleaning_recipe") or {}).get("steps") or []),
        "kept_both_ways": sum(1 for a in anomalies_of(ws) if a["kind"] in _KEPT_BOTH_WAYS),
        "recorded_as_requirements": len(ws.get("plan_requirements") or []),
    }


def build(ws: Any, profile: Mapping[str, Any]) -> dict[str, Any]:
    """The summary; empty while no screening has answered."""
    checks = _checks(ws)
    if not checks:
        return {}
    return {"checks": checks, "profile_basis": _basis(profile), "cleaning": _cleaning(ws)}
