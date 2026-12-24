"""The finding card and the proposal card the interface draws, built from the objects of the study
record. A field the record cannot fill is ``None`` and ``missing`` says why: nothing is made up.

The outcome's values are never summarised here: a measured impact is taken with the outcome's
column left out, and says only whether the step touches it."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from logos_data.kinds import attention
from logos_data.objects import ColumnMeaning, Finding
from logos_dataset import explain
from logos_dataset.impact import frame_change, summary
from logos_dataset.steps import CATALOGUE, Outcomes, protected_of

#: What each step of the catalogue can get wrong.
RISKS: dict[str, str] = {
    "to_missing": "A value that was real is lost, and the rows empty here may differ from others.",
    "flag_value": "The code may stand for more than one thing, and the flag then mixes them.",
    "map_values": "Two answers that differ may be merged, or a spelling left out of the mapping.",
    "cast": "The new type may hide leading zeros or a precision that carried meaning.",
    "normalize_text": "Spellings that differ on purpose become one.",
    "convert_units": "A wrong factor, or rows already in the new unit, are scaled all the same.",
    "clip": "Real extreme cases are pulled to the bound and the spread looks smaller.",
    "drop_duplicates": "Two real cases that agree on every column are counted once.",
    "fill_mean": "The fill is learnt from every row: it leaks and makes the spread look smaller.",
    "standardize": "Mean and spread are learnt from every row: they leak across any split.",
    "frequency_encode": "Shares are learnt from every row: they leak across any split.",
    "code": "Code written for this table: read it before approving; it may not fit new rows.",
}


def sources_of(columns: Sequence[str], meanings: Sequence[ColumnMeaning]) -> list[dict[str, Any]]:
    """The quoted documents that say what the columns mean."""
    return [
        {"column": m.column, "document": m.document, "quote": m.quote}
        for m in meanings
        if m.column in columns and m.sourced
    ]


def finding_card(f: Finding, meanings: Sequence[ColumnMeaning] = ()) -> dict[str, Any]:
    levels = explain.levels(f, sources_of(f.columns, meanings))
    readings = explain.readings(f)
    missing = {}
    if readings is None:
        missing["readings"] = f"a {f.kind} finding is a measure or a note: nothing to choose"
    return {
        "id": f.id,
        "kind": f.kind,
        "columns": list(f.columns),
        "observed": levels["short"],
        "numbers": {"counts": f.counts, "statistics": f.statistics},
        "readings": readings,
        "status": f.status,
        "attention": attention(f.kind, f.status),
        "status_basis": f.reason or "no document and no person has classified it",
        "explanation": levels,
        "missing": missing,
    }


def measured(
    before: pd.DataFrame, after: pd.DataFrame, columns: Sequence[str], outcome: Outcomes,
    min_cell: int,
) -> dict[str, Any]:  # fmt: skip
    """Rows, cells and the summaries of the touched columns before and after, every column of
    ``outcome`` left out."""
    protected = protected_of(outcome)
    left = before.drop(columns=protected, errors="ignore")
    right = after.drop(columns=protected, errors="ignore")
    change = frame_change(left, right, None)
    change.pop("outcome_touched")
    shown = dict.fromkeys([*columns, *change["columns_added"]])
    for name in protected:
        shown.pop(name, None)
    return {
        **change,
        "distributions": {
            c: {
                "before": summary(left[c], min_cell) if c in left else None,
                "after": summary(right[c], min_cell) if c in right else None,
            }
            for c in shown
            if c in left or c in right
        },
    }


def _same_target(step: Mapping[str, Any], other: Mapping[str, Any]) -> bool:
    answered = set(step.get("findings") or [])
    return bool(
        set(step["columns"]) & set(other["columns"]) or answered & set(other.get("findings") or [])
    )


def proposal_card(
    step: Mapping[str, Any],
    *,
    source: str,
    outcome: Outcomes,
    findings: Sequence[Finding] = (),
    others: Sequence[Mapping[str, Any]] = (),
    forbidden: Sequence[str] = (),
    impact: dict[str, Any] | None = None,
    impact_missing: str | None = None,
) -> dict[str, Any]:
    """``step``: id, kind, columns, params, step_class, state, reason and, when the record has
    them, the findings it answers. ``findings``: those findings. ``others``: the other steps the
    record holds, from which the alternatives on the same columns or findings are taken.
    ``outcome``: the outcome, or every column declared one, the outcome followed first."""
    protected = protected_of(outcome)
    outcome = protected[0] if protected else None
    missing: dict[str, str] = {}
    numbers = {f.id: {"counts": f.counts, "statistics": f.statistics} for f in findings}
    if not numbers:
        missing["numbers"] = "the step names no finding, so the record gives no number for it"
    if impact is None:
        missing["impact"] = impact_missing or "the effect was not measured"
    risk = RISKS.get(step["kind"])
    if risk is None:
        missing["risk"] = f"no known risk is recorded for a {step['kind']} step"
    alternatives = [
        {
            "step": o["id"],
            "kind": o["kind"],
            "columns": list(o["columns"]),
            "params": o["params"],
            "state": o["state"],
            "reason": o.get("reason"),
        }
        for o in others
        if o["id"] != step["id"] and _same_target(step, o)
    ]
    if not alternatives:
        missing["alternatives"] = "no other treatment of these columns is on record"
    effect = None
    if outcome is None:
        missing["question_effect"] = "no outcome is declared, so there is no question to affect"
    else:
        kind = CATALOGUE.get(step["kind"])
        effect = {
            "outcome": outcome,
            "touches_outcome": any(o in step["columns"] for o in protected),
            "rows_removed": None if impact is None else impact["rows_dropped"],
            "forbidden_columns": [c for c in step["columns"] if c in forbidden],
            "learns_from_other_rows": bool(
                (kind and kind.learns) or step.get("locality", {}).get("local") is False
            ),
        }
    return {
        "id": step["id"],
        "source": source,
        "state": step["state"],
        "what": {"kind": step["kind"], "columns": list(step["columns"]), "params": step["params"]},
        "tier": {"layer": 2, "step_class": step["step_class"]},
        "why": {"reason": step["reason"], "numbers": numbers or None},
        "impact": impact,
        "risk": risk,
        "alternatives": alternatives or None,
        "question_effect": effect,
        "missing": missing,
    }
