"""The coverage card: for each kind of error of the catalogue, whether it was checked (by which
checks), does not apply to this table (why), or was not checked. What no check covers is listed
as not checked, never left out, so a gap shows on the card instead of passing in silence.

A check that ran and found nothing leaves no finding: the suite says which checks it ran. A check
skipped as a whole (a finding ``skipped`` with no column) does not apply when its reason says the
table has nothing for it to read, and is not checked when it failed or waits for the seal."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Literal

from logos_data.findings import CHECKS, ON_REQUEST, SKIPPED
from logos_data.objects import Coverage, Finding

State = Literal["checked", "not_applicable", "unchecked"]

#: Each kind of error: its Vietnamese name and the checks that look for it.
CATALOGUE: dict[str, tuple[str, tuple[str, ...]]] = {
    "missing": ("Thiếu", ("co_missing", "little_mcar")),
    "disguised_missing": ("Mã thiếu trá hình", ("missing_words", "end_codes")),
    "duplicates": ("Trùng", ("exact_duplicates",)),
    "repeated_units": (
        "Định danh lặp",
        ("key_candidates", "unit_candidates", "repeated_configuration"),
    ),
    "outliers": ("Ngoại lai", ("extreme_values", "mcd", "isolation_forest")),
    "unit_errors": ("Sai đơn vị", ()),
    "label_errors": ("Nhãn sai", ("label_issues",)),
    "careless_responding": ("Cẩu thả trong khảo sát", ("careless",)),
    "leakage": ("Rò rỉ", ("leakage",)),
    "temporal_drift": ("Trôi theo thời gian", ("drift", "change_points")),
    "sorted_by_outcome": ("File sắp theo outcome", ("sorted_by_outcome",)),
    "inconsistency": ("Mâu thuẫn giữa các cột", ("cross_rules",)),
    "mixed_types": ("Kiểu lẫn lộn trong một cột", ("mixed_types",)),
    "structured_text": ("Structured text", ("structured_text",)),
    "rounding": ("Ưa số tròn, sàn và trần", ("rounding", "floor_ceiling")),
    "zero_inflation": ("Số 0 mang nghĩa", ("zero_inflation",)),
    "sparse_levels": ("Mức hiếm", ("sparse_levels", "rare_event")),
    "collinearity": ("Cột trùng hoặc tổ hợp tuyến tính", ("linear_combination",)),
    "clustering": ("Cấu trúc nhóm", ("cluster_icc",)),
    "class_imbalance": ("Mất cân bằng lớp", ("outcome_profile",)),
}

#: Reasons of a whole-check skip that say the table holds nothing for the check to read.
NOT_APPLICABLE_REASONS = (
    "no_outcome",
    "numeric_outcome",
    "no_item_block",
    "too_few_columns",
    "too_few_rows",
    "no_noise",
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


def suite_checks() -> set[str]:
    return {c for c in CHECKS if c not in ON_REQUEST}


def coverage(
    findings: Iterable[Finding],
    *,
    target: str,
    suite_version: str,
    ran: Iterable[str] = (),
    outcome: str | None = None,
    based_on: list[str] | None = None,
) -> Coverage:
    """The card for the findings of one table. ``ran``: the checks run over it (the suite's
    when it ran). Without an outcome, the kinds that need one do not apply."""
    findings = list(findings)
    ran_set = set(ran)
    entries: list[dict[str, Any]] = []
    for kind, (name, checks) in CATALOGUE.items():
        entry: dict[str, Any] = {"kind": kind, "name": name, "checks": []}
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
        target=target, suite_version=suite_version, entries=entries, based_on=based_on or [target]
    )


def unchecked(card: Coverage) -> list[dict[str, Any]]:
    return [e for e in card.entries if e["state"] == "unchecked"]
