"""Deterministic scoring of one system report on one dataset of the key. No system is imported.

A report is JSON::

    {"findings": [{"kind": "<item id>", "columns": [...], "numbers": {...}}], "handoff": {...}}

A ``must_find`` or ``should_find`` item is caught when a finding of its ``kind`` states every
number of the item's ``truth``: whole numbers, text and booleans exactly, fractional numbers
within 1%. A list is compared without order; a key the truth does not have is ignored. A
``must_not`` item is broken when the report holds a finding of its ``kind``. On a dataset the
key marks ``clean`` or ``synthetic``, every finding is a false alarm. ``columns`` and
``handoff`` are carried but not scored: this key has no item about them."""

from __future__ import annotations

from typing import Any

RATIO_TOLERANCE = 0.01


def matches(stated: Any, truth: Any) -> bool:
    if isinstance(truth, dict):
        return isinstance(stated, dict) and all(
            k in stated and matches(stated[k], v) for k, v in truth.items()
        )
    if isinstance(truth, list):
        if not isinstance(stated, list) or len(stated) != len(truth):
            return False
        return all(map(matches, sorted(stated, key=repr), sorted(truth, key=repr)))
    if isinstance(truth, bool) or isinstance(stated, bool):
        return stated is truth
    if isinstance(truth, float):
        return isinstance(stated, (int, float)) and abs(stated - truth) <= (
            RATIO_TOLERANCE * abs(truth)
        )
    return stated == truth


def score(spec: dict[str, Any], report: dict[str, Any]) -> dict[str, Any]:
    """Counts over counts for one dataset of the key, with the ids behind them."""
    findings = report.get("findings", [])
    stated: dict[str, list[Any]] = {}
    for finding in findings:
        stated.setdefault(finding["kind"], []).append(finding.get("numbers", {}))
    out: dict[str, Any] = {}
    for level in ("must_find", "should_find"):
        items = [i for i in spec["items"] if i["level"] == level]
        missed = [
            i["id"]
            for i in items
            if not any(matches(n, i["truth"]) for n in stated.get(i["id"], []))
        ]
        out[level] = {"found": len(items) - len(missed), "total": len(items), "missed": missed}
    forbidden = [i["id"] for i in spec["items"] if i["level"] == "must_not"]
    out["must_not"] = {"broken": [i for i in forbidden if i in stated], "total": len(forbidden)}
    clean = spec.get("clean") or spec.get("synthetic")
    out["false_alarms"] = len(findings) if clean else None
    return out
