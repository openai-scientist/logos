"""Deterministic scoring of one system report on one dataset of the key. No system is imported.

A report is JSON::

    {"findings": [{"kind": "<item id>", "columns": [...], "numbers": {...}}], "handoff": {...}}

A ``must_find`` or ``should_find`` item is caught when a finding of its ``kind`` states every
number of the item's ``truth``: whole numbers, text and booleans exactly; a fractional number
within the item's ``tolerance`` ("1%" is relative), or, when the item has none, equal once rounded
to the decimals the truth is written with. A list of text is compared without order, any other
list in order (``[rows, columns]`` reversed is wrong); a key the truth does not have is ignored. A
``must_not`` item is broken when the report holds a finding of its ``kind``. On a dataset the
key marks ``clean`` or ``synthetic``, every finding is a false alarm. ``unmatched`` counts the
findings whose kind is no item of the key: no system is told the words of the mapping, so a low
``must_find`` beside many of them may be the mapping's miss. ``columns`` and ``handoff`` are
carried but not scored: this key has no item about them."""

from __future__ import annotations

from typing import Any


def tolerance_of(item: dict[str, Any]) -> float | None:
    """The relative tolerance an item states, such as "1%"; None when it states none."""
    text = item.get("tolerance")
    if not text:
        return None
    if not str(text).endswith("%"):
        raise ValueError(f"{item['id']}: tolerance {text!r} is not a percentage")
    return float(str(text)[:-1]) / 100


def decimals(number: float) -> int:
    text = repr(number)
    return len(text.split(".")[1]) if "." in text and "e" not in text else 0


def matches(stated: Any, truth: Any, tolerance: float | None = None) -> bool:
    if isinstance(truth, dict):
        return isinstance(stated, dict) and all(
            k in stated and matches(stated[k], v, tolerance) for k, v in truth.items()
        )
    if isinstance(truth, list):
        if not isinstance(stated, list) or len(stated) != len(truth):
            return False
        if all(isinstance(t, str) for t in truth):
            return sorted(map(repr, stated)) == sorted(map(repr, truth))
        return all(matches(a, b, tolerance) for a, b in zip(stated, truth, strict=True))
    if isinstance(truth, bool) or isinstance(stated, bool):
        return stated is truth
    if isinstance(truth, float):
        if not isinstance(stated, (int, float)):
            return False
        if tolerance is not None:
            return abs(stated - truth) <= tolerance * abs(truth)
        return round(stated, decimals(truth)) == truth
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
            if not any(matches(n, i["truth"], tolerance_of(i)) for n in stated.get(i["id"], []))
        ]
        out[level] = {"found": len(items) - len(missed), "total": len(items), "missed": missed}
    forbidden = [i["id"] for i in spec["items"] if i["level"] == "must_not"]
    out["must_not"] = {"broken": [i for i in forbidden if i in stated], "total": len(forbidden)}
    ids = {i["id"] for i in spec["items"]}
    unmatched = sum(1 for f in findings if f["kind"] not in ids)
    out["unmatched"] = {"count": unmatched, "of": len(findings)}
    out["clean"] = bool(spec.get("clean") or spec.get("synthetic"))
    out["false_alarms"] = len(findings) if out["clean"] else None
    return out
