"""How the rival explanations of a claim read, in plain words: the name of a rival and what its
test after the unseal shows (``rivals.py``). Every number is a number of an entry that code
computed; what it means for the claim is the agent's reading."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from logos_analysis.registry.core import CI_LEVEL

_KIND_WORDS = {
    "confounder": "a common cause",
    "mediator": "a step on the way",
    "direct_effect": "a direct effect of another column",
    "reverse_order": "the reverse order",
    "selection": "selection",
    "measurement_error": "measurement error",
}


def _num(value: float) -> str:
    return f"{value:.3g}"


def _with_interval(estimate: Mapping[str, Any]) -> str:
    return (
        f"{_num(estimate['value'])} ({CI_LEVEL:.0%} interval {_num(estimate['ci_low'])} to "
        f"{_num(estimate['ci_high'])})"
    )


def name_of(rival: Mapping[str, Any]) -> str:
    """The statement of the rival with its kind in plain words."""
    kind = str(rival.get("kind") or "")
    statement = str(rival.get("statement") or "").strip().rstrip(".")
    return f"{statement} ({_KIND_WORDS.get(kind, kind.replace('_', ' '))})"


def _movement(estimate: Mapping[str, Any], planned: Mapping[str, Any]) -> str:
    parts = []
    if planned["value"] != 0:
        share = (estimate["value"] - planned["value"]) / abs(planned["value"])
        parts.append(f"a change of {share:+.1%} of the planned estimate")
    if estimate["value"] * planned["value"] < 0:
        parts.append("the sign turns")
    excludes = not estimate["ci_low"] <= 0 <= estimate["ci_high"]
    parts.append("its interval excludes zero" if excludes else "its interval includes zero")
    return ", ".join(parts)


def _reading(kind: str) -> str:
    """The kind of the rival, as a fixed label; what the estimate means is the agent's reading."""
    return f"Kind of rival: {_KIND_WORDS.get(kind, kind.replace('_', ' '))}."


def finding(entry: Mapping[str, Any]) -> str:
    """What the test of one rival shows, labelled post hoc, or why it has none."""
    test = entry["test"]
    if test == "not_testable":
        return f"not testable on these rows: {entry['reason']}."
    if test == "gap":
        return f"not computed: {entry['reason']}."
    if test == "evalue":
        return "no column measures it."
    result = entry.get("result") or {}
    estimate, planned = result.get("estimate"), entry["planned"]
    if estimate is None:
        return f"not computed: {result.get('not_computed')}."
    columns = ", ".join(entry["rival"].get("columns") or [])
    if estimate.get("metric") != planned.get("metric"):
        return (
            f"not compared: the test gives a {estimate.get('metric')} and the plan a "
            f"{planned.get('metric')}."
        )
    head = (
        f"with {columns} added to the adjustment the estimate is {_with_interval(estimate)}"
        if test == "with"
        else f"without adjusting for {columns} the estimate is {_with_interval(estimate)}"
    )
    return (
        f"{head}, against {_with_interval(planned)} in the plan: {_movement(estimate, planned)}. "
        f"{_reading(str(entry['rival'].get('kind')))} Post hoc and computed "
        f"once ({entry['computed_once']}); it changes no verdict."
    )
