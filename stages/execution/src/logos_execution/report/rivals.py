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


def finding(entry: Mapping[str, Any]) -> str:
    """What the test of one rival shows, or why it has none. A designed test is the comparison
    design the plan locked for the rival, with what each explanation predicted it would show."""
    test = entry["test"]
    if test == "not_testable":
        kept = " The E-value of the main estimate stands beside it." if entry.get("evalue") else ""
        stage = "hypothesis" if entry.get("by") == "hypothesis" else "design"
        return (
            f"the {stage} stage judged that the table cannot tell it from the hypothesis: "
            f"{entry['reason']}.{kept}"
        )
    if test == "gap":
        return f"not computed: {entry['reason']}."
    if test == "evalue":
        return "no column measures it."
    result = entry.get("result") or {}
    estimate, planned = result.get("estimate"), entry["planned"]
    if estimate is None:
        return f"not computed: {result.get('not_computed')}."
    if estimate.get("metric") != planned.get("metric"):
        return (
            f"not compared: the test gives a {estimate.get('metric')} and the plan a "
            f"{planned.get('metric')}."
        )
    predicts = entry["predicts"]
    return (
        f"the design '{entry['fork']}', locked with the plan to tell it from the hypothesis, gives "
        f"{_with_interval(estimate)}, against {_with_interval(planned)} in the plan: "
        f"{_movement(estimate, planned)}. The hypothesis predicted: {predicts['hypothesis']} The "
        f"rival predicted: {predicts['rival']} "
        + (
            f"Computed once ({entry['computed_once']}); "
            if entry.get("computed_once")
            else f"Second computation: {entry['second_path']}; "
        )
        + "it changes no verdict."
    )
