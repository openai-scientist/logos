"""How the rival explanations of a claim read, in plain words: the name of a rival, why the design
leaves it open, and what its test after the unseal shows (``rivals.py``). Every number is a number
of an entry that code computed; the kind of a rival changes only the words."""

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
_ON_THE_WAY = ("mediator", "direct_effect")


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


def evalue_words(evalue: Mapping[str, Any] | None) -> str | None:
    """What the E-value of a main result says about a cause no column measures, or None when the
    result has no E-value."""
    if not evalue or "gap" in evalue:
        return None
    return (
        "to explain the estimate away, such a cause would need a risk ratio of at least "
        f"{_num(evalue['point'])} with both the exposure and the outcome, and "
        f"{_num(evalue['interval'])} to bring the interval to no effect (contrast: "
        f"{evalue.get('contrast')})"
    )


def open_words(rival: Mapping[str, Any], evalue: Mapping[str, Any] | None) -> str:
    """One open rival for the assessment of a claim: its name and, for a cause no column
    measures, what the E-value says."""
    found = name_of(rival)
    unmeasured = rival.get("kind") == "confounder" and not rival.get("columns")
    if unmeasured and (said := evalue_words(evalue)):
        return f"{found}: {said}"
    return found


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


def _reading(kind: str, test: str, columns: str) -> str:
    if kind in _ON_THE_WAY and test == "with":
        return (
            f"This is the part of the association that does not run through {columns}. Holding "
            "a step on the way fixed can also open a path through a cause it shares with the "
            "outcome, so this describes the split and does not prove it."
        )
    if kind in _ON_THE_WAY:
        return (
            f"The plan holds {columns} fixed, so its estimate already leaves out what runs "
            "through it."
        )
    if test == "with":
        return f"If {columns} is a cause of both, this is the estimate left once it is held fixed."
    return f"The difference is what adjusting for {columns} removed from the estimate."


def finding(entry: Mapping[str, Any]) -> str:
    """What the test of one rival shows, labelled post hoc, or why it has none."""
    test = entry["test"]
    if test == "not_testable":
        return f"not testable on these rows: {entry['reason']}."
    if test == "gap":
        return f"not computed: {entry['reason']}."
    if test == "evalue":
        return f"no column measures it; {evalue_words(entry['evalue'])}."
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
        f"{_reading(str(entry['rival'].get('kind')), test, columns)} Post hoc and computed "
        f"once ({entry['computed_once']}); it changes no verdict."
    )


def rival_lines(entries: list[Mapping[str, Any]], hid: str) -> list[str]:
    """One line for each rival of ``hid``: its name and what its test shows."""
    return [
        f"- Rival: {name_of(e['rival'])}. Test: {finding(e)}"
        for e in entries
        if e.get("hypothesis_id") == hid
    ]
