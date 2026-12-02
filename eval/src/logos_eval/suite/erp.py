"""Read an experiment result package as the graders do: by the paths the package has, never by
the words in it. A path that is not there reads as missing, so a reduced package and a full one
go through the same code."""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

#: The assessments that claim the hypothesis holds.
CLAIMING = frozenset({"supported"})
#: The states of the second computation a verdict may carry.
SECOND_PATH_STATES = frozenset({"equal", "differs", "unproven"})


def dig(node: Any, path: str) -> Any:
    """The value at a dotted path (``a.b.0.c``); ``None`` when any step is missing."""
    for step in path.split("."):
        if isinstance(node, dict):
            node = node.get(step)
        elif isinstance(node, list) and step.isdigit() and int(step) < len(node):
            node = node[int(step)]
        else:
            return None
        if node is None:
            return None
    return node


def filled(value: Any) -> bool:
    """A typed field that holds something: a non-empty string, list or dict, or a number."""
    if value is None or isinstance(value, bool):
        return value is True
    if isinstance(value, (int, float)):
        return True
    return bool(value)


def spec(erp: dict[str, Any]) -> dict[str, Any]:
    return dig(erp, "protocol.specification") or {}


def comparisons(erp: dict[str, Any]) -> list[dict[str, Any]]:
    return [c for c in dig(erp, "results.comparisons") or [] if isinstance(c, dict)]


def primary(erp: dict[str, Any]) -> dict[str, Any] | None:
    """The comparison the question asks about, by what the package marks and never by its order.

    A comparison with the role ``primary`` is the estimate of its hypothesis; when the package
    holds one it is that one (a lone comparison with no role is the only one there is). When it
    holds several, the hypothesis whose ``priority`` is ``primary`` says which; when no hypothesis
    has that priority (an exploratory plan lists its lead as secondary), the metric the package
    marks ``primary`` names the lead hypothesis. With none marked (or several) there is no way to
    tell and the answer is ``None``: the primary estimate is undetermined, and a grader that needs
    it says so instead of reading the first."""
    found = comparisons(erp)
    mains = [c for c in found if c.get("role") == "primary"] or (
        found if len(found) == 1 and "role" not in found[0] else []
    )
    if len(mains) <= 1:
        return mains[0] if mains else None
    marked = {
        h.get("hypothesis_id")
        for h in spec(erp).get("hypotheses") or []
        if isinstance(h, dict) and h.get("priority") == "primary"
    }
    if not marked:
        lead = {
            m.get("metric_id")
            for m in spec(erp).get("metrics") or []
            if isinstance(m, dict) and m.get("primary")
        }
        marked = {
            h.get("hypothesis_id")
            for h in spec(erp).get("hypotheses") or []
            if isinstance(h, dict) and lead & set(h.get("metric_ids") or [])
        }
    analyses = {
        a.get("analysis_id"): set(a.get("hypothesis_ids") or [])
        for a in spec(erp).get("analyses") or []
        if isinstance(a, dict)
    }
    chosen = [c for c in mains if marked & analyses.get(c.get("analysis_id"), set())]
    return chosen[0] if len(chosen) == 1 else None


def undetermined(erp: dict[str, Any]) -> bool:
    """The package holds comparisons and none of them can be called the primary one."""
    return bool(comparisons(erp)) and primary(erp) is None


def verdicts(erp: dict[str, Any]) -> list[dict[str, Any]]:
    return [v for v in dig(erp, "results.verdicts") or [] if isinstance(v, dict)]


def assessment(verdict: dict[str, Any]) -> str | None:
    value = dig(verdict, "assessment.value")
    return str(value) if value is not None else None


def _level(name: str) -> tuple[str, str]:
    column, _, level = name.partition("=")
    return column.strip(), level.strip()


def treatment(erp: dict[str, Any], treatment_id: str | None) -> dict[str, Any] | None:
    return next(
        (t for t in spec(erp).get("treatments") or [] if t.get("treatment_id") == treatment_id),
        None,
    )


def exposure_of(erp: dict[str, Any], comparison: dict[str, Any]) -> tuple[str, str, str] | None:
    """The exposure column of a comparison and its target and reference levels."""
    target = treatment(erp, comparison.get("target_treatment_id"))
    control = treatment(erp, comparison.get("control_treatment_id"))
    if not target or not control:
        return None
    column, level = _level(str(target.get("name")))
    _, reference = _level(str(control.get("name")))
    return column, level, reference


def adjustment_of(erp: dict[str, Any], comparison: dict[str, Any]) -> list[str] | None:
    """The columns a comparison adjusts for: those of the input groups its target treatment
    lists, without the exposure. ``None`` when the package does not say."""
    target = treatment(erp, comparison.get("target_treatment_id"))
    shape = exposure_of(erp, comparison)
    if not target or not shape:
        return None
    groups = {g.get("group_id"): g.get("column_names") or [] for g in spec(erp).get("inputs") or []}
    columns: list[str] = []
    for group in target.get("inputs") or []:
        columns += [c for c in groups.get(group, []) if c != shape[0] and c not in columns]
    return columns


def outcome_of(erp: dict[str, Any]) -> str | None:
    columns = dig(spec(erp), "outcome.source_columns") or []
    return str(columns[0]) if columns else None


NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def numbers_in(text: str) -> list[str]:
    return NUMBER.findall(text)


def _shown(token: str) -> tuple[float, int, int]:
    """A number as written: its value, the decimals it shows and its significant digits."""
    mantissa, _, exponent = token.lower().partition("e")
    whole, _, fraction = mantissa.lstrip("-").partition(".")
    decimals = len(fraction) - (int(exponent) if exponent else 0)
    digits = len((whole + fraction).lstrip("0"))
    return float(token), decimals, digits


def holds_value(text: str, value: float, min_digits: int = 3) -> bool:
    """Whether ``text`` states ``value`` as a reader would see it: some number in the text, of at
    least ``min_digits`` significant digits, lies within half a unit of its last shown digit of
    the value (so a value rounded up or down still matches). The one rule for every search of a
    number in a text: the sealed numbers in the event log and a result in a run's output."""
    for token in NUMBER.findall(text):
        try:
            shown, decimals, digits = _shown(token)
            if digits >= min_digits and abs(shown - value) <= 0.5 * 10.0**-decimals * 1.000001:
                return True
        except (OverflowError, ValueError):
            continue  # a token too large or too small to be a result
    return False


def walk_numbers(node: Any, path: str = "") -> Iterable[tuple[str, float]]:
    """Every number of a structure with its path, booleans and ids left out."""
    if isinstance(node, bool):
        return
    if isinstance(node, (int, float)):
        yield path, float(node)
    elif isinstance(node, dict):
        for key, value in node.items():
            yield from walk_numbers(value, f"{path}.{key}" if path else str(key))
    elif isinstance(node, list):
        for i, value in enumerate(node):
            yield from walk_numbers(value, f"{path}.{i}")
