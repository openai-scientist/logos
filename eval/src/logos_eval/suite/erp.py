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
    """The comparison the question asks about: the one with the role ``primary``, else the first."""
    found = comparisons(erp)
    for c in found:
        if c.get("role") == "primary":
            return c
    return found[0] if found else None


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
