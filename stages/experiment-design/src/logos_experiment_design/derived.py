"""The exposure a hypothesis is tested through when the agent derives it from columns of the table
(a ratio, a difference, a product, a log or a z-score of them, or a 0/1 split of one column at a
quantile of the exploration rows, ``at_least``).

The agent declares the derived column, its sources and its reason (``derive_variable``). Code
checks it, keeps it in ``state.DERIVED`` and builds the design again with it: the estimand, the
protocol, the diagram and the program name the derived column as the exposure, and the program
holds the transform that makes it. The dictionary of the snapshot has no row for it, so code writes
a minimal one here from its sources: the formula as its meaning, a unit when the sources have them,
the scale of a number."""

from __future__ import annotations

import re
from typing import Any

from logos_contract.artifacts.experiment_design import PAIR_KINDS
from logos_engine.harness import Actor, Workspace

from logos_experiment_design import families
from logos_experiment_design.workspace import hypothesis_of, mapping, put, variables_of

#: The transforms the agent may derive an exposure with; the pairs read two columns, the others one.
KINDS = (*PAIR_KINDS, "log", "zscore", "at_least")
#: The split of one column into the rows at or above a cut and the rows below it: the cut, and the
#: floor under which rows are left out, are quantiles released from the exploration rows and fixed
#: in the plan before the lock, so the confirmation rows never set them.
AT_LEAST = "at_least"
KEY = "derived_choices"
_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_ .=-]*$")


def choices_of(ws: Workspace) -> dict[str, dict[str, Any]]:
    return dict(ws.get(KEY) or {})


def choice_of(ws: Workspace, hid: str) -> dict[str, Any] | None:
    return choices_of(ws).get(hid)


def formula(choice: dict[str, Any]) -> str:
    a, *rest = choice["variables"]
    if choice["kind"] == AT_LEAST:
        made = f"1 if {a} >= {choice['cut']:g} (percentile {choice['at_percent']}), else 0"
        if choice.get("floor") is not None:
            made += (
                f"; rows with {a} below {choice['floor']:g} "
                f"(percentile {choice['floor_percent']}) are left out"
            )
        return made + ", the percentiles of the exploration rows"
    symbol = {"ratio": "/", "difference": "-", "product": "*"}.get(choice["kind"])
    if symbol is None:
        return f"{choice['kind']}({a})"
    return f"{a} {symbol} {rest[0]}"


def transform_of(choice: dict[str, Any]) -> dict[str, Any]:
    """The transform of the program that makes the derived column."""
    made = {"kind": choice["kind"], "variables": list(choice["variables"]), "into": choice["into"]}
    return {**made, "cut": choice["cut"]} if choice["kind"] == AT_LEAST else made


def floor_filter(choice: dict[str, Any] | None) -> dict[str, Any] | None:
    """The population filter that leaves out the rows under the floor of an ``at_least`` column,
    so its 0s are the band between the floor and the cut; None without a floor."""
    if not choice or choice["kind"] != AT_LEAST or choice.get("floor") is None:
        return None
    return {"variable": choice["variables"][0], "min": choice["floor"]}


def _unit(choice: dict[str, Any], known: dict[str, dict[str, Any]]) -> str | None:
    units = [str((known.get(v) or {}).get("unit") or "").strip() for v in choice["variables"]]
    if not all(units):
        return None
    if choice["kind"] == "ratio":
        return f"{units[0]} per {units[1]}"
    if choice["kind"] == "product":
        return f"{units[0]} x {units[1]}"
    if choice["kind"] == "difference":
        return units[0] if units[0] == units[1] else None
    return None


def row_of(choice: dict[str, Any], known: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The dictionary row of a derived column: a number on a scale, with the formula as its
    meaning."""
    return {
        "column": choice["into"],
        "type": "numeric",
        "measure": "scale",
        "unit": _unit(choice, known),
        "meaning": f"{choice['into']} = {formula(choice)}, derived by the agent",
        "role": "exposure",
        "derived": True,
    }


def known_of(ws: Workspace) -> dict[str, dict[str, Any]]:
    """The dictionary of the snapshot with the derived columns beside its own."""
    real = variables_of(ws)
    return {**real, **{c["into"]: row_of(c, real) for c in choices_of(ws).values()}}


def refit(ws: Workspace, hid: str) -> None:
    """The families and effect measures of ``hid`` from the dictionary rows of its ends as they
    stand now: the derived column is a number on a scale, so it takes the families of a scale
    where the raw exposure fit those of groups, and the raw column's rows return when the derived
    column is taken away."""
    hypothesis = hypothesis_of(ws, hid)
    if hypothesis is None:
        return
    ends = view(ws, hypothesis)
    if len(ends["outcome"]) != 1 or len(ends["exposure"]) != 1:
        return
    known = known_of(ws)
    outcome, exposure = known.get(ends["outcome"][0]), known.get(ends["exposure"][0])
    put(
        ws,
        "families",
        {**mapping(ws, "families"), hid: families.fitting(outcome, exposure)},
        Actor.code,
    )
    put(
        ws,
        "measures",
        {**mapping(ws, "measures"), hid: families.measures(outcome, exposure)},
        Actor.code,
    )


def derived_names(ws: Workspace) -> set[str]:
    return {c["into"] for c in choices_of(ws).values()}


def view(ws: Workspace, h: dict[str, Any]) -> dict[str, Any]:
    """The hypothesis with its exposure replaced by the derived column, when the agent derived one
    for it."""
    choice = choice_of(ws, h["id"])
    if choice is None:
        return h
    return {**h, "exposure": [choice["into"]]}


def problems(ws: Workspace, hid: str, kind: str, variables: list[str], into: str) -> list[str]:
    """Why the column cannot be derived for ``hid``; empty when it can."""
    hypothesis = hypothesis_of(ws, hid)
    known = variables_of(ws)
    found: list[str] = []
    if hypothesis is None:
        return [f"{hid} is not a hypothesis of the plan"]
    if kind not in KINDS:
        return [f"kind is one of {', '.join(KINDS)}, not {kind!r}"]
    wanted = 2 if kind in PAIR_KINDS else 1
    if len(variables) != wanted:
        found.append(f"a {kind} reads {wanted} column(s), not {len(variables)}")
    for name in variables:
        row = known.get(name)
        if row is None:
            found.append(f"{name} is not a column of the table")
        elif row.get("type") != "numeric":
            found.append(f"{name} is of type {row.get('type')}; a derived column reads numbers")
    exposure = hypothesis.get("exposure") or []
    # one exposure column, or the parts of the derived column named as the exposure (a rate the
    # hypothesis stated as its two columns): the derived column replaces every one of them
    if not exposure or not set(exposure) <= set(variables):
        found.append(
            f"{hid} names {', '.join(exposure)} as its exposure; the derived column is built "
            "from it, so name every exposure column among the variables"
        )
    if not into.strip() or not _NAME.match(into.strip()):
        found.append("into is a new column name of letters, digits, underscore or space")
    elif into in known:
        found.append(f"{into} is already a column of the table; choose a new name")
    elif any(c["into"] == into and h != hid for h, c in choices_of(ws).items()):
        found.append(f"{into} is already derived for another hypothesis; choose a new name")
    return found
