"""The checks of a robustness entry: the forks code and the agent add, and the negative control."""

from __future__ import annotations

import json
from typing import Any

from logos_engine.harness import Workspace

from logos_experiment_design import adjustment, covariates, programs
from logos_experiment_design.adjustment import (
    MINIMAL_SET,
    NO_ADJUSTMENT,
    PRE_EXPOSURE,
    TRIM_EXPOSURE,
    WIDE_ADJUSTMENT,
)
from logos_experiment_design.timing import TIMING_FORK
from logos_experiment_design.workspace import (
    dated_before,
    hypotheses_of,
    hypothesis_of,
    limits_of,
    mapping,
    timeline_of,
    variables_of,
)


def _plain(program: dict[str, Any]) -> dict[str, Any]:
    """The program without the fields that name it, and with the lists whose order changes no
    number (the covariates, the row filters and the levels each keeps) in one order, so two
    programs that compute the same compare equal."""
    plain = {k: v for k, v in program.items() if k not in ("experiment_id", "plan_section", "role")}
    if "covariates" in plain:
        plain["covariates"] = sorted(plain["covariates"] or [])
    if "population" in plain:
        kept = [
            {**f, "levels": sorted(f["levels"])} if f.get("levels") else f
            for f in plain["population"] or []
        ]
        plain["population"] = sorted(kept, key=lambda f: json.dumps(f, sort_keys=True, default=str))
    return plain


def _exposure_levels(program: dict[str, Any]) -> set[str] | None:
    """The exposure levels the population filters of ``program`` keep; None when no filter on the
    exposure names levels (every level is kept)."""
    exposure = (program.get("exposure") or [None])[0]
    kept = [f for f in program.get("population") or [] if f["variable"] == exposure and f["levels"]]
    if not kept:
        return None
    return set.intersection(*({str(x).strip() for x in f["levels"]} for f in kept))


def _widened(hid: str, name: str, main: dict[str, Any], fork: dict[str, Any]) -> list[str]:
    """Every fork is compiled on the main program's population (with a split the twin holds only
    those rows), so a fork may not keep an exposure level the main program's filter drops."""
    allowed, kept = _exposure_levels(main), _exposure_levels(fork)
    if allowed is None or (kept is not None and kept <= allowed):
        return []
    extra = "every level" if kept is None else ", ".join(sorted(kept - allowed))
    return [
        f"{hid}: fork {name} keeps {extra} of the exposure, which the main program's population "
        "filter drops; every fork is compiled on the main program's population, so a fork "
        "cannot widen it"
    ]


def control_problem(ws: Workspace, hid: str, variable: str) -> str | None:
    """Why ``variable`` may not be the negative control of ``hid``; None when it qualifies. The
    rules read code facts only: the dictionary, the near-copy findings of the snapshot, the
    adjustment set and the exposure screen of the default covariates (the exposure against each
    column, never an outcome)."""
    known = variables_of(ws)
    hypothesis = hypothesis_of(ws, hid)
    if variable not in known or hypothesis is None:
        return f"{variable} is not a dictionary column"
    row = known[variable]
    program = mapping(ws, "programs").get(hid) or {}
    outcomes = programs.outcome_names(ws, program)
    record = covariates.record_of(ws, hid)
    tested = {**(record.get("tested") or {}), **(record.get("not_before_tested") or {})}
    adjusted = {
        *(program.get("covariates") or []),
        *((mapping(ws, "dags").get(hid) or {}).get("adjustment_set") or []),
    }
    if row.get("role") == "key":
        return f"{variable} is a key"
    if variable in outcomes:
        return f"{variable} is an outcome of a hypothesis"
    if variable in adjustment.near_copies_of(ws, outcomes):
        return f"{variable} is a near copy of an outcome"
    if variable in hypothesis["exposure"] or variable in (program.get("exposure") or []):
        return f"{variable} is the exposure"
    if variable in adjusted:
        return f"{variable} is in the adjustment set"
    related = tested.get(variable, 1.0) < limits_of(ws).covariate_alpha
    if dated_before(timeline_of(ws), variable, hypothesis["exposure"]) and related:
        return f"{variable} is a known cause of the exposure: it is dated before and related to it"
    if variable not in tested:
        why = next(
            (i["why"] for i in record.get("left_out") or [] if i["column"] == variable),
            "the exposure screen has no result for it",
        )
        return f"{variable} cannot be checked against the exposure: {why}"
    return None


def fork_problems(ws: Workspace, hid: str, forks: list[dict[str, Any]]) -> list[str]:
    """What is wrong with the forks of ``hid`` (each ``{name, program}``): their names, a fork
    that changes nothing, a program the registry refuses and a fork that widens the population."""
    found: list[str] = []
    names = [f["name"] for f in forks]
    if len(set(names)) != len(names):
        found.append(f"{hid}: robustness fork names must be distinct")
    reserved_names = {NO_ADJUSTMENT, WIDE_ADJUSTMENT, PRE_EXPOSURE, MINIMAL_SET, TRIM_EXPOSURE}
    if reserved := sorted(set(names) & reserved_names):
        found.append(
            f"{hid}: code adds the forks named {reserved}; a fork of yours may not take such a "
            "name, because it would remove a comparison from the verdict. Use another name"
        )
    if prefixed := [n for n in names if n.startswith(TIMING_FORK)]:
        found.append(
            f"{hid}: a fork name may not start with {TIMING_FORK!r} ({', '.join(prefixed)}); code "
            "adds forks with that prefix. Use another name"
        )
    main = mapping(ws, "programs").get(hid)
    for fork in forks:
        if main is not None and _plain(fork["program"]) == _plain(main):
            found.append(f"{hid}: fork {fork['name']} changes nothing against the main program")
        found += [f"fork {fork['name']}: {p}" for p in programs.problems(ws, hid, fork["program"])]
        if main is not None:
            found += _widened(hid, fork["name"], main, fork["program"])
    return found


def control_problems(ws: Workspace, hid: str, control: dict[str, Any]) -> list[str]:
    """What is wrong with the negative control of ``hid``: a column that cannot be one, or no
    reason for it, or for having none."""
    found: list[str] = []
    outcomes = {o for h in hypotheses_of(ws) for o in h["outcome"]}
    if "variable" in control:
        variable = control["variable"]
        if variable in outcomes:
            found.append(f"{hid}: negative control {variable} is an outcome of a hypothesis")
        elif problem := control_problem(ws, hid, variable):
            found.append(f"{hid}: negative control {problem}")
        if not str(control.get("reason") or "").strip():
            found.append(f"{hid}: the negative control needs a reason")
    elif not str(control.get("none_reason") or "").strip():
        found.append(f"{hid}: name a negative control or give a none_reason")
    return found
