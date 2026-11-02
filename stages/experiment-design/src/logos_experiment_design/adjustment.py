"""The two comparison forks that code adds to every hypothesis whose family adjusts for covariates.

A model's choice of adjustment varies from run to run, and a result that depends on it must say
so. ``no_adjustment`` takes every covariate out of the main program; ``wide_adjustment`` adds every
column of the dictionary that may adjust. They show how the estimate moves under other
adjustment sets and are never the verdict: a wide set is only a comparison and may hold a mediator
or a collider. The agent writes neither, and its own forks stay."""

from __future__ import annotations

from typing import Any

from logos_contract.artifacts import IndexedExperiment
from logos_engine.harness import Workspace

from logos_experiment_design import programs
from logos_experiment_design.families import ADJUSTING
from logos_experiment_design.workspace import mapping, variables_of

NO_ADJUSTMENT = "no_adjustment"
WIDE_ADJUSTMENT = "wide_adjustment"
#: The key every comparison fork carries in the plan.
COMPARISON = "comparison"
COMPARISON_KIND = "adjustment_set"
SENTENCE = (
    "Code adds two comparison forks to every hypothesis whose family adjusts for covariates: "
    "no_adjustment takes every covariate out, and wide_adjustment adds every column of the "
    "dictionary that may adjust, except a near copy of an outcome. They show how the estimate "
    "moves under other adjustment sets and are never the verdict; a wide set is only a comparison "
    "and may hold a mediator or a collider."
)


def near_copies_of(ws: Workspace, outcomes: set[str]) -> set[str]:
    """The columns that the anomalies of the snapshot's profile (kind ``near_copy``) pair with one
    of ``outcomes``: a column that moves almost together with an outcome."""
    found: set[str] = set()
    profile = (ws.get("snapshot") or {}).get("profile") or {}
    for anomaly in profile.get("anomalies") or []:
        pair = set(anomaly.get("columns") or []) if anomaly.get("kind") == "near_copy" else set()
        if pair & outcomes:
            found |= pair - outcomes
    return found


def wide_set(ws: Workspace, program: dict[str, Any]) -> list[str]:
    """The covariates of ``program``, then every other dictionary column that may adjust: not the
    exposure, an outcome of the plan or a source of its score, a near copy of one of them (a wide
    set that holds the outcome's copy measures nothing), a row identifier, a date, a column
    measured after the outcome, or a column a population filter holds at one value. The
    dictionary holds no count of levels or of non-missing rows, so no column is left out for
    either."""
    own = list(program.get("covariates") or [])
    outcomes = programs.outcome_names(ws, program)
    held = programs.fixed_variables(program)
    copies = near_copies_of(ws, outcomes)
    others = [
        name
        for name, row in variables_of(ws).items()
        if name not in own
        and name not in outcomes
        and name not in (program.get("exposure") or [])
        and name not in held
        and name not in copies
        and row.get("role") != "key"
        and row.get("type") != "date"
        and row.get("time_axis") != "after"
    ]
    return [*own, *others]


def comparison_forks(ws: Workspace, hid: str) -> list[dict[str, Any]]:
    """The comparison forks of ``hid`` as plan entries (name, change, program, comparison); none
    before the agent has written the robustness entry, when the program is missing or when its
    family ignores covariates. A set equal to the main
    program's is left out, and so is a fork named like one the agent wrote."""
    program = mapping(ws, "programs").get(hid)
    entry = mapping(ws, "robustness").get(hid)
    if (
        program is None
        or entry is None
        or program.get("family") not in {f.value for f in ADJUSTING}
    ):
        return []
    taken = {f["name"] for f in entry.get("forks") or []}
    main = list(program.get("covariates") or [])
    wanted = {NO_ADJUSTMENT: [], WIDE_ADJUSTMENT: wide_set(ws, program)}
    changes = {
        NO_ADJUSTMENT: "Comparison added by code: every covariate taken out.",
        WIDE_ADJUSTMENT: (
            "Comparison added by code: every dictionary column that may adjust is a covariate; "
            "a wide set may hold a mediator or a collider."
        ),
    }
    found: list[dict[str, Any]] = []
    seen = [main]
    for name, covariates in wanted.items():
        if name in taken or any(sorted(covariates) == sorted(other) for other in seen):
            continue
        seen.append(covariates)
        row = {
            **program,
            "experiment_id": f"{hid}-fork-{name}",
            "plan_section": f"Hypothesis {hid} robustness",
            "role": "exploratory",
            "covariates": covariates,
        }
        fork = programs.with_rule(row, mapping(ws, "decision_rules").get(hid))
        found.append(
            {
                "name": name,
                "change": changes[name],
                "program": IndexedExperiment.model_validate(fork),
                COMPARISON: COMPARISON_KIND,
            }
        )
    return found
