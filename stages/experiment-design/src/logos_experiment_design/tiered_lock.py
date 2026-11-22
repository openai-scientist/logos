"""The plan locks in two tiers before the outcome is read against anything but the exposure.

Tier 1 locks the covariate set of each program. Only after it may the plan read the outcome with
the covariates while the exposure is scrambled (the rehearsal on the twin, or an ask with
``scramble_exposure``). Tier 2 picks the model form of a program from the fixed menu of families
that estimate the same metric, using that rehearsal. A choice of tier 2 before tier 1 is refused,
and a covariate set that changes after tier 1 is a problem of the plan."""

from __future__ import annotations

from typing import Any

from logos_analysis import twin
from logos_analysis.program import outcome_sources
from logos_engine.harness import Actor, Workspace

from logos_experiment_design import programs, releases
from logos_experiment_design.science import rehearsal as science
from logos_experiment_design.science.diagnosis import DiagnosisError
from logos_experiment_design.workspace import (
    digest,
    hypotheses_of,
    hypothesis_of,
    limits_of,
    mapping,
    put,
)

COVARIATE_LOCK = "covariate_lock"
REHEARSALS = "rehearsals"
TIER_ONE_FIRST = (
    "lock the covariate set first (tier 1): the model form is chosen only after it, so that the "
    "outcome is never read against covariates that can still change"
)


def covariates_of(ws: Workspace, hid: str) -> list[str]:
    """The covariates of the program of ``hid``, sorted."""
    program = mapping(ws, "programs").get(hid) or {}
    return sorted(program.get("covariates") or [])


def lock_covariates(ws: Workspace) -> dict[str, list[str]] | str:
    """Tier 1: record the covariate set of each hypothesis that has a program. The reason it cannot
    be done, when a hypothesis of the plan has no program yet."""
    ids = [h["id"] for h in hypotheses_of(ws)]
    if not ids:
        return "the plan has no hypothesis"
    if unset := [hid for hid in ids if hid not in mapping(ws, "programs")]:
        return f"set the program of {', '.join(unset)} before the covariate set is locked"
    found = {hid: covariates_of(ws, hid) for hid in ids}
    put(ws, COVARIATE_LOCK, {"covariates": found, "sha256": digest(found)}, Actor.code)
    return found


def tier_one_done(ws: Workspace) -> bool:
    return ws.get(COVARIATE_LOCK) is not None


def covariate_problems(ws: Workspace) -> list[str]:
    """Each hypothesis whose covariates differ from the set tier 1 locked."""
    locked = (ws.get(COVARIATE_LOCK) or {}).get("covariates") or {}
    return [
        f"{hid}: the covariates changed after the covariate set was locked; lock it again"
        for hid, names in locked.items()
        if hypothesis_of(ws, hid) is not None and covariates_of(ws, hid) != names
    ]


def rehearse(ws: Workspace, hid: str, within: list[str] | None = None) -> dict[str, Any] | str:
    """Run the program of ``hid`` on its twin with the exposure scrambled (within the columns of
    ``within`` when given), ``rehearsal_permutations`` times, and keep the result for the program.
    The reason it cannot run: tier 1 not done, no current diagnosis (it holds the twin's release),
    or a program that does not compute. The result holds no estimate of the relation."""
    if not tier_one_done(ws):
        return TIER_ONE_FIRST
    if covariate_problems(ws):
        return covariate_problems(ws)[0]
    program = programs.current(ws, hid)
    entry = mapping(ws, "diagnosis").get(hid)
    if program is None or entry is None or entry.get("program_sha256") != programs.sha(program):
        return f"{hid}: run run_diagnosis on its current program first; the twin comes from it"
    limits = limits_of(ws)
    try:
        answer = releases.twin_answer(ws, entry["twin"]["releases"][0], outcome_sources(program))
    except ValueError as error:  # an outcome with no range and no labels cannot be drawn
        return f"{hid}: the twin could not be built: {error}"
    card = twin.twin_card(answer, ws.get("variables"), limits.min_cell)
    try:
        found = science.rehearse(
            program,
            card,
            lambda size, seed: twin.draw_twin(answer, card, size, seed),
            entry["twin"]["n"],
            limits.rehearsal_permutations,
            entry["alpha"],
            entry["twin"]["seed"],
            within or (),
        )
    except DiagnosisError as exc:
        return f"{hid}: {exc}"
    found["program_sha256"] = programs.sha(program)
    found["covariates_sha256"] = ws.get(COVARIATE_LOCK)["sha256"]
    put(ws, REHEARSALS, {**mapping(ws, REHEARSALS), hid: found}, Actor.code)
    return found
