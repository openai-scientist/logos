"""The plan locks in two tiers before the outcome is read against anything but the exposure.

Tier 1 locks the covariate set of each program. Only after it may the plan read the outcome with
the covariates while the exposure is scrambled (the rehearsal on the twin, or an ask with
``scramble_exposure``). Tier 2 picks the model form of a program from the fixed menu of families
that estimate the same metric, using that rehearsal. A choice of tier 2 before tier 1 is refused,
and a covariate set that changes after tier 1 is a problem of the plan."""

from __future__ import annotations

from typing import Any

from logos_analysis import twin
from logos_engine.harness import Actor, Workspace

from logos_experiment_design import families, programs, releases
from logos_experiment_design.science import rehearsal as science
from logos_experiment_design.science.diagnosis import DiagnosisError
from logos_experiment_design.workspace import (
    digest,
    hypotheses_of,
    hypothesis_of,
    limits_of,
    mapping,
    put,
    variables_of,
)

COVARIATE_LOCK = "covariate_lock"
MODEL_FORM = "model_form"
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
    answer = releases.answer_of(ws, entry["twin"]["releases"][0])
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


def model_form_menu(ws: Workspace, hid: str) -> list[str]:
    """The families the model form of ``hid`` may be: those that estimate the metric of its
    program and fit its outcome and exposure, sorted by name; the program's own family is always
    on it."""
    program = mapping(ws, "programs").get(hid) or {}
    family = program.get("family")
    if family is None:
        return []
    rows = variables_of(ws)
    outcome, exposure = (rows.get((program.get(k) or [""])[0]) for k in ("outcome", "exposure"))
    fits = set(families.fitting(outcome, exposure)) | {family}
    return sorted(set(families.producing(families.metric_of(family))) & fits)


def choose_model_form(ws: Workspace, hid: str, family: str) -> str | None:
    """Tier 2: record ``family`` as the model form of ``hid``. The reason it is refused, or None:
    tier 1 not done, a covariate set that changed, no rehearsal of the current program under the
    locked covariates, or a family off the menu."""
    if not tier_one_done(ws):
        return TIER_ONE_FIRST
    if covariate_problems(ws):
        return covariate_problems(ws)[0]
    program = programs.current(ws, hid)
    shown = mapping(ws, REHEARSALS).get(hid)
    if (
        program is None
        or shown is None
        or shown["program_sha256"] != programs.sha(program)
        or shown["covariates_sha256"] != ws.get(COVARIATE_LOCK)["sha256"]
    ):
        return f"{hid}: rehearse its current program first; the model form is chosen from it"
    menu = model_form_menu(ws, hid)
    if family not in menu:
        return f"{hid}: {family} is not on the menu of model forms ({', '.join(menu)})"
    put(ws, MODEL_FORM, {**mapping(ws, MODEL_FORM), hid: {"family": family}}, Actor.code)
    return None


def problems(ws: Workspace) -> list[str]:
    """What is wrong with the tiers of the plan: a model form chosen with no covariate lock, a
    covariate set that changed after its lock, and a chosen form the program does not use."""
    found = covariate_problems(ws)
    chosen = mapping(ws, MODEL_FORM)
    if chosen and not tier_one_done(ws):
        found.append(TIER_ONE_FIRST)
    for hid, choice in chosen.items():
        program = mapping(ws, "programs").get(hid) or {}
        if hypothesis_of(ws, hid) is not None and program.get("family") != choice["family"]:
            found.append(
                f"{hid}: the model form chosen is {choice['family']}, but the program uses "
                f"{program.get('family')}; change the program with set_program"
            )
    return found
