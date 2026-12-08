"""The forks that code adds to a hypothesis: two comparison forks when its family adjusts for
covariates, and one fork that trims the top of a numeric exposure.

A model's choice of adjustment varies from run to run, and a result that depends on it must say
so. ``no_adjustment`` takes every covariate out of the main program; ``wide_adjustment`` adds every
column of the dictionary that may adjust. They show how the estimate moves under other
adjustment sets and are never the verdict: a wide set is only a comparison and may hold a mediator
or a collider. The agent writes neither, and a fork of the agent may not take their
names (``tools.robustness.entry_problems`` refuses it).

``trim_exposure`` is not a comparison: it reruns the main program on the rows below the 99th
percentile of a numeric exposure, so a slope that a few extreme exposure values drive changes its
verdict there, and the fork raises ``not_robust`` as any fork of the agent does."""

from __future__ import annotations

from typing import Any

from logos_contract.artifacts import IndexedExperiment
from logos_contract.artifacts.dataset import NUMERIC_MEASURES
from logos_contract.handoff_dataset import NEAR_COPY
from logos_engine.harness import Workspace

from logos_experiment_design import programs, releases
from logos_experiment_design.families import ADJUSTING
from logos_experiment_design.workspace import (
    findings_of,
    hypothesis_of,
    limits_of,
    mapping,
    proposed_not_before,
    shown_levels,
    timeline_of,
    variables_of,
)

NO_ADJUSTMENT = "no_adjustment"
WIDE_ADJUSTMENT = "wide_adjustment"
#: The reference fork that adjusts for every column the timeline places before the exposure.
PRE_EXPOSURE = "pre_exposure_columns"
#: The fork that keeps only the columns with the strongest stated grounds, added when the smaller
#: arm of the exposure has fewer than ``MIN_ROWS_PER_PARAMETER`` rows for each parameter.
MINIMAL_SET = "minimal_set"
MIN_ROWS_PER_PARAMETER = 10
#: The key every comparison fork carries in the plan.
TRIM_EXPOSURE = "trim_exposure"
TRIM_PERCENT = 99
COMPARISON = "comparison"
COMPARISON_KIND = "adjustment_set"
#: What a fork is for, sealed with the plan at the lock: ``reported_only`` shows how the estimate
#: moves and never bears on the claim; ``adjustment_comparison`` is another adjustment set, whose
#: different answer says the result depends on the set; ``robustness_check`` varies an analysis
#: choice (rows, family), whose different answer says the result is fragile.
REPORTED_ONLY = "reported_only"
ADJUSTMENT_COMPARISON = "adjustment_comparison"
ROBUSTNESS_CHECK = "robustness_check"
#: A design that tells a rival explanation from the hypothesis (``rival_tests``): read beside the
#: rival it answers, never against the claim.
RIVAL_TEST = "rival_test"
PURPOSES = (REPORTED_ONLY, ADJUSTMENT_COMPARISON, ROBUSTNESS_CHECK, RIVAL_TEST)
SENTENCE = (
    "Code adds two comparison forks to every hypothesis whose family adjusts for covariates: "
    "no_adjustment takes every covariate out, and wide_adjustment adds every column of the "
    "dictionary that may adjust, except a near copy of an outcome and a column that is a copy of "
    "the exposure. They show how the estimate moves under other adjustment sets and are never the "
    "verdict; a wide set is only a comparison and may hold a mediator or a collider."
)
#: Where the prelude keeps, per exposure, the columns it found to be a copy of that exposure.
EXPOSURE_COPIES = "exposure_copies"
COPY_REASON = (
    "the exposure is a linear function of it or it of the exposure on the exploration rows (their "
    "variance inflation factor is at its cap), so adjusting for it takes away the exposure's own "
    "variation"
)


def exposure_copies_of(ws: Workspace, exposures: list[str]) -> set[str]:
    """The columns the prelude found to be a copy of one of ``exposures``: one of them is a linear
    function of the column or the column of it, on the rows before the lock. No design adjusts for
    such a column."""
    records = mapping(ws, EXPOSURE_COPIES)
    return {name for e in exposures for name in (records.get(e) or {}).get("columns") or []}


def _unchecked_words(reason: str, exposure: str, max_levels: int) -> str:
    return {
        "constant": "one value on the exploration rows",
        "many_levels": f"more than {max_levels} levels",
        "too_few_rows": "too few complete rows",
        "exposure_constant": f"{exposure} has one value on the exploration rows",
        "exposure_many_levels": f"{exposure} has more than {max_levels} levels",
    }.get(reason, reason)


def copy_check_notes(ws: Workspace, hid: str) -> list[str]:
    """The plan's words on the columns the copy check could not check for the exposure of
    ``hid``, each with the reason, or on a check that could not run at all. Empty when every
    column was checked."""
    hypothesis = next((h for h in ws.get("hypotheses") or [] if h["id"] == hid), None)
    exposure = (hypothesis or {}).get("exposure") or []
    record = mapping(ws, EXPOSURE_COPIES).get(exposure[0]) if len(exposure) == 1 else None
    if not record:
        return []
    if record.get("failed"):
        return [
            f"code could not check any column for a copy of {exposure[0]} ({record['failed']}), "
            "so an adjustment set may hold one."
        ]
    unchecked = record.get("unchecked") or {}
    if not unchecked:
        return []
    most = limits_of(ws).max_levels
    listed = "; ".join(
        f"{name} ({_unchecked_words(why, exposure[0], most)})"
        for name, why in sorted(unchecked.items())
    )
    return [
        f"code could not check whether these columns are a copy of {exposure[0]} (one a linear "
        f"function of the other on the exploration rows), so an adjustment set may hold a copy "
        f"among them: {listed}."
    ]


def near_copies_of(ws: Workspace, outcomes: set[str]) -> set[str]:
    """The columns that a ``near_copy`` finding of the snapshot pairs with one of ``outcomes``: a
    column that moves almost together with an outcome."""
    found: set[str] = set()
    for finding in findings_of(ws):
        pair = set(finding.columns) if finding.check_id == NEAR_COPY else set()
        if pair & outcomes:
            found |= pair - outcomes
    return found


def changed_by_exposure(ws: Workspace, program: dict[str, Any]) -> list[str]:
    """The dictionary columns the researcher said an exposure of ``program`` could have changed,
    in dictionary order, read from the records of the researcher."""
    from logos_experiment_design.timing import column_orders  # noqa: PLC0415

    said = column_orders(ws)[1]
    exposure = set(program.get("exposure") or [])
    # the outcome comes after the exposure by design and is never a covariate: it is no column
    # the plan leaves out
    outcomes = set(programs.outcome_names(ws, program))
    later = {column for first, column in said if first in exposure and column not in outcomes}
    return [name for name in variables_of(ws) if name in later]


def wide_set(ws: Workspace, program: dict[str, Any]) -> list[str]:
    """The covariates of ``program``, then every other dictionary column that may adjust: not the
    exposure, an outcome of the plan or a source of its score, a near copy of an outcome (a wide
    set that holds the outcome's copy measures nothing), a copy of the exposure (one that holds it
    leaves the exposure no variation of its own), a row identifier, a date, a column measured
    after the exposure or the outcome (on the dataset's
    timeline or by the researcher's answer), or a column a population filter holds at one value.
    The dictionary holds no count of levels or of non-missing rows, so no column is left out for
    either."""
    own = list(program.get("covariates") or [])
    outcomes = programs.outcome_names(ws, program)
    held = programs.fixed_variables(program)
    copies = near_copies_of(ws, outcomes) | exposure_copies_of(ws, program.get("exposure") or [])
    timeline = timeline_of(ws)
    firsts = [*(program.get("exposure") or []), *outcomes]
    others = [
        name
        for name, row in variables_of(ws).items()
        if name not in own
        and name not in outcomes
        and name not in (program.get("exposure") or [])
        and name not in held
        and name not in copies
        # a column that says who the question is about may still be a common cause: only one a
        # filter holds at one value (``held``) cannot adjust
        and row.get("role") != "key"
        and row.get("type") != "date"
        and not timeline.after_any(name, firsts)
        and not proposed_not_before(ws, name, program.get("exposure") or [])
    ]
    return [*own, *others]


def rows_per_parameter(ws: Workspace, hid: str, program: dict[str, Any]) -> float | None:
    """The complete-case rows of the smaller arm of the exposure for each parameter of the main
    program (the exposure, the covariates and the intercept), on the exploration rows; None when
    the exposure has no groups to count or the first answer is not computed. The rows of the arm
    are the complete cases in the share the arms hold of the rows."""
    from logos_experiment_design.workbench import state  # noqa: PLC0415

    used = ((ws.get(state.FIRST_ANSWERS) or {}).get(hid) or {}).get("n_used")
    exposure = (program.get("exposure") or [""])[0]
    counts = {
        str(x["label"]): x["count"] for x in (shown_levels(ws, exposure) or {}).get("levels") or []
    }
    kept = next(
        (
            f["levels"]
            for f in program.get("population") or []
            if f.get("variable") == exposure and f.get("levels")
        ),
        list(counts),
    )
    arms = [counts[str(level)] for level in kept if str(level) in counts]
    if not used or not arms or not sum(arms):
        return None
    return min(arms) * used / sum(arms) / (len(program.get("covariates") or []) + 2)


def minimal_set(ws: Workspace, hid: str, main: list[str]) -> list[str]:
    """The columns of ``main`` the agent gave the role confounder: the strongest stated grounds; no
    column when it gave none."""
    from logos_experiment_design.workbench import state  # noqa: PLC0415

    roles = ((ws.get(state.ADJUSTMENT) or {}).get(hid) or {}).get("roles") or {}
    return [c for c in main if (roles.get(c) or {}).get("role") == "confounder"]


def trim_fork(ws: Workspace, hid: str) -> dict[str, Any] | None:
    """The fork that keeps only the rows at or below the 99th percentile of the exposure of
    ``hid``, as a plan entry (name, change, program); None when the exposure is not one numeric
    scale column, when no release shows its percentile, or when the agent named a fork alike."""
    program = mapping(ws, "programs").get(hid)
    entry = mapping(ws, "robustness").get(hid)
    if program is None or entry is None or TRIM_EXPOSURE in {f["name"] for f in entry["forks"]}:
        return None
    exposure = program.get("exposure") or []
    row = variables_of(ws).get(exposure[0]) if len(exposure) == 1 else None
    if row is None or row.get("type") != "numeric" or row.get("measure") not in NUMERIC_MEASURES:
        return None
    cut = releases.released_quantile(ws, exposure[0], TRIM_PERCENT)
    if cut is None:
        return None
    fork = {
        **program,
        "experiment_id": f"{hid}-fork-{TRIM_EXPOSURE}",
        "plan_section": f"Hypothesis {hid} robustness",
        "role": "exploratory",
        "population": [
            *(program.get("population") or []),
            {"variable": exposure[0], "levels": [], "min": None, "max": cut},
        ],
    }
    return {
        "name": TRIM_EXPOSURE,
        "change": (
            f"Added by code: only the rows with {exposure[0]} at or below its {TRIM_PERCENT}th "
            f"percentile ({cut:g}), so that a few extreme values cannot drive the estimate."
        ),
        "program": IndexedExperiment.model_validate(
            programs.with_rule(fork, mapping(ws, "decision_rules").get(hid))
        ),
    }


def code_forks(ws: Workspace, hid: str) -> list[dict[str, Any]]:
    """Every fork that code adds to ``hid``: the trim fork, then the comparison forks."""
    trim = trim_fork(ws, hid)
    return [*([trim] if trim else []), *comparison_forks(ws, hid)]


def comparison_forks(ws: Workspace, hid: str) -> list[dict[str, Any]]:
    """The comparison forks of ``hid`` as plan entries (name, change, program, comparison); none
    before the agent has written the robustness entry, when the program is missing or when its
    family ignores covariates. A set equal to the main
    program's is left out; it is no comparison and no gap. The agent cannot write a fork under the
    name of a comparison fork, so no comparison is ever missing for that reason."""
    program = mapping(ws, "programs").get(hid)
    entry = mapping(ws, "robustness").get(hid)
    if (
        program is None
        or entry is None
        or program.get("family") not in {f.value for f in ADJUSTING}
    ):
        return []
    from logos_experiment_design.covariates import candidates_of  # noqa: PLC0415

    main = list(program.get("covariates") or [])
    hypothesis = hypothesis_of(ws, hid) or {}
    pre_exposure = candidates_of(ws, hypothesis) if hypothesis else []
    wanted = {
        NO_ADJUSTMENT: [],
        PRE_EXPOSURE: pre_exposure,
        WIDE_ADJUSTMENT: wide_set(ws, program),
    }
    thin = rows_per_parameter(ws, hid, program)
    if thin is not None and thin < MIN_ROWS_PER_PARAMETER:
        wanted[MINIMAL_SET] = minimal_set(ws, hid, main)
    copies = sorted(exposure_copies_of(ws, program.get("exposure") or []) - set(main))
    left_out = f" Left out: {', '.join(copies)}, because {COPY_REASON}." if copies else ""
    if later := changed_by_exposure(ws, program):
        left_out += (
            f" Left out: {', '.join(later)}, because the researcher said the exposure could have "
            "changed them: adjusting for a column the exposure changed takes away part of its "
            "effect."
        )
    changes = {
        NO_ADJUSTMENT: "Comparison added by code: every covariate taken out.",
        MINIMAL_SET: (
            "Comparison added by code: the smaller arm has fewer than "
            f"{MIN_ROWS_PER_PARAMETER} rows for each parameter, so only the columns the agent "
            "gave the role confounder stay, or none."
        ),
        PRE_EXPOSURE: (
            "Comparison added by code: every column the timeline places before the exposure is a "
            "covariate, whatever role the agent gave it; the lock lists each difference against "
            "the main set with the agent's reason."
        ),
        WIDE_ADJUSTMENT: (
            "Comparison added by code: every dictionary column that may adjust is a covariate; "
            f"a wide set may hold a mediator or a collider.{left_out}"
        ),
    }
    found: list[dict[str, Any]] = []
    seen = [main]
    for name, covariates in wanted.items():
        if any(sorted(covariates) == sorted(other) for other in seen):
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
