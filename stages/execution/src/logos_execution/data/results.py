"""The result of one analysis program on real rows: the estimate with its declared fallback,
the diagnostics, a permutation p-value and the spread of the outcome. The result is plain JSON
and carries its own run time in ``seconds``."""

from __future__ import annotations

import dataclasses
import time
from typing import Any

import numpy as np
import pandas as pd
from logos_analysis.freedman_lane import freedman_lane
from logos_analysis.marginal import average_marginal_effect
from logos_analysis.practical import practical_scale
from logos_analysis.program import (
    ProgramRun,
    estimate_program,
    prepare,
    run_program,
    significant,
)
from logos_analysis.registry import CI_LEVEL, Analysis, NotComputedError, diagnose
from logos_analysis.registry.regression import exposure_t, fitted_design, se_method
from logos_analysis.sensitivity import unmeasured_confounding
from logos_contract.artifacts import AnalysisFamily, DataCard, IndexedExperiment
from logos_contract.jobs import Estimate

from logos_execution.data.subgroups import unit_codes, unit_column


def rounded(value: Any) -> Any:
    """``value`` with every float in it rounded to 10 significant digits."""
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v) for v in value]
    return significant(value)


#: What the ``value`` of each diagnostic is, and when it is ``bad``.
DIAGNOSTIC_MEASURES = {
    "heteroscedasticity": "the p value of the Breusch-Pagan test that the residual spread is "
    "constant; bad below 0.05, where the spread differs with the predictors",
    "vif_above_10": "the largest variance inflation factor among the predictors; bad above 10, "
    "where predictors are close to copies of one another",
    "few_clusters": "the number of clusters the standard errors are grouped by; bad below 30",
    "separation": "the largest standard error among the coefficients; the fit is bad when the "
    "outcome is separated by a predictor",
    "not_converged": "no value; bad when the fit did not converge",
    "expected_cell_below_5": "the smallest expected cell count of the table; bad below 5",
}


def diagnostics_of(analysis: Analysis, family: Any = None) -> list[dict[str, Any]]:
    """The registry diagnostics of the analysis; a diagnostic that cannot run is left out. Each
    says in ``measures`` what its ``value`` is."""
    try:
        found = diagnose(analysis, family)
    except Exception:  # a diagnostic that cannot run is not a finding
        return []
    return [
        rounded(
            {
                "check": d.check,
                "value": d.value,
                "bad": d.bad,
                "measures": DIAGNOSTIC_MEASURES[d.check],
            }
        )
        for d in found
    ]


def fallback_used(run: ProgramRun) -> str | None:
    """The family of the declared fallback ``run_program`` used, or None when the program's own
    family answers."""
    return None if run.fallback is None else run.fallback.value


def _permuted(
    analysis: Analysis, units: np.ndarray | None, constant: bool, rng: np.random.Generator
) -> pd.DataFrame:
    """The analysed rows with the exposure permuted. Independent rows: across all rows. Repeated
    units: a value fixed inside every unit moves between whole units; otherwise it moves between
    the rows of its own unit (the whole-plot and within-plot schemes of the R package
    ``permute``)."""
    frame, exposure = analysis.frame, analysis.row.exposure
    permuted = frame.copy()
    if units is None:
        order = rng.permutation(len(frame))
        for column in exposure:
            permuted[column] = frame[column].to_numpy()[order]
    elif constant:
        first = np.unique(units, return_index=True)[1]
        donor = rng.permutation(len(first))
        for column in exposure:
            permuted[column] = frame[column].to_numpy()[first][donor][units]
    else:
        home = np.argsort(units, kind="stable")
        moved = np.lexsort((rng.random(len(units)), units))
        order = np.empty(len(units), dtype=int)
        order[home] = moved
        for column in exposure:
            permuted[column] = frame[column].to_numpy()[order]
    return permuted


#: The kind of a comparison design (a fork of the plan) and what its record says of the
#: permutation test it does not run: the judge reads the permutation p of the main program only.
#: ``permutation_p`` and ``permutation_floor`` stay None, as in every result without a test.
FORK = "fork"
NO_PERMUTATION = (
    "no permutation test is run for a comparison design: the judge reads the permutation p of "
    "the main program only"
)


def _linear_t(analysis: Analysis) -> float | None:
    """The size of the exposure's t, or None when the fit fails."""
    try:
        return abs(exposure_t(analysis))
    except NotComputedError:
        return None


def _permutation_p(
    analysis: Analysis,
    observed: Estimate,
    k: int,
    seed: int,
    units: np.ndarray | None = None,
    *,
    linear: bool = False,
) -> tuple[float | None, int]:
    """(1 + the permutations at least as significant as the observed fit) / (1 + the permutations
    that fitted), with the exposure permuted across the analysed rows, or between whole units when
    ``units`` numbers the unit of each row, and the number of permutations that did not fit: a
    failed fit says nothing about how extreme the observed fit is. No p when none fitted.

    With ``linear`` (a linear regression answered the program, with no survey design) each
    permutation computes only the exposure's t (``exposure_t``): the family's p is the same
    function of it on every permutation, so the count, and the p, are the ones the whole fit
    gives, without a covariance matrix per permutation."""
    if k < 1:
        return None, 0
    rng = np.random.default_rng(seed)
    constant = units is not None and all(
        int(analysis.frame[column].groupby(units).nunique().max()) <= 1
        for column in analysis.row.exposure
    )
    threshold = _linear_t(analysis) if linear else None
    as_extreme = failed = 0
    for _ in range(k):
        permuted = dataclasses.replace(analysis, frame=_permuted(analysis, units, constant, rng))
        if threshold is not None:
            size = _linear_t(permuted)
            failed += size is None
            as_extreme += size is not None and size >= threshold
            continue
        result = estimate_program(permuted)
        if isinstance(result, str):
            failed += 1
        elif result.p_value <= observed.p_value:
            as_extreme += 1
    return ((1 + as_extreme) / (1 + k - failed) if failed < k else None), failed


def _outcome_sd(analysis: Analysis) -> float | None:
    outcome = analysis.frame[analysis.row.outcome[0]] if analysis.row.outcome else None
    if outcome is None or not pd.api.types.is_numeric_dtype(outcome) or len(outcome) < 2:
        return None
    return float(outcome.std(ddof=1))


def marginal_effect_of(analysis: Analysis) -> dict[str, Any] | None:
    """The average marginal effect of the exposure of a logistic regression as plain JSON, or None
    when the analysis has none (a survey design, or a model that does not fit again)."""
    try:
        found = average_marginal_effect(analysis)
    except NotComputedError:
        return None
    return rounded({**dataclasses.asdict(found), "ci_level": CI_LEVEL})


def _unmeasured_confounding_of(analysis: Analysis, family: AnalysisFamily) -> dict[str, Any]:
    """The numbers of the sensitivity to unmeasured confounding that need the rows, as plain JSON.
    They travel with the estimate and stay sealed with it. A computation that raises is a gap
    there, never a failed program."""
    try:
        return rounded(unmeasured_confounding(analysis, family))
    except Exception as error:  # noqa: BLE001 - a failed sensitivity is a recorded gap
        gap = {"gap": f"the sensitivity raised {type(error).__name__}"}
        return {"linear": gap, "without": gap}


def _practical_scale_of(analysis: Analysis, found: Estimate) -> dict[str, Any] | None:
    """The estimate of a numeric exposure over the quartile range and one standard deviation of the
    exposure as plain JSON; None when the estimate is no slope per unit. It is the estimate
    rescaled, sealed with it. A computation that raises is a gap there, never a failed program."""
    try:
        return rounded(practical_scale(analysis, found))
    except Exception as error:  # noqa: BLE001 - a failed rescaling is a recorded gap
        return {"gap": f"the practical scale raised {type(error).__name__}"}


def freedman_lane_body(
    program: IndexedExperiment,
    card: DataCard,
    frame: pd.DataFrame,
    keep: np.ndarray,
    seed: int,
    permutations: int,
) -> dict[str, Any]:
    """The Freedman-Lane test of the exposure of a linear main program on the rows ``keep``
    selects: ``status`` is ``computed`` with the t, the permutation p and the smallest p that the
    draws can give, or ``gap`` with the reason. A table that repeats a unit is a gap: the residuals
    are not exchangeable."""
    analysis = prepare(program, card, frame, seed, keep, unit_column=unit_column(frame))
    if isinstance(analysis, str):
        return {"status": "gap", "gap": f"the program does not build ({analysis})"}
    if unit_codes(frame, analysis.frame.index) is not None:
        return {
            "status": "gap",
            "gap": "the rows repeat a unit, so the residuals are not exchangeable",
        }
    try:
        found = freedman_lane(analysis, permutations, seed)
    except NotComputedError as error:
        return {"status": "gap", "gap": f"the test does not compute ({error.reason})"}
    return rounded(
        {
            "status": "computed",
            "t": found.t,
            "p_value": found.p_value,
            "permutations": found.permutations,
            "permutation_floor": 1 / (found.permutations + 1),
            "n_used": found.n_used,
            "null": null_bins(found.draws, found.t),
        }
    )


#: The bins of the permutation null a figure shows.
NULL_BINS = 20


def null_bins(draws: tuple[float, ...], observed: float) -> dict[str, Any]:
    """The t of each permutation in ``NULL_BINS`` equal bins from the smallest to the largest of
    them and the observed t, as ``{"observed", "bins": [{"bin_low", "bin_high", "permutations"}]}``.
    The tally is a number of permutations, never of rows, so it is not under the key ``count``.
    No bins when there are no draws or all are one value."""
    values = np.asarray([*draws, observed], dtype=float)
    low, high = float(values.min()), float(values.max())
    if not draws or high <= low:
        return {"observed": observed, "bins": []}
    counts, edges = np.histogram(np.asarray(draws, dtype=float), bins=NULL_BINS, range=(low, high))
    return {
        "observed": observed,
        "bins": [
            {
                "bin_low": float(edges[i]),
                "bin_high": float(edges[i + 1]),
                "permutations": int(counts[i]),
            }
            for i in range(NULL_BINS)
        ],
    }


def _reason_of(program: IndexedExperiment, kind: str, code: str) -> str:
    """The reason a result has no estimate. The code ``levels`` of a negative control says nothing
    a researcher can act on, so it becomes a sentence naming the control and what it needs."""
    if code != "levels" or kind != "negative_control":
        return code
    control = ", ".join(program.outcome)
    family = program.family.value if program.family else "the program's family"
    return (
        f"the negative control {control} could not be tested as {family}: on the confirmation "
        "rows it does not show the levels that family reads (a chi-square needs at least two "
        "levels of both the exposure and the control with rows in each; a numeric family needs a "
        "numeric control or a two-level one with a reference level). It computes when the control "
        "has rows in at least two levels on those rows, or when you name another control."
    )


def program_result(
    program: IndexedExperiment,
    card: DataCard,
    frame: pd.DataFrame,
    keep: np.ndarray,
    seed: int,
    permutation_k: int,
    *,
    kind: str = "main",
    merge_rare_below: int | None = None,
) -> dict[str, Any]:
    """The result of ``program`` on the rows ``keep`` selects. ``not_computed`` holds the plain
    reason when there is no estimate; the permutation p-value is then None too.
    ``permutation_floor`` is the smallest p that ``permutation_k`` draws can give. When the table
    repeats a unit, the permutation moves the exposure between whole units and
    ``permutation_units`` names the unit column and the units. The regression families then
    cluster their standard errors by that unit; ``se_method`` names how the standard errors of the
    estimate were computed. A main program also carries ``unmeasured_confounding``, the numbers of
    its sensitivity to an unmeasured confounder that need the rows, and, for a slope per unit of a
    numeric exposure, ``practical_scale``, the same estimate over the quartile range and one
    standard deviation of the exposure. ``merge_rare_below`` is the
    threshold of the plan's separation branch; ``separation_merged`` names the covariates it
    merged and is absent when none. A comparison design (``kind`` fork) runs no permutation test
    and says so under ``permutation_not_run``."""
    started = time.monotonic()
    result: dict[str, Any] = {
        "experiment_id": program.experiment_id,
        "hypothesis_id": program.hypothesis_ids[0],
        "kind": kind,
        "estimate": None,
        "not_computed": None,
        "fallback": None,
        "diagnostics": [],
        "se_method": None,
        "permutation_p": None,
        "permutation_floor": None,
        "outcome_sd": None,
        "n_used": 0,
        "seconds": 0.0,
        **({"permutation_not_run": NO_PERMUTATION} if kind == FORK else {}),
    }
    analysis = prepare(
        program,
        card,
        frame,
        seed,
        keep,
        unit_column=unit_column(frame),
        merge_rare_below=merge_rare_below,
    )
    if isinstance(analysis, str):
        result["not_computed"] = _reason_of(program, kind, analysis)
    else:
        result["n_used"] = len(analysis.frame)
        if analysis.dropped_unseen_level:
            result["dropped_unseen_level"] = analysis.dropped_unseen_level
        run = run_program(analysis)
        analysis, found = run.analysis, run.result
        if isinstance(found, str):
            result["not_computed"] = _reason_of(program, kind, found)
        else:
            result["estimate"] = rounded(found.model_dump(mode="json"))
            result["fallback"] = fallback_used(run)
            # how each variable entered the fit, from the design the estimate was fitted on; absent
            # for a family that fits none
            if (
                fitted := fitted_design(
                    analysis, AnalysisFamily(result["fallback"] or program.family)
                )
            ) is not None:
                result["design"] = fitted
            if run.merged:
                result["separation_merged"] = list(run.merged)
            result["se_method"] = se_method(
                analysis, AnalysisFamily(result["fallback"]) if result["fallback"] else None
            )
            repeated = unit_codes(frame, analysis.frame.index)
            if repeated is not None:
                result["permutation_units"] = {
                    "column": repeated[0],
                    "n_units": int(repeated[1].max()) + 1,
                }
            if kind != FORK:
                permutation_p, result["permutation_failed"] = _permutation_p(
                    analysis,
                    found,
                    permutation_k,
                    seed,
                    None if repeated is None else repeated[1],
                    linear=run.fallback is None
                    and program.family == AnalysisFamily.linear_regression
                    and analysis.design is None,
                )
                result["permutation_p"] = (
                    None if permutation_p is None else significant(permutation_p)
                )
                result["permutation_floor"] = significant(1 / (permutation_k + 1))
            if (
                kind == "main"
                and not result["fallback"]
                and (program.family == AnalysisFamily.logistic_regression)
            ):
                margin = marginal_effect_of(analysis)
                if margin is not None:
                    result["marginal_effect"] = margin
            if kind == "main" and (scale := _practical_scale_of(analysis, found)) is not None:
                result["practical_scale"] = scale
            if kind == "main":
                result["unmeasured_confounding"] = _unmeasured_confounding_of(
                    analysis, AnalysisFamily(result["fallback"] or program.family)
                )
            result["n_used"] = found.n_used
        used = AnalysisFamily(result["fallback"]) if result["fallback"] else None
        result["diagnostics"] = diagnostics_of(analysis, used)
        sd = _outcome_sd(analysis)
        result["outcome_sd"] = None if sd is None else significant(sd)
    result["seconds"] = round(time.monotonic() - started, 3)
    return result


def same_rows_body(
    main: IndexedExperiment,
    fork: IndexedExperiment,
    card: DataCard,
    frame: pd.DataFrame,
    keep: np.ndarray,
    seed: int,
    fork_result: dict[str, Any],
    merge_rare_below: int | None = None,
) -> dict[str, Any] | None:
    """What a fork that changed the rows owes to the rows and what to the model: the main program
    on the rows the fork used, beside the main program on all the rows ``keep`` selects.
    ``from_rows`` is the move of the estimate from the main program to the main program on the
    fork's rows; ``from_model`` is the rest of the move to the fork. None when the fork used the
    rows the main program uses, so there is nothing to split. Supplementary: computed once, on
    rows the fork result already holds, and no verdict reads it."""
    own = fork_result.get("estimate")
    if own is None:
        return None
    whole = program_result(
        main, card, frame, keep, seed, 0, kind=FORK, merge_rare_below=merge_rare_below
    )
    if whole["estimate"] is None:
        return {"status": "gap", "gap": whole.get("not_computed")}
    if fork.outcome != main.outcome:
        return {"status": "gap", "gap": "the fork changes the outcome, so no split is meaningful"}
    prepared = [
        prepare(
            p,
            card,
            frame,
            seed,
            keep,
            unit_column=unit_column(frame),
            merge_rare_below=merge_rare_below,
        )
        for p in (main, fork)
    ]
    if any(isinstance(a, str) for a in prepared):
        return {"status": "gap", "gap": next(a for a in prepared if isinstance(a, str))}
    if prepared[0].frame.index.equals(prepared[1].frame.index) or set(
        prepared[0].frame.index
    ) == set(prepared[1].frame.index):
        return None  # the same set of rows, whatever their count
    analysis = prepared[1]
    rows = np.zeros(len(frame), dtype=bool)
    rows[frame.index.get_indexer(analysis.frame.index)] = True
    there = program_result(
        main, card, frame, rows, seed, 0, kind=FORK, merge_rare_below=merge_rare_below
    )
    if there["estimate"] is None:
        return {"status": "gap", "gap": there.get("not_computed")}
    if len({whole["estimate"]["metric"], there["estimate"]["metric"], own["metric"]}) != 1:
        return {"status": "gap", "gap": "the fork and the main program do not share one metric"}
    first, second, third = (e["value"] for e in (whole["estimate"], there["estimate"], own))
    return {
        "status": "done",
        "kept": "computed once, on the confirmation rows; no second path, no verdict reads it",
        "main": {"value": first, "n_used": whole["n_used"]},
        "main_on_fork_rows": {"value": second, "n_used": there["n_used"]},
        "from_rows": significant(second - first),
        "from_model": significant(third - second),
        # a fork that changes the family changes the model and the link together
        "from_model_is": "model_and_link_together" if fork.family != main.family else "model",
        "sign_changes_with_rows": first * second < 0,
    }
