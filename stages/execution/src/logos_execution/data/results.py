"""The result of one analysis program on real rows: the estimate with its declared fallback,
the diagnostics, a permutation p-value and the spread of the outcome. The result is plain JSON
and its digest is what the replicator compares."""

from __future__ import annotations

import dataclasses
import time
from typing import Any

import numpy as np
import pandas as pd
from logos_analysis.program import estimate_program, prepare, significant
from logos_analysis.registry import Analysis, NotComputedError, diagnose, estimate
from logos_analysis.registry.regression import se_method
from logos_contract.artifacts import AnalysisFamily, DataCard, IndexedExperiment
from logos_contract.envelope import result_sha256
from logos_contract.jobs import Estimate

from logos_execution.data.subgroups import unit_codes, unit_column


def rounded(value: Any) -> Any:
    """``value`` with every float in it rounded to 10 significant digits."""
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v) for v in value]
    return significant(value)


def diagnostics_of(analysis: Analysis, family: Any = None) -> list[dict[str, Any]]:
    """The registry diagnostics of the analysis; a diagnostic that cannot run is left out."""
    try:
        found = diagnose(analysis, family)
    except Exception:  # a diagnostic that cannot run is not a finding
        return []
    return [rounded({"check": d.check, "value": d.value, "bad": d.bad}) for d in found]


def fallback_used(analysis: Analysis) -> str | None:
    """The family of the declared fallback that ``estimate_program`` uses on this analysis, or
    None when the program's own family answers."""
    row = analysis.row
    if not row.fallbacks:
        return None
    try:
        estimate(analysis, row.family)
        failed = None
    except NotComputedError as error:
        failed = error.reason
    except Exception:  # a library failure is a row that cannot be computed
        failed = "error"
    bad = {d["check"] for d in diagnostics_of(analysis, row.family) if d["bad"]}
    for fallback in row.fallbacks:
        if failed == fallback.when or fallback.when in bad:
            return fallback.use.value
    return None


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


def _permutation_p(
    analysis: Analysis, observed: Estimate, k: int, seed: int, units: np.ndarray | None = None
) -> tuple[float | None, int]:
    """(1 + the permutations at least as significant as the observed fit) / (1 + the permutations
    that fitted), with the exposure permuted across the analysed rows, or between whole units when
    ``units`` numbers the unit of each row, and the number of permutations that did not fit: a
    failed fit says nothing about how extreme the observed fit is. No p when none fitted."""
    if k < 1:
        return None, 0
    rng = np.random.default_rng(seed)
    constant = units is not None and all(
        int(analysis.frame[column].groupby(units).nunique().max()) <= 1
        for column in analysis.row.exposure
    )
    as_extreme = failed = 0
    for _ in range(k):
        permuted = _permuted(analysis, units, constant, rng)
        result = estimate_program(dataclasses.replace(analysis, frame=permuted))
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


def program_result(
    program: IndexedExperiment,
    card: DataCard,
    frame: pd.DataFrame,
    keep: np.ndarray,
    seed: int,
    permutation_k: int,
    *,
    kind: str = "main",
) -> dict[str, Any]:
    """The result of ``program`` on the rows ``keep`` selects. ``not_computed`` holds the plain
    reason when there is no estimate; the permutation p-value is then None too.
    ``permutation_floor`` is the smallest p that ``permutation_k`` draws can give. When the table
    repeats a unit, the permutation moves the exposure between whole units and
    ``permutation_units`` names the unit column and the units. The regression families then
    cluster their standard errors by that unit; ``se_method`` names how the standard errors of the
    estimate were computed."""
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
    }
    analysis = prepare(program, card, frame, seed, keep, unit_column=unit_column(frame))
    if isinstance(analysis, str):
        result["not_computed"] = analysis
    else:
        result["n_used"] = len(analysis.frame)
        found = estimate_program(analysis)
        if isinstance(found, str):
            result["not_computed"] = found
        else:
            result["estimate"] = rounded(found.model_dump(mode="json"))
            result["fallback"] = fallback_used(analysis)
            result["se_method"] = se_method(
                analysis, AnalysisFamily(result["fallback"]) if result["fallback"] else None
            )
            repeated = unit_codes(frame, analysis.frame.index)
            if repeated is not None:
                result["permutation_units"] = {
                    "column": repeated[0],
                    "n_units": int(repeated[1].max()) + 1,
                }
            permutation_p, result["permutation_failed"] = _permutation_p(
                analysis, found, permutation_k, seed, None if repeated is None else repeated[1]
            )
            result["permutation_p"] = None if permutation_p is None else significant(permutation_p)
            result["permutation_floor"] = significant(1 / (permutation_k + 1))
            result["n_used"] = found.n_used
        used = AnalysisFamily(result["fallback"]) if result["fallback"] else None
        result["diagnostics"] = diagnostics_of(analysis, used)
        sd = _outcome_sd(analysis)
        result["outcome_sd"] = None if sd is None else significant(sd)
    result["seconds"] = round(time.monotonic() - started, 3)
    return result


def result_digest(result: dict[str, Any]) -> str:
    """The digest of a result without its run time, the one field that differs between two runs
    of the same program on the same rows."""
    return result_sha256({k: v for k, v in result.items() if k != "seconds"})
