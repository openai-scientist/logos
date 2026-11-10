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
from logos_contract.artifacts import AnalysisFamily, DataCard, IndexedExperiment
from logos_contract.envelope import result_sha256
from logos_contract.jobs import Estimate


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


def _permutation_p(analysis: Analysis, observed: Estimate, k: int, seed: int) -> float | None:
    """(1 + the permutations at least as significant as the observed fit) / (1 + k), with the
    exposure permuted across the analysed rows."""
    if k < 1:
        return None
    rng = np.random.default_rng(seed)
    exposure = analysis.row.exposure
    as_extreme = 0
    for _ in range(k):
        order = rng.permutation(len(analysis.frame))
        permuted = analysis.frame.copy()
        for column in exposure:
            permuted[column] = analysis.frame[column].to_numpy()[order]
        result = estimate_program(dataclasses.replace(analysis, frame=permuted))
        if not isinstance(result, str) and result.p_value <= observed.p_value:
            as_extreme += 1
    return (1 + as_extreme) / (1 + k)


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
    ``permutation_floor`` is the smallest p that ``permutation_k`` draws can give."""
    started = time.monotonic()
    result: dict[str, Any] = {
        "experiment_id": program.experiment_id,
        "hypothesis_id": program.hypothesis_ids[0],
        "kind": kind,
        "estimate": None,
        "not_computed": None,
        "fallback": None,
        "diagnostics": [],
        "permutation_p": None,
        "permutation_floor": None,
        "outcome_sd": None,
        "n_used": 0,
        "seconds": 0.0,
    }
    analysis = prepare(program, card, frame, seed, keep)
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
            result["permutation_p"] = significant(
                _permutation_p(analysis, found, permutation_k, seed)
            )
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
