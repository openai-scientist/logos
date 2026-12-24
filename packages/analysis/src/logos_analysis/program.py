"""Run one analysis program (an ``IndexedExperiment``) on its prepared frame: the estimate with its
declared fallbacks."""

from __future__ import annotations

import dataclasses

from logos_contract.artifacts import AnalysisFamily
from logos_contract.jobs import Estimate

from logos_analysis.registry import Analysis, NotComputedError, estimate
from logos_analysis.registry import diagnose as run_diagnostics


def _try_estimate(analysis: Analysis, name: AnalysisFamily | None) -> Estimate | NotComputedError:
    try:
        return estimate(analysis, name)
    except NotComputedError as error:
        return error
    except Exception:  # a library failure on this data is a row that cannot be computed
        return NotComputedError("error")


def _try_diagnostics(analysis: Analysis, name: AnalysisFamily | None):
    try:
        return run_diagnostics(analysis, name)
    except Exception:  # a diagnostic that cannot run is not a finding
        return []


@dataclasses.dataclass(frozen=True)
class ProgramRun:
    """What ``run_program`` decided: the analysis the answer comes from, the estimate or the reason
    nothing computes, and the fallback family that answered."""

    analysis: Analysis
    result: Estimate | str
    fallback: AnalysisFamily | None = None


def run_program(analysis: Analysis) -> ProgramRun:
    """The one place that decides what answers a program: the estimate of the program's family, or
    the family of a declared fallback when its condition holds (the estimate failed for that
    reason, or the diagnostic is bad)."""
    row = analysis.row
    result = _try_estimate(analysis, row.family)
    diagnostics = _try_diagnostics(analysis, row.family) if row.fallbacks else []
    used = None
    for fallback in row.fallbacks:
        failed = isinstance(result, NotComputedError) and result.reason == fallback.when
        bad = any(d.check == fallback.when and d.bad for d in diagnostics)
        if failed or bad:
            result = _try_estimate(analysis, fallback.use)
            used = fallback.use
            break
    return ProgramRun(
        analysis, result.reason if isinstance(result, NotComputedError) else result, used
    )
