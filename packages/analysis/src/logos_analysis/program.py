"""Run one analysis program (an ``IndexedExperiment``) on a frame: the digest that pins it, the
prepared frame, the estimate with its declared fallbacks and the golden output."""

from __future__ import annotations

import hashlib
import json
from importlib.metadata import version

import numpy as np
import pandas as pd
from logos_contract.artifacts import AnalysisFamily, DataCard, IndexedExperiment
from logos_contract.jobs import Estimate

from logos_analysis.frame import build_analysis
from logos_analysis.registry import Analysis, NotComputedError, estimate
from logos_analysis.registry import diagnose as run_diagnostics

_SIGNIFICANT_DIGITS = 10


def program_sha256(program: IndexedExperiment) -> str:
    """The digest of the program (canonical JSON) and of the installed analysis library, so a
    change of either changes the digest."""
    body = {"program": program.model_dump(mode="json"), "logos_analysis": version("logos-analysis")}
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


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


def estimate_program(analysis: Analysis) -> Estimate | str:
    """The estimate of the program's family; when a declared fallback's condition holds (the
    estimate failed for that reason, or the diagnostic is bad) the estimate of the fallback's
    family. The reason text when nothing computes."""
    row = analysis.row
    result = _try_estimate(analysis, row.family)
    diagnostics = _try_diagnostics(analysis, row.family) if row.fallbacks else []
    for fallback in row.fallbacks:
        failed = isinstance(result, NotComputedError) and result.reason == fallback.when
        bad = any(d.check == fallback.when and d.bad for d in diagnostics)
        if failed or bad:
            result = _try_estimate(analysis, fallback.use)
            break
    return result.reason if isinstance(result, NotComputedError) else result


def prepare(
    program: IndexedExperiment,
    card: DataCard,
    frame: pd.DataFrame,
    seed: int,
    keep: np.ndarray | None = None,
    unit_column: str | None = None,
) -> Analysis | str:
    """The analysis of ``program`` on the rows ``keep`` selects (all rows by default), or the
    reason it cannot be built. ``unit_column`` names the column that repeats a unit."""
    rows = np.ones(len(frame), dtype=bool) if keep is None else keep
    try:
        return build_analysis(frame, card, program, rows, seed, unit_column=unit_column)
    except NotComputedError as error:
        return error.reason
    except Exception:  # a library failure on this data is a program that cannot be computed
        return "error"


def compile_program(
    program: IndexedExperiment, card: DataCard, frame: pd.DataFrame, seed: int
) -> Estimate | str:
    """The estimate of the program on ``frame`` (all rows), or the reason it cannot be computed."""
    analysis = prepare(program, card, frame, seed)
    return analysis if isinstance(analysis, str) else estimate_program(analysis)


def significant(value: object) -> object:
    """A float rounded to 10 significant digits; any other value unchanged."""
    if isinstance(value, float):
        return float(f"{value:.{_SIGNIFICANT_DIGITS}g}")
    return value


def golden(program: IndexedExperiment, card: DataCard, frame: pd.DataFrame, seed: int) -> dict:
    """The program's estimate on ``frame`` with every number rounded to 10 significant digits,
    and the sha256 of its canonical JSON. A program that does not compute gives its reason."""
    result = compile_program(program, card, frame, seed)
    if isinstance(result, str):
        body: dict = {"not_computed": result}
    else:
        body = {k: significant(v) for k, v in result.model_dump(mode="json").items()}
    text = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return {"sha256": hashlib.sha256(text.encode()).hexdigest(), "estimate": body}
