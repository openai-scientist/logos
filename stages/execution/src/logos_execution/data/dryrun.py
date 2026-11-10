"""The dry run of a program: everything about how it runs on the real rows except what it finds.
The report holds row counts, variable kinds, diagnostics flags, run time and drift. It holds no
estimate, no interval and no p-value, so the agent can read it before the unseal."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from logos_analysis.frame import build_analysis
from logos_analysis.program import estimate_program, significant
from logos_analysis.registry import NotComputedError
from logos_contract.artifacts import AnalysisFamily, DataCard, IndexedExperiment

from logos_execution.data.missingness import missingness_by_arm
from logos_execution.data.results import diagnostics_of, fallback_used
from logos_execution.data.subgroups import unit_column
from logos_execution.settings import ExecutionSettings


def _count(n: int, min_cell: int) -> int | str:
    return n if n >= min_cell else f"<{min_cell}"


def _steps(steps: list[dict[str, Any]], min_cell: int) -> list[dict[str, Any]]:
    shown = []
    for step in steps:
        entry = {"step": step["step"], "rows": _count(step["rows"], min_cell)}
        if "missing" in step:
            entry["missing"] = {k: _count(n, min_cell) for k, n in step["missing"].items()}
        shown.append(entry)
    return shown


def dry_run(
    program: IndexedExperiment,
    card: DataCard,
    frame: pd.DataFrame,
    keep: np.ndarray,
    seed: int,
    min_cell: int,
    planned_n: int,
    differential_missing_flag: float = ExecutionSettings().differential_missing_flag,
) -> dict[str, Any]:
    """How ``program`` runs on the rows ``keep`` selects, without its estimate.

    ``drift`` is the share by which the analysed rows differ from ``planned_n``, the size the
    design diagnosis planned for. A count under ``min_cell`` shows as ``"<min_cell"``.
    ``missingness`` holds the missing share per exposure arm before the rows are reduced to
    complete cases, flagged when the arms differ by ``differential_missing_flag`` or more."""
    started = time.monotonic()
    steps: list[dict[str, Any]] = []
    report: dict[str, Any] = {
        "steps": [],
        "variables": {},
        "diagnostics": [],
        "missingness": None,
        "flags": {"fallback": None, "not_computed": None},
        "seconds": 0.0,
        "drift": None,
    }
    try:
        prepared: list[pd.DataFrame] = []
        analysis = build_analysis(
            frame, card, program, keep, seed, steps, prepared, unit_column(frame)
        )
    except NotComputedError as error:
        report["flags"]["not_computed"] = error.reason
    except Exception:  # a library failure on this data is a program that cannot be computed
        report["flags"]["not_computed"] = "error"
    else:
        rows = len(analysis.frame)
        missing = steps[-1].get("missing", {})
        report["variables"] = {
            name: {
                "kind": "numeric"
                if pd.api.types.is_numeric_dtype(analysis.frame[name])
                else "categorical",
                "missing": _count(missing.get(name, 0), min_cell),
            }
            for name in analysis.frame.columns
        }
        report["missingness"] = missingness_by_arm(
            prepared[0],
            program,
            analysis.levels.get(program.exposure[0]),
            min_cell,
            differential_missing_flag,
            program.experiment_id,
        )
        if planned_n > 0:
            report["drift"] = significant((rows - planned_n) / planned_n)
        found = estimate_program(analysis)
        if isinstance(found, str):
            report["flags"]["not_computed"] = found
        else:
            report["flags"]["fallback"] = fallback_used(analysis)
        used = AnalysisFamily(report["flags"]["fallback"]) if report["flags"]["fallback"] else None
        # the diagnostics keep their check and their verdict; a reading is not an estimate
        report["diagnostics"] = [
            {"check": d["check"], "bad": d["bad"], "statistic": d["value"]}
            for d in diagnostics_of(analysis, used)
        ]
    report["steps"] = _steps(steps, min_cell)
    report["seconds"] = round(time.monotonic() - started, 3)
    return report
