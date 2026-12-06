"""The dry run of a program: everything about how it runs on the real rows except what it finds.
The report holds row counts, variable kinds, the missing share per exposure arm, run time and
drift. It fits no model with the outcome and the exposure together and holds no estimate, no
interval, no p-value and no diagnostic, so the agent can read it before the unseal."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from logos_analysis.frame import build_analysis
from logos_analysis.program import significant
from logos_analysis.registry import NotComputedError
from logos_contract.artifacts import DataCard, IndexedExperiment

from logos_execution.blind import require_blind
from logos_execution.data.missingness import missingness_by_arm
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


def _sparse_levels(
    analysis_frame: pd.DataFrame, program: IndexedExperiment, below: int, min_cell: int
) -> list[dict[str, Any]]:
    """The categorical variables of the exposure and the covariates with a level of fewer than
    ``below`` rows: ``{"variable", "levels", "levels_total", "smallest_other"}``. Each small level
    is ``[name, rows]``; ``levels_total`` counts all the levels; ``smallest_other`` names the level
    with the fewest rows among the others (None when every level is small). The outcome is never
    read here. A row count under ``min_cell`` shows as a bound."""
    found = []
    for name in dict.fromkeys([*program.exposure, *program.covariates]):
        if name not in analysis_frame.columns or pd.api.types.is_numeric_dtype(
            analysis_frame[name]
        ):
            continue
        counts = analysis_frame[name].astype(str).value_counts()
        small = [[str(level), _count(int(n), min_cell)] for level, n in counts.items() if n < below]
        if small:
            others = counts[counts >= below]
            found.append(
                {
                    "variable": name,
                    "levels": small,
                    "levels_total": int(len(counts)),
                    "smallest_other": str(others.idxmin()) if len(others) else None,
                }
            )
    return found


def dry_run(
    program: IndexedExperiment,
    card: DataCard,
    frame: pd.DataFrame,
    keep: np.ndarray,
    seed: int,
    min_cell: int,
    planned_n: int,
    differential_missing_flag: float = ExecutionSettings().differential_missing_flag,
    sparse_below: int | None = None,
) -> dict[str, Any]:
    """How ``program`` runs on the rows ``keep`` selects, without its estimate.

    ``drift`` is the share by which the analysed rows differ from ``planned_n``, the size the
    design diagnosis planned for. A count under ``min_cell`` shows as ``"<min_cell"``.
    ``missingness`` holds the missing share per exposure arm before the rows are reduced to
    complete cases, flagged when the arms differ by ``differential_missing_flag`` or more.
    ``signals`` holds the facts the if-then tree answers: ``incomplete_share`` (the share of rows
    with a missing cell in a variable of the program) and, when ``sparse_below`` is given,
    ``sparse`` (the levels with fewer rows than that)."""
    started = time.monotonic()
    steps: list[dict[str, Any]] = []
    report: dict[str, Any] = {
        "steps": [],
        "variables": {},
        "missingness": None,
        "flags": {"not_computed": None},
        "seconds": 0.0,
        "drift": None,
        "signals": {"incomplete_share": None, "sparse": []},
    }
    try:
        prepared: list[pd.DataFrame] = []
        analysis = build_analysis(
            frame, card, program, keep, seed, steps, prepared, unit_column(frame)
        )
    except NotComputedError as error:
        report["flags"]["not_computed"] = error.reason
        if error.columns:
            report["flags"]["missing_columns"] = list(error.columns)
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
        report["signals"]["incomplete_share"] = (
            round(float(prepared[0].isna().any(axis=1).mean()), 4) if len(prepared[0]) else None
        )
        if sparse_below is not None:
            report["signals"]["sparse"] = _sparse_levels(
                analysis.frame, program, sparse_below, min_cell
            )
    report["steps"] = _steps(steps, min_cell)
    report["seconds"] = round(time.monotonic() - started, 3)
    return require_blind(report)
