"""Run the code an agent wrote for one analysis row: build the input from the declared columns,
run it in the sandbox and turn the harness result into a row.

An agent row names no family. Its estimate takes the row's ``metric``; the bundle's output is
checked here before it becomes an estimate, and the firewall checks the row again."""

from __future__ import annotations

import hashlib
import io
import re
import time

import numpy as np
import pandas as pd
from logos_analysis.registry import Analysis
from logos_analysis.sandbox import Control, Limits, Sandbox, SandboxError
from logos_contract import JobRequest
from logos_contract.artifacts import IndexedExperiment
from logos_contract.jobs import Bundle, Estimate, NegativeControl, NotComputed, Plant, RowResult
from pydantic import ValidationError

#: The planted shift of a numeric outcome, in standard deviations of the outcome.
PLANT_SD = 0.5
#: The planted shift of a binary outcome, on the log-odds of the event.
PLANT_LOG_ODDS = 1.0
UNDECLARED_COLUMN = "undeclared_column"
_TYPE_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,60}$")
_MIN_SECONDS = 1.0


def is_agent_row(row: IndexedExperiment) -> bool:
    return row.type == "analysis" and row.family is None and row.method is not None


def bundle_matches(bundle: Bundle) -> bool:
    return hashlib.sha256(bundle.code.encode("utf-8")).hexdigest() == bundle.sha256


def _parquet(frame: pd.DataFrame) -> bytes:
    buffer = io.BytesIO()
    frame.reset_index(drop=True).to_parquet(buffer, index=False)
    return buffer.getvalue()


def _failed(row: IndexedExperiment, reason: NotComputed) -> RowResult:
    return RowResult(
        experiment_id=row.experiment_id,
        status="not_computed",
        reason=reason,
        family=None,
        computed_by="sealed_agent_code",
    )


def run_row(
    sandbox: Sandbox | None,
    row: IndexedExperiment,
    bundle: Bundle,
    analysis: Analysis,
    request: JobRequest,
    *,
    k: int,
    seed: int,
    deadline: float,
) -> tuple[RowResult, str | None]:
    """The row's result and, when the bundle failed, ``'<ExceptionType> in <phase>'``."""
    if sandbox is None:
        return _failed(row, "sandbox_unavailable"), None
    control = Control(list(row.exposure), k, seed, row.alpha) if k and row.exposure else None
    seconds = max(_MIN_SECONDS, deadline - time.monotonic())
    output = sandbox.run(bundle.code, _parquet(analysis.frame), Limits(seconds, control))
    if isinstance(output, SandboxError):
        reason = "sandbox_unavailable" if output.kind == "sandbox_unavailable" else "error"
        return _failed(row, reason), None
    return _row(row, output)


def _row(row: IndexedExperiment, output: dict) -> tuple[RowResult, str | None]:
    error = output.get("error")
    if error is not None:
        name = error.get("type") if isinstance(error, dict) else None
        phase = error.get("phase") if isinstance(error, dict) else None
        name = name if isinstance(name, str) and _TYPE_NAME.match(name) else "Error"
        phase = phase if phase in ("load", "import", "analyze", "control") else "analyze"
        reason = "undeclared_column" if name == UNDECLARED_COLUMN else "error"
        return _failed(row, reason), f"{name} in {phase}"
    try:
        estimate = Estimate(metric=row.metric, **output["estimate"])
        control = output.get("negative_control")
        negative = NegativeControl(**control) if control else None
    except (ValidationError, TypeError, KeyError):
        return _failed(row, "error"), "BadOutput in output"
    return (
        RowResult(
            experiment_id=row.experiment_id,
            status="computed",
            family=None,
            estimate=estimate,
            negative_control=negative,
            computed_by="sealed_agent_code",
        ),
        None,
    )


def plant_effect(analysis: Analysis, plant: Plant) -> pd.DataFrame:
    """The frame with a known effect of the first exposure on the first outcome.

    A numeric outcome shifts by ``direction`` times 0.5 SD of the outcome per SD of a numeric
    exposure (or for a level other than the reference of a categorical one). A binary outcome is
    redrawn with ``direction`` added to the log-odds of the event per the same unit. Direction 0
    permutes the exposure instead."""
    row, frame = analysis.row, analysis.frame.copy()
    rng = np.random.default_rng(plant.seed)
    if not row.exposure or not row.outcome or frame.empty:
        return frame
    exposure, outcome = row.exposure[0], row.outcome[0]
    if plant.direction == 0:
        frame[exposure] = frame[exposure].to_numpy()[rng.permutation(len(frame))]
        return frame
    x = frame[exposure]
    if pd.api.types.is_numeric_dtype(x):
        spread = float(x.std(ddof=0))
        unit = (x - x.mean()) / spread if spread > 0 else x * 0.0
    else:
        reference = row.reference_level or analysis.levels[exposure][0]
        unit = (x != reference).astype(float)
    y = frame[outcome]
    numeric = pd.api.types.is_numeric_dtype(y)
    if numeric and not set(y.unique()) <= {0.0, 1.0}:
        frame[outcome] = y + plant.direction * PLANT_SD * float(y.std(ddof=0)) * unit
        return frame
    event, other = _binary_levels(row, analysis, y, numeric)
    share = float(np.clip((y == event).mean(), 0.01, 0.99))
    log_odds = np.log(share / (1 - share)) + plant.direction * PLANT_LOG_ODDS * unit.to_numpy()
    happens = rng.random(len(frame)) < 1 / (1 + np.exp(-log_odds))
    frame[outcome] = np.where(happens, event, other)
    return frame


def _binary_levels(row, analysis, y, numeric):
    if numeric:
        return 1.0, 0.0
    levels = analysis.levels[row.outcome[0]]
    event = row.event_level if row.event_level is not None else levels[-1]
    other = next((level for level in levels if level != event), event)
    return event, other
