"""The subgroup scan. Does the effect of the exposure differ between the levels of a
modifier? The scan keeps what it tried, how large the strongest interaction is and how large it
gets when the outcome carries no signal, so that a finding is read against its noise bar."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pandas as pd
from logos_analysis.program import prepare, significant
from logos_analysis.registry import Analysis
from logos_contract.artifacts import AnalysisFamily, DataCard, IndexedExperiment

PROCEDURE = "subgroup_scan"
LINEAR_FAMILIES = (AnalysisFamily.linear_regression, AnalysisFamily.mean_difference)
NOISE_QUANTILE = 0.95
_FULL_RANK = 1e-9


@dataclasses.dataclass(frozen=True)
class Cell:
    """One modifier level: the fitted interaction of the exposure with it."""

    modifier: str
    level: str
    n: int
    estimate: float
    z: float
    df: int


class Fit:
    """The least-squares fit of one level's model, for any outcome vector on the same rows."""

    def __init__(self, x: np.ndarray, column: int) -> None:
        self.q, self.r = np.linalg.qr(x)
        self.leverage = np.minimum((self.q**2).sum(axis=1), 1 - 1e-9)
        pivot = np.zeros(x.shape[1])
        pivot[column] = 1.0
        # X (X'X)^-1 e_k, so that the sandwich variance of coefficient k is a sum of squares
        self.direction = self.q @ np.linalg.solve(self.r.T, pivot)
        self.column = column
        self.df = x.shape[0] - x.shape[1]

    def interaction(self, y: np.ndarray) -> tuple[float, float]:
        """The coefficient of the interaction and its z with HC3 standard errors."""
        projected = self.q.T @ y
        beta = np.linalg.solve(self.r, projected)
        residual = y - self.q @ projected
        weight = residual / (1 - self.leverage)
        se = float(np.sqrt(np.sum((self.direction * weight) ** 2)))
        coefficient = float(beta[self.column])
        return coefficient, (coefficient / se if se > 0 else 0.0)


@dataclasses.dataclass(frozen=True)
class Scan:
    """The cells of one modifier with the fits behind them, the outcome and the rows analysed."""

    cells: list[Cell]
    fits: list[Fit]
    outcome: np.ndarray
    rows: int


def _exposure_codes(analysis: Analysis) -> np.ndarray | None:
    row = analysis.row
    exposure = analysis.frame[row.exposure[0]]
    if pd.api.types.is_numeric_dtype(exposure):
        return exposure.to_numpy(dtype=float)
    if row.reference_level is None or row.reference_level not in set(exposure):
        return None
    return (exposure != row.reference_level).to_numpy(dtype=float)


def _covariates(analysis: Analysis, skip: str) -> np.ndarray:
    parts = []
    for name in analysis.row.covariates:
        if name == skip:
            continue
        column = analysis.frame[name]
        if pd.api.types.is_numeric_dtype(column):
            parts.append(column.to_numpy(dtype=float)[:, None])
        else:
            parts.append(pd.get_dummies(column, drop_first=True, dtype=float).to_numpy())
    return np.hstack(parts) if parts else np.empty((len(analysis.frame), 0))


def _refusal(program: IndexedExperiment, card: DataCard, modifiers: list[str]) -> str | None:
    if program.family not in LINEAR_FAMILIES:
        family = program.family.value if program.family else "none"
        return (
            f"the scan fits a linear model; the program {program.experiment_id} uses the "
            f"family {family}"
        )
    barred = {
        **dict.fromkeys(program.exposure, "the exposure"),
        **dict.fromkeys(program.outcome, "the outcome"),
        **dict.fromkeys((f.variable for f in program.population), "a population filter column"),
    }
    for name in modifiers:
        if name in barred:
            return f"the modifier {name} is {barred[name]} of {program.experiment_id}"
        described = card.variable(name)
        if described is None:
            return f"the modifier {name} is not a variable of the card"
        if described.measure == "scale":
            return f"the modifier {name} is a number; it has no levels to compare"
    return None


def interaction_scan(
    program: IndexedExperiment,
    card: DataCard,
    frame: pd.DataFrame,
    keep: np.ndarray,
    modifier: str,
    min_cell: int,
    seed: int,
) -> Scan:
    """The exposure-by-level interaction of every level of ``modifier`` that has at least
    ``min_cell`` rows in each exposure arm, on the complete cases of the program and the modifier.
    A program that does not compute on the rows gives no cell."""
    widened = program.model_copy(
        update={"covariates": list(dict.fromkeys([*program.covariates, modifier]))}
    )
    analysis = prepare(widened, card, frame, seed, keep)
    if isinstance(analysis, str):
        return Scan([], [], np.empty(0), 0)
    rows = len(analysis.frame)
    codes = _exposure_codes(analysis)
    outcome = analysis.frame[program.outcome[0]]
    if codes is None or not pd.api.types.is_numeric_dtype(outcome):
        return Scan([], [], np.empty(0), rows)
    y = outcome.to_numpy(dtype=float)
    binary = set(np.unique(codes)) <= {0.0, 1.0}
    others = _covariates(analysis, modifier)
    levels = analysis.frame[modifier].astype(str)
    cells: list[Cell] = []
    fits: list[Fit] = []
    for level in sorted(levels.unique()):
        inside = (levels == level).to_numpy()
        if binary:
            arms = min(int((inside & (codes == 1)).sum()), int((inside & (codes == 0)).sum()))
        else:
            arms = int(inside.sum())
        if arms < min_cell:
            continue
        indicator = inside.astype(float)
        x = np.column_stack([np.ones(rows), codes, indicator, codes * indicator, others])
        try:
            if np.abs(np.diag(np.linalg.qr(x, mode="r"))).min() < _FULL_RANK:
                continue
            fit = Fit(x, 3)
        except np.linalg.LinAlgError:
            continue
        estimate, z = fit.interaction(y)
        cells.append(Cell(modifier, level, int(inside.sum()), estimate, z, fit.df))
        fits.append(fit)
    return Scan(cells, fits, y, rows)


def subgroup_scan(
    program: IndexedExperiment,
    card: DataCard,
    frame: pd.DataFrame,
    keep: np.ndarray,
    modifiers: list[str],
    min_cell: int,
    permutations: int,
    seed: int,
) -> dict[str, Any]:
    """The tried-ledger entry of a subgroup scan over ``modifiers`` on the rows ``keep`` selects.

    Signal is the largest absolute z of an exposure-by-level interaction. The noise bar is the
    95th percentile of that largest value over ``permutations`` permutations of the outcome. The
    scan is a surprise when the signal exceeds the bar. A program of another family, or a
    modifier that is the exposure, the outcome, a population filter column, a number or not in
    the card, gives ``{"refused": reason}``."""
    reason = _refusal(program, card, modifiers)
    if reason is not None:
        return {"refused": reason}
    entry: dict[str, Any] = {
        "procedure": PROCEDURE,
        "arguments": {
            "hypothesis_id": program.hypothesis_ids[0],
            "modifiers": list(modifiers),
            "min_cell": min_cell,
            "permutations": permutations,
            "seed": seed,
        },
        "rows_used": 0,
        "levels_tried": 0,
        "signal": None,
        "noise_bar": None,
        "surprise": False,
        "best_cell": None,
    }
    scans = [interaction_scan(program, card, frame, keep, m, min_cell, seed) for m in modifiers]
    entry["rows_used"] = max((s.rows for s in scans), default=0)
    cells = [c for s in scans for c in s.cells]
    entry["levels_tried"] = len(cells)
    if not cells:
        entry["note"] = "no modifier level has min_cell rows in each exposure arm"
        return entry
    best = max(cells, key=lambda c: abs(c.z))
    rng = np.random.default_rng(seed)
    peaks = []
    for _ in range(permutations):
        peak = 0.0
        for scan in scans:
            if scan.cells:
                shuffled = rng.permutation(scan.outcome)
                peak = max(peak, *(abs(f.interaction(shuffled)[1]) for f in scan.fits))
        peaks.append(peak)
    bar = float(np.quantile(peaks, NOISE_QUANTILE)) if peaks else None
    entry |= {
        "signal": significant(abs(best.z)),
        "noise_bar": None if bar is None else significant(bar),
        "surprise": bar is not None and abs(best.z) > bar,
        "best_cell": {
            "modifier": best.modifier,
            "level": best.level,
            "n": best.n,
            "interaction": significant(best.estimate),
            "z": significant(best.z),
        },
    }
    return entry
