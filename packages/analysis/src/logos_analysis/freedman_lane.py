"""The Freedman-Lane permutation test of the exposure coefficient of a linear regression with
covariates (Freedman and Lane 1983).

The outcome is regressed on the covariates alone (the reduced model). Its residuals are permuted,
added back to the reduced fit and the full model (outcome on exposure and covariates) is fitted
again; the statistic is the t of the exposure coefficient with the HC3 standard error, the one the
linear regression of independent rows reports. The grounds are the studentized permutation test:
a permutation test of a coefficient keeps its level when the errors have unequal variance only if
the statistic is asymptotically pivotal, which the classical t is not and a heteroscedasticity-
robust t is (DiCiccio and Romano 2017, JASA 112, "Robust permutation tests for correlation and
regression coefficients"; Freedman and Lane 1983 for the permutation of the reduced-model
residuals). It is not required that every check of an estimate use the standard error of the
estimate: this one does because its validity depends on it. The p value is (1 + the permutations
with |t*| >= |t|) / (1 + the permutations), the observed fit counting as one permutation. The test
needs exchangeable residuals, so it does not run on rows of a repeated unit or under a survey
design."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from logos_contract.artifacts import AnalysisFamily

from logos_analysis.registry.core import Analysis, NotComputedError
from logos_analysis.registry.regression import _design, _is_numeric, _outcome

#: A statistic is the same as the observed one when it differs by less than this share (rounding
#: of equal t values).
_TIE = 1e-12
#: The cells (permutations x rows) that one block of permuted outcomes holds in memory.
_BLOCK_CELLS = 4_000_000


@dataclass(frozen=True)
class FreedmanLane:
    """``t`` is the observed t statistic, ``p_value`` the permutation p and ``permutations`` the
    number of permutations drawn. ``draws`` holds the t of each permutation, the observed fit not
    included, so that a caller can show the null the p value reads against."""

    t: float
    p_value: float
    permutations: int
    n_used: int
    draws: tuple[float, ...] = ()


def t_statistics(y: np.ndarray, x: np.ndarray, z: np.ndarray, orders: np.ndarray) -> np.ndarray:
    """The HC3 t of the coefficient of ``x`` in the regression of ``y`` on ``x`` and ``z`` (``z``
    holds the intercept and the covariates) for the observed outcome (first value) and for each
    Freedman-Lane outcome. ``orders`` is a (k, n) array; row j is the order of the residuals of
    the reduced model that makes the outcome of permutation j. Every statistic comes from the
    partial regression: the exposure and the outcome are first made orthogonal to ``z``. The HC3
    variance of the coefficient is then sum(x~^2 e^2 / (1 - h)^2) / sum(x~^2)^2, with e the
    residual of the full model and h its leverage, which does not depend on the outcome."""
    q, r = np.linalg.qr(z)
    rank = int(np.sum(np.abs(np.diag(r)) > 1e-10 * max(1.0, np.abs(r).max())))
    if rank < z.shape[1]:
        raise NotComputedError("design_invalid")

    def orthogonal(values: np.ndarray) -> np.ndarray:
        return values - (values @ q) @ q.T

    reduced_residual = orthogonal(y)
    x_tilde = orthogonal(x)
    sxx = float(x_tilde @ x_tilde)
    df = len(y) - z.shape[1] - 1
    if sxx <= 1e-12 * max(1.0, float(x @ x)) or df < 1:
        raise NotComputedError("too_few_rows")
    leverage = np.einsum("ij,ij->i", q, q) + x_tilde**2 / sxx
    if np.any(leverage >= 1 - 1e-10):
        raise NotComputedError("design_invalid")
    weight = x_tilde**2 / (1 - leverage) ** 2
    # the reduced fit lies in the span of z, so only the permuted residuals move the statistics
    block = max(1, _BLOCK_CELLS // len(y))
    found = []
    for start in range(-1, len(orders), block):
        chosen = (
            np.vstack([reduced_residual, reduced_residual[orders[: block - 1]]])
            if start == -1
            else reduced_residual[orders[start : start + block]]
        )
        partial = orthogonal(chosen)
        slope = (partial @ x_tilde) / sxx
        residual = partial - np.outer(slope, x_tilde)
        variance = (residual**2 @ weight) / sxx**2
        found.append(slope / np.sqrt(np.maximum(variance, 1e-300)))
    return np.concatenate(found)


def p_value(statistics: np.ndarray) -> float:
    """The permutation p of ``statistics``: the observed t first, then the permuted ones."""
    observed = abs(statistics[0])
    as_extreme = int(np.sum(np.abs(statistics) >= observed * (1 - _TIE)))
    return as_extreme / len(statistics)


def freedman_lane(analysis: Analysis, k: int, seed: int) -> FreedmanLane:
    """The Freedman-Lane test of the exposure of the row's linear regression with ``k``
    permutations. ``NotComputedError`` when the row is not a linear regression with a covariate,
    the rows repeat a unit, the analysis has a survey design or the model does not fit."""
    row = analysis.row
    if row.family != AnalysisFamily.linear_regression or not row.covariates or k < 1:
        raise NotComputedError("unsupported")
    if analysis.design is not None or analysis.units is not None:
        raise NotComputedError("unsupported")
    design = _design(analysis)
    outcome = _outcome(analysis)
    if not _is_numeric(outcome):
        raise NotComputedError("levels")
    x = design.x.to_numpy(dtype=float)[:, 0]
    z = np.column_stack([np.ones(len(x)), design.x.to_numpy(dtype=float)[:, 1:]])
    rng = np.random.default_rng(seed)
    orders = np.array([rng.permutation(len(x)) for _ in range(k)])
    found = t_statistics(outcome.to_numpy(dtype=float), x, z, orders)
    return FreedmanLane(
        float(found[0]), p_value(found), k, len(x), tuple(float(t) for t in found[1:])
    )
