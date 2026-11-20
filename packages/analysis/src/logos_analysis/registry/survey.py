"""Design-based estimators of the survey families: a weighted generalized linear model with a
Taylor linearization variance.

The point estimate is the weighted GLM fit (iteratively reweighted least squares for the
logistic model). The variance sums the score of each row per cluster, centres the cluster totals
inside their stratum and scales each stratum by ``n_h / (n_h - 1)``. Clusters nest inside strata.
Intervals and p-values use Student t with ``clusters - strata + 1 - rank`` degrees of freedom.
The estimate is the one R's ``svyglm`` gives on ``svydesign(..., nest = TRUE)``.

An analysis of a subset keeps every row of the design (Lumley, ``survey::subset``): a
``DomainDesign`` lists the clusters and strata of the rows outside the subset. Those rows score
zero, so they change neither the estimate nor a cluster total, but their clusters stay in the
strata: a stratum keeps its cluster count in the variance. The degrees of freedom count only the
clusters and strata that hold a row of the subset, as ``degf`` does."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pandas as pd
from logos_contract.artifacts import AnalysisFamily
from logos_contract.jobs import Estimate
from scipy import stats

from logos_analysis.registry.core import Analysis, Design, NotComputedError, survey_family
from logos_analysis.registry.regression import (
    _MAX_ITER,
    _SEPARATION_COEF,
    _SEPARATION_SE,
    _design,
    _event,
    _is_numeric,
    _outcome,
    _smallest_cell,
    _wald_estimate,
)

_TOLERANCE = 1e-10


@dataclasses.dataclass(frozen=True)
class DomainDesign(Design):
    """The design of the rows of a subset, with the cluster and stratum labels of the design rows
    outside it (one entry each, aligned with each other)."""

    outside_cluster: np.ndarray = dataclasses.field(default_factory=lambda: np.empty(0, object))
    outside_strata: np.ndarray = dataclasses.field(default_factory=lambda: np.empty(0, object))


def _outside(design: Design) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(design, DomainDesign):
        return design.outside_cluster, design.outside_strata
    return np.empty(0, object), np.empty(0, object)


def _cell_text(value: object) -> str:
    return f"{value:g}" if isinstance(value, float) else str(value)


def _design_of(analysis: Analysis, n_rows: int) -> Design:
    if analysis.design is None:
        raise NotComputedError("design_invalid")
    return checked_design(analysis.design, n_rows)


def checked_design(design: Design, n_rows: int) -> Design:
    """The design when it describes ``n_rows`` rows with positive finite weights, else
    ``design_invalid``."""
    if not (len(design.weight) == len(design.cluster) == len(design.strata) == n_rows):
        raise NotComputedError("design_invalid")
    if len(_outside(design)[0]) != len(_outside(design)[1]):
        raise NotComputedError("design_invalid")
    weight = np.asarray(design.weight)
    if weight.dtype.kind not in "fiu" or not np.all(np.isfinite(weight)) or np.any(weight <= 0):
        raise NotComputedError("design_invalid")
    return design


def _two_group_view(analysis: Analysis) -> Analysis:
    """The analysis with a numeric exposure read as its two levels, as the plain estimators do."""
    row = analysis.row
    if len(row.exposure) != 1 or row.exposure[0] not in analysis.frame.columns:
        return analysis
    exposure = analysis.frame[row.exposure[0]]
    if not _is_numeric(exposure):
        return analysis
    frame = analysis.frame.copy()
    frame[row.exposure[0]] = exposure.map(_cell_text).astype(object)
    return dataclasses.replace(analysis, frame=frame)


def _group_indices(design: Design) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The cluster index of each row, the stratum index of each cluster and whether each cluster
    holds a row of the subset. The clusters are those of every design row.

    A stratum with a single cluster in the whole design has no variance: ``design_invalid``."""
    outside_cluster, outside_strata = _outside(design)
    strata = np.concatenate([np.asarray(design.strata), outside_strata]).astype(str)
    clusters = np.concatenate([np.asarray(design.cluster), outside_cluster]).astype(str)
    keys = pd.Series([f"{s}\x1f{c}" for s, c in zip(strata, clusters, strict=True)])
    cluster_of_all, uniques = pd.factorize(keys)
    stratum_of_cluster = pd.factorize(pd.Series([key.split("\x1f", 1)[0] for key in uniques]))[0]
    counts = np.bincount(stratum_of_cluster)
    if np.any(counts < 2):
        raise NotComputedError("design_invalid")
    cluster_of_row = cluster_of_all[: len(design.weight)]
    in_subset = np.zeros(len(uniques), dtype=bool)
    in_subset[cluster_of_row] = True
    return cluster_of_row, stratum_of_cluster, in_subset


def _weighted_least_squares(x: np.ndarray, y: np.ndarray, w: np.ndarray):
    gram = x.T @ (x * w[:, None])
    beta = np.linalg.solve(gram, x.T @ (w * y))
    return beta, y - x @ beta


def _logistic_irls(x: np.ndarray, y: np.ndarray, w: np.ndarray):
    mu = (w * y + 0.5) / (w + 1)
    eta = np.log(mu / (1 - mu))
    beta = np.zeros(x.shape[1])
    for _ in range(_MAX_ITER):
        mu = 1 / (1 + np.exp(-eta))
        variance = np.clip(mu * (1 - mu), 1e-300, None)
        z = eta + (y - mu) / variance
        weights = w * variance
        updated = np.linalg.solve(x.T @ (x * weights[:, None]), x.T @ (weights * z))
        if np.max(np.abs(updated[1:])) > _SEPARATION_COEF:
            raise NotComputedError("separation")
        done = np.max(np.abs(updated - beta)) < _TOLERANCE
        beta = updated
        eta = x @ beta
        if done:
            break
    else:
        raise NotComputedError("not_converged")
    mu = 1 / (1 + np.exp(-eta))
    return beta, y - mu, w * mu * (1 - mu)


def _linearized(
    x: np.ndarray, w: np.ndarray, residual: np.ndarray, information: np.ndarray, design: Design
):
    """The covariance of the coefficients and the residual degrees of freedom."""
    cluster_of_row, stratum_of_cluster, in_subset = _group_indices(design)
    bread = np.linalg.inv(x.T @ (x * information[:, None]))
    influence = (x * (w * residual)[:, None]) @ bread
    totals = np.zeros((len(stratum_of_cluster), x.shape[1]))
    np.add.at(totals, cluster_of_row, influence)
    covariance = np.zeros((x.shape[1], x.shape[1]))
    for stratum in range(int(stratum_of_cluster.max()) + 1):
        block = totals[stratum_of_cluster == stratum]
        centred = block - block.mean(axis=0)
        covariance += len(block) / (len(block) - 1) * centred.T @ centred
    rank = int(np.linalg.matrix_rank(x))
    df = int(in_subset.sum()) - len(np.unique(stratum_of_cluster[in_subset])) + 1 - rank
    return covariance, df


def _fit(analysis: Analysis, metric: str, *, logistic: bool, event: bool) -> Estimate:
    view = _two_group_view(analysis) if metric in _TWO_GROUP_METRICS else analysis
    predictors = _design(view)
    n_rows = len(predictors.x)
    design = _design_of(view, n_rows)
    outcome = _outcome(view)
    if event:
        y = _event(view, outcome).to_numpy()
    else:
        if not _is_numeric(outcome):
            raise NotComputedError("levels")
        y = outcome.astype(float).to_numpy()
    x = np.column_stack([np.ones(n_rows), predictors.x.to_numpy()])
    if np.linalg.matrix_rank(x) < x.shape[1] or n_rows <= x.shape[1]:
        raise NotComputedError("too_few_rows" if n_rows <= x.shape[1] else "error")
    w = np.asarray(design.weight, dtype=float)
    try:
        if logistic:
            beta, residual, information = _logistic_irls(x, y, w)
        else:
            beta, residual = _weighted_least_squares(x, y, w)
            information = w
        covariance, df = _linearized(x, w, residual, information, design)
    except np.linalg.LinAlgError as error:
        raise NotComputedError("error") from error
    if df < 1:
        raise NotComputedError("design_invalid")
    se = math.sqrt(max(float(covariance[1, 1]), 0.0))
    if logistic and float(np.sqrt(np.max(np.diag(covariance)[1:]))) > _SEPARATION_SE:
        raise NotComputedError("separation")
    if not math.isfinite(se) or se <= 0:
        raise NotComputedError("error")
    value = float(beta[1])
    p_value = float(2 * stats.t.sf(abs(value / se), df))
    return _wald_estimate(
        metric,
        value,
        se,
        p_value,
        view,
        n_rows,
        df=float(df),
        min_cell=_smallest_cell(view, by_outcome=event),
    )


def linear_coefficient(
    x: np.ndarray, y: np.ndarray, design: Design, column: int
) -> tuple[float, float, int]:
    """The weighted least-squares coefficient ``column`` of ``x`` for ``y``, its linearized
    standard error and its degrees of freedom, as ``mean_difference`` gives them.

    Raises ``NotComputedError``: ``design_invalid`` for a design that does not describe the rows
    or leaves no degrees of freedom, ``error`` for a matrix that cannot be solved."""
    design = checked_design(design, len(x))
    w = np.asarray(design.weight, dtype=float)
    try:
        beta, residual = _weighted_least_squares(x, y, w)
        covariance, df = _linearized(x, w, residual, w, design)
    except np.linalg.LinAlgError as error:
        raise NotComputedError("error") from error
    if df < 1:
        raise NotComputedError("design_invalid")
    return float(beta[column]), math.sqrt(max(float(covariance[column, column]), 0.0)), int(df)


_TWO_GROUP_METRICS = {"mean_difference", "difference_of_proportions"}


@survey_family(AnalysisFamily.mean_difference)
def mean_difference(analysis: Analysis) -> Estimate:
    """The coefficient of the non-reference level of the exposure, outcome on a gaussian model."""
    return _fit(analysis, "mean_difference", logistic=False, event=False)


@survey_family(AnalysisFamily.two_proportion)
def two_proportion(analysis: Analysis) -> Estimate:
    """The difference of event proportions: the same model on the 0/1 event indicator."""
    return _fit(analysis, "difference_of_proportions", logistic=False, event=True)


@survey_family(AnalysisFamily.linear_regression)
def linear_regression(analysis: Analysis) -> Estimate:
    return _fit(analysis, "linear_coefficient", logistic=False, event=False)


@survey_family(AnalysisFamily.logistic_regression)
def logistic_regression(analysis: Analysis) -> Estimate:
    return _fit(analysis, "log_odds_ratio", logistic=True, event=True)
