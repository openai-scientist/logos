"""Estimators of the regression families: linear, logistic, ordinal and multinomial regression.

Every model adjusts for the row's covariates (complete cases, categorical covariates as dummy
columns against the first level of the data card). The estimate belongs to the single exposure:
per one unit for a numeric exposure, the level other than ``reference_level`` minus the reference
for a two-level categorical one."""

from __future__ import annotations

import dataclasses
import math
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from logos_contract.artifacts import AnalysisFamily
from logos_contract.jobs import DiagnosticResult, Estimate
from scipy import optimize, special, stats
from statsmodels.discrete.discrete_model import Logit, MNLogit
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.tools.sm_exceptions import PerfectSeparationError

from logos_analysis.registry.contract import having
from logos_analysis.registry.core import CI_LEVEL, Analysis, NotComputedError, family

_HETEROSCEDASTICITY_P = 0.05
_VIF_LIMIT = 10.0
#: Perfectly collinear predictors have no finite factor; this value stands for it.
_VIF_CAP = 1e12
#: A standard error above this size shows a coefficient that no finite value fits.
_SEPARATION_SE = 100.0
#: A log odds coefficient this large puts a probability within 1e-9 of 0 or 1.
_SEPARATION_COEF = 20.0
_MAX_ITER = 200
_EXPOSURE = "exposure"
_CR1 = {"use_correction": True, "df_correction": True}
#: Fewer units than this make a cluster-robust interval unreliable (Cameron and Miller 2015).
FEW_CLUSTERS = 30
#: The families that cluster their standard errors by a repeated unit: the contract families
#: that cluster, plus mean_difference.
CLUSTER_FAMILIES = having(lambda c: c.clusters) | {AnalysisFamily.mean_difference}
#: The name of the clustered method: the CR1 factor G / (G - 1) * (n - 1) / (n - k).
CLUSTER_METHOD = "cluster_cr1"


class ConstantCovariateError(NotComputedError):
    """A covariate has one value in the rows of the analysis, so it adjusts for nothing while the
    plan says it is adjusted for. ``columns`` names every such covariate."""

    def __init__(self, columns: list[str]) -> None:
        super().__init__("design_invalid")
        self.columns = columns


def constant_covariates(analysis: Analysis) -> list[str]:
    """The covariates of the row that hold one value in the rows of the analysis."""
    return [
        name
        for name in analysis.row.covariates
        if name in analysis.frame.columns and analysis.frame[name].nunique() < 2
    ]


@dataclass(frozen=True)
class _Design:
    """The predictors of one analysis: the exposure columns first, then the covariates."""

    x: pd.DataFrame
    exposure_columns: list[str]
    #: How each variable entered the model, in column order (see ``fitted_design``).
    entries: tuple[dict[str, object], ...] = ()


def _is_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def _column(analysis: Analysis, name: str) -> pd.Series:
    if name not in analysis.frame.columns:
        raise NotComputedError("missing_variable")
    return analysis.frame[name]


def _ordered_levels(analysis: Analysis, name: str, series: pd.Series) -> list[str]:
    """The levels seen in the data, in the card's order; levels the card lacks come last."""
    seen = set(series.unique())
    card = [level for level in analysis.levels.get(name, []) if level in seen]
    return card + sorted(seen - set(card))


def _dummies(analysis: Analysis, name: str, series: pd.Series, prefix: str) -> pd.DataFrame:
    """One 0/1 column per level after the first (``prefix=level``), in the level order; the
    columns ``pd.get_dummies`` gives, built from the level codes at once."""
    levels = _ordered_levels(analysis, name, series)
    codes = pd.Categorical(series, categories=levels).codes
    values = np.zeros((len(codes), len(levels)), dtype=float)
    values[np.arange(len(codes))[codes >= 0], codes[codes >= 0]] = 1.0
    columns = [f"{prefix}={level}" for level in levels]
    return pd.DataFrame(values[:, 1:], index=series.index, columns=columns[1:])


def _design(analysis: Analysis, *, multi_level_exposure: bool = False) -> _Design:
    row = analysis.row
    if len(row.exposure) != 1 or len(row.outcome) != 1:
        raise NotComputedError("missing_variable")
    if analysis.frame.empty:
        raise NotComputedError("too_few_rows")
    exposure = _column(analysis, row.exposure[0])
    entries: list[dict[str, object]] = []
    if _is_numeric(exposure):
        columns = pd.DataFrame({_EXPOSURE: exposure.astype(float)})
        entries.append(_entry("exposure", row.exposure[0], "numeric", [], None))
    elif multi_level_exposure:
        columns = _dummies(analysis, row.exposure[0], exposure, _EXPOSURE)
        if columns.empty:
            raise NotComputedError("levels")
        entries.append(_indicator_entry("exposure", row.exposure[0], analysis, exposure))
    else:
        levels = sorted(exposure.unique())
        if len(levels) != 2 or row.reference_level not in levels:
            raise NotComputedError("levels")
        columns = pd.DataFrame({_EXPOSURE: (exposure != row.reference_level).astype(float)})
        other = [level for level in levels if level != row.reference_level]
        entries.append(
            _entry("exposure", row.exposure[0], "indicators", other, row.reference_level)
        )
    parts = [columns]
    constant: list[str] = []
    for name in row.covariates:
        covariate = _column(analysis, name)
        if covariate.nunique() < 2:
            constant.append(name)
            continue
        if _is_numeric(covariate):
            part = pd.DataFrame({f"cov:{name}": covariate.astype(float)})
            entries.append(_entry("covariate", name, "numeric", [], None))
        else:
            part = _dummies(analysis, name, covariate, f"cov:{name}")
            entries.append(_indicator_entry("covariate", name, analysis, covariate))
        parts.append(part)
    if constant:
        raise ConstantCovariateError(constant)
    return _Design(pd.concat(parts, axis=1), list(columns.columns), tuple(entries))


def _entry(
    role: str, variable: str, entry: str, levels: list[str], reference: str | None
) -> dict[str, object]:
    return {
        "role": role,
        "variable": variable,
        "entry": entry,
        "levels": levels,
        "reference": reference,
    }


def _indicator_entry(
    role: str, variable: str, analysis: Analysis, series: pd.Series
) -> dict[str, object]:
    """The indicator levels fitted and the level left out, which is the first level seen."""
    levels = _ordered_levels(analysis, variable, series)
    return _entry(role, variable, "indicators", levels[1:], levels[0])


def fitted_design(analysis: Analysis, family: AnalysisFamily) -> list[dict[str, object]] | None:
    """How each variable of the regression of ``family`` entered the fit: the exposure first, then
    the covariates in the plan's order. A ``numeric`` entry is one column; an ``indicators`` entry
    is one 0/1 column per fitted level against ``reference``. None for a family that fits no
    design, or when the rows give no design."""
    if family not in (
        AnalysisFamily.linear_regression,
        AnalysisFamily.logistic_regression,
        AnalysisFamily.ordinal_regression,
        AnalysisFamily.multinomial_regression,
    ):
        return None
    try:
        design = _design(
            analysis, multi_level_exposure=family == AnalysisFamily.multinomial_regression
        )
    except NotComputedError:
        return None
    return [dict(e) for e in design.entries]


def _event(analysis: Analysis, outcome: pd.Series) -> pd.Series:
    """1 where the outcome is the event level; the outcome must show exactly two levels."""
    event = analysis.row.event_level
    seen = set(outcome.unique())
    if _is_numeric(outcome) or event is None or len(seen) != 2 or event not in seen:
        raise NotComputedError("levels")
    return (outcome == event).astype(float)


def _outcome(analysis: Analysis) -> pd.Series:
    return _column(analysis, analysis.row.outcome[0])


def _check_finite(*numbers: float) -> None:
    if not all(math.isfinite(number) for number in numbers):
        raise NotComputedError("error")


def _interval(value: float, se: float, level: float, df: float | None) -> tuple[float, float]:
    if df is None:
        quantile = float(stats.norm.ppf(1 - (1 - level) / 2))
    else:
        quantile = float(stats.t.ppf(1 - (1 - level) / 2, df))
    return value - quantile * se, value + quantile * se


def _wald_estimate(
    metric: str,
    value: float,
    se: float,
    p_value: float,
    analysis: Analysis,
    n_used: int,
    df: float | None = None,
    min_cell: int | None = None,
) -> Estimate:
    _check_finite(value, se, p_value)
    low, high = _interval(value, se, CI_LEVEL, df)
    low90, high90 = _interval(value, se, 1 - 2 * analysis.row.alpha, df)
    return Estimate(
        metric=metric,
        value=value,
        ci_low=low,
        ci_high=high,
        ci90_low=low90,
        ci90_high=high90,
        p_value=float(min(max(p_value, 0.0), 1.0)),
        n_used=n_used,
        residual_df=None if df is None else int(df),
        min_cell=min_cell,
        se=se if se > 0 else None,
        df=None if df is None else float(df),
    )


def _smallest_cell(analysis: Analysis, *, by_outcome: bool) -> int | None:
    """The smallest count behind a categorical exposure: its level count, or with
    ``by_outcome`` its level x outcome-level cell (the smallest outcome level count for a
    numeric exposure). None for a numeric exposure when ``by_outcome`` is off."""
    exposure = _column(analysis, analysis.row.exposure[0])
    if not by_outcome:
        return None if _is_numeric(exposure) else int(exposure.value_counts().min())
    outcome = _outcome(analysis)
    if _is_numeric(exposure):
        return int(outcome.value_counts().min())
    return int(pd.crosstab(exposure, outcome).to_numpy().min())


def _vif(design: _Design) -> list[DiagnosticResult]:
    """The largest variance inflation factor, when the model has two predictors or more."""
    if design.x.shape[1] < 2:
        return []
    # The factors are the diagonal of the inverse correlation matrix of the predictors.
    centered = design.x.to_numpy(dtype=float)
    centered = centered - centered.mean(axis=0)
    norms = np.linalg.norm(centered, axis=0)
    varying = norms > 0
    if not varying.any():
        worst = _VIF_CAP
    else:
        scaled = centered[:, varying] / norms[varying]
        gram = scaled.T @ scaled
        # A predictor that is an exact combination of the others makes this matrix singular, and
        # inverting a singular matrix does not fail: it returns large numbers of either sign
        # instead. The smallest singular value says how close to singular the matrix is, so the
        # rank is read from it first and the inverse is only taken when it means something.
        singular = np.linalg.svd(gram, compute_uv=False)
        tolerance = float(singular[0]) * gram.shape[0] * np.finfo(float).eps
        if float(singular[-1]) <= tolerance:
            worst = _VIF_CAP
        else:
            try:
                worst = float(np.max(np.diag(np.linalg.inv(gram))))
            except np.linalg.LinAlgError:
                worst = _VIF_CAP
            if not math.isfinite(worst):
                worst = _VIF_CAP
            # By its definition the smallest inflation is one, reached when a predictor shares
            # nothing with the others, as in a balanced factorial design. Rounding puts such an
            # inverse a hair below one; the rank check above already caught a matrix too near
            # singular to invert, so what is left below one is one.
            worst = max(worst, 1.0)
    worst = min(worst, _VIF_CAP)
    return [DiagnosticResult(check="vif_above_10", value=worst, bad=worst > _VIF_LIMIT)]


def _converged(result) -> bool:
    return bool(getattr(result, "mle_retvals", {}).get("converged", True))


def _fit_quietly(fit):
    """Run a model fit; a library failure to fit becomes a NotComputedError."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return fit()
        except PerfectSeparationError as error:
            raise NotComputedError("separation") from error
        except np.linalg.LinAlgError as error:
            raise NotComputedError("error") from error


def _convergence(fit_result_or_error: NotComputedError | None) -> DiagnosticResult:
    bad = fit_result_or_error is not None and fit_result_or_error.reason == "not_converged"
    return DiagnosticResult(check="not_converged", bad=bad)


# cluster-robust standard errors by a repeated unit


def cluster_groups(analysis: Analysis) -> np.ndarray | None:
    """The number of the unit of each row when the standard errors are clustered by unit: the
    analysis names a unit and at least one unit has two rows among the rows used (no survey
    design applies). None for independent rows. ``too_few_rows`` when all rows are one unit."""
    units = analysis.units
    if units is None or analysis.design is not None or len(units) != len(analysis.frame):
        return None
    if len(np.unique(units)) < 2:
        raise NotComputedError("too_few_rows")
    return units


def se_method(analysis: Analysis, name: AnalysisFamily | None = None) -> str:
    """How the family's standard errors are computed on this analysis: ``cluster_cr1`` for a
    regression family on rows of a repeated unit, ``hc3`` for a linear regression on independent
    rows, ``design`` under a survey design, ``model`` for the other families (their own standard
    error or test)."""
    chosen = name or analysis.row.family
    if analysis.design is not None:
        return "design"
    if chosen not in CLUSTER_FAMILIES:
        return "model"
    try:
        clustered = cluster_groups(analysis) is not None
    except NotComputedError:
        clustered = True
    if clustered:
        return CLUSTER_METHOD
    return "hc3" if chosen == AnalysisFamily.linear_regression else "model"


def cluster_diagnostics(analysis: Analysis) -> list[DiagnosticResult]:
    """The unit count check of a family that clusters without a model of its own: nothing for
    independent rows."""
    try:
        return _few_clusters(cluster_groups(analysis))
    except NotComputedError:
        return []


def clustered_difference(
    analysis: Analysis, outcome: np.ndarray, other: np.ndarray, groups: np.ndarray
) -> Estimate:
    """The difference of the group means of rows that repeat a unit: ``other`` marks the rows of
    the non-reference group and ``groups`` numbers the units.

    It is the coefficient of the group indicator in a least-squares fit of the outcome, with
    standard errors clustered by unit (CR1) and a t reference on the units - 1 degrees of freedom
    (Cameron and Miller 2015). The metric is the one of the independent-rows estimate,
    ``mean_difference``."""
    sizes = (int(other.sum()), int((~other).sum()))
    if min(sizes) < 2:
        raise NotComputedError("too_few_rows")
    exog = np.column_stack([np.ones(len(other)), other.astype(float)])
    result = _fit_quietly(
        lambda: OLS(outcome, exog).fit(
            cov_type="cluster", cov_kwds={"groups": groups, **_CR1}, use_t=True
        )
    )
    return _wald_estimate(
        "mean_difference",
        float(result.params[1]),
        float(result.bse[1]),
        float(result.pvalues[1]),
        analysis,
        int(result.nobs),
        df=float(len(np.unique(groups)) - 1),
        min_cell=min(sizes),
    )


def _few_clusters(groups: np.ndarray | None) -> list[DiagnosticResult]:
    """The count of units when the interval is clustered; bad when it is below ``FEW_CLUSTERS``."""
    if groups is None:
        return []
    count = len(np.unique(groups))
    return [DiagnosticResult(check="few_clusters", value=float(count), bad=count < FEW_CLUSTERS)]


# linear_regression


def _ols(analysis: Analysis):
    if "ols" not in analysis.fits:
        analysis.fits["ols"] = _fit_ols(analysis)
    return analysis.fits["ols"]


def _fit_ols(analysis: Analysis):
    design = _design(analysis)
    outcome = _outcome(analysis)
    if not _is_numeric(outcome):
        raise NotComputedError("levels")
    exog = np.column_stack([np.ones(len(design.x)), design.x.to_numpy()])
    # the rank never exceeds the columns, so with more rows than columns a residual is left; the
    # rank, a decomposition of the whole matrix, is needed only when the rows do not exceed them
    if len(outcome) <= exog.shape[1] and len(outcome) - np.linalg.matrix_rank(exog) < 1:
        raise NotComputedError("too_few_rows")
    groups = cluster_groups(analysis)
    model = OLS(outcome.astype(float).to_numpy(), exog)
    if groups is None:
        result = _fit_quietly(lambda: model.fit(cov_type="HC3", use_t=True))
    else:
        result = _fit_quietly(
            lambda: model.fit(
                cov_type="cluster",
                cov_kwds={"groups": groups, **_CR1},
                use_t=True,
            )
        )
    return design, exog, result


def _diagnose_linear(analysis: Analysis) -> list[DiagnosticResult]:
    try:
        design, exog, result = _ols(analysis)
    except NotComputedError:
        return []
    p_value = float(het_breuschpagan(result.resid, exog)[1])
    checks = [
        DiagnosticResult(
            check="heteroscedasticity", value=p_value, bad=p_value < _HETEROSCEDASTICITY_P
        )
    ]
    return checks + _vif(design) + _few_clusters(cluster_groups(analysis))


@family(AnalysisFamily.linear_regression, p_kind="symmetric", diagnose=_diagnose_linear)
def linear_regression(analysis: Analysis) -> Estimate:
    """The OLS coefficient of the exposure with HC3 standard errors and a t reference. Rows of a
    repeated unit use standard errors clustered by unit (CR1) and a t reference on the units - 1
    degrees of freedom (Cameron and Miller 2015)."""
    _, _, result = _ols(analysis)
    groups = cluster_groups(analysis)
    df = float(result.df_resid) if groups is None else float(len(np.unique(groups)) - 1)
    return _wald_estimate(
        "linear_coefficient",
        float(result.params[1]),
        float(result.bse[1]),
        float(result.pvalues[1]),
        analysis,
        int(result.nobs),
        df=df,
        min_cell=_smallest_cell(analysis, by_outcome=False),
    )


def exposure_t(analysis: Analysis) -> float:
    """The t of the exposure coefficient that ``linear_regression`` reports on ``analysis`` (HC3,
    or CR1 by a repeated unit), computed for that coefficient alone: one pseudo-inverse of the
    design, the leverages and the residuals, with no covariance matrix of the other coefficients.
    It is the statistic a permutation test of the exposure needs, and the p of the family is the
    same function of it on every permutation (the degrees of freedom do not move). Not for a
    survey design."""
    design = _design(analysis)
    outcome = _outcome(analysis)
    if not _is_numeric(outcome):
        raise NotComputedError("levels")
    exog = np.column_stack([np.ones(len(design.x)), design.x.to_numpy()])
    y = outcome.astype(float).to_numpy()
    try:
        pinv = np.linalg.pinv(exog, rcond=1e-15)
    except np.linalg.LinAlgError as error:
        raise NotComputedError("error") from error
    beta = pinv[1] @ y
    resid = y - exog @ (pinv @ y)
    groups = cluster_groups(analysis)
    if groups is None:
        leverage = np.einsum("ij,ji->i", exog, pinv)
        with np.errstate(divide="ignore", invalid="ignore"):
            variance = float(np.sum(pinv[1] ** 2 * resid**2 / (1 - leverage) ** 2))
    else:
        _, codes = np.unique(groups, return_inverse=True)
        count, (n, k) = int(codes.max()) + 1, exog.shape
        score = np.bincount(codes, weights=pinv[1] * resid, minlength=count)
        variance = float(count / (count - 1) * (n - 1) / (n - k) * np.sum(score**2))
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(beta / np.sqrt(variance))


# logistic_regression


def _logit(analysis: Analysis):
    if "logit" not in analysis.fits:
        analysis.fits["logit"] = _fit_logit(analysis)
    return analysis.fits["logit"]


def informative_rows(analysis: Analysis) -> Analysis:
    """The analysis without the rows of each level of a categorical covariate whose rows all hold
    one outcome level, again until no such level is left.

    Such a level separates: its coefficient has no finite value, and the likelihood of its rows
    goes to its largest value whatever the other coefficients are. So the maximum likelihood
    estimate of every other coefficient, the exposure's included, is the fit on the other rows,
    the value ``glm`` approaches. A level of the exposure is never removed: an exposure that
    separates has no estimate. Removing a covariate's every level but one, or every row, leaves
    nothing to fit: ``separation``."""
    if "logit_rows" in analysis.fits:
        return analysis.fits["logit_rows"]
    events = _event(analysis, _outcome(analysis)).to_numpy(dtype=float)
    frame = analysis.frame
    keep = np.ones(len(frame), dtype=bool)
    categorical = [
        name
        for name in analysis.row.covariates
        if name in frame.columns and not _is_numeric(frame[name])
    ]
    coded = [pd.factorize(frame[name])[0] for name in categorical]
    while True:
        single = np.zeros(len(frame), dtype=bool)
        for codes in coded:
            # a missing cell (code -1) belongs to no level, as in a group-by
            level = codes >= 0
            size = int(codes.max()) + 1 if len(codes) else 0
            used = keep & level
            rows = np.bincount(codes[used], minlength=size)
            hits = np.bincount(codes[used], weights=events[used], minlength=size)
            one = (rows > 0) & ((hits == 0) | (hits == rows))
            single[level] |= one[codes[level]]
        if not (single & keep).any():
            break
        keep &= ~single
    if keep.all():
        kept = analysis
    else:
        used = frame[keep]
        if used.empty or any(used[name].nunique() < 2 for name in categorical):
            raise NotComputedError("separation")
        units = analysis.units
        kept = dataclasses.replace(
            analysis,
            frame=used.reset_index(drop=True),
            units=None if units is None else units[keep],
        )
    analysis.fits["logit_rows"] = kept
    return kept


def _fit_logit(analysis: Analysis):
    analysis = informative_rows(analysis)
    design = _design(analysis)
    event = _event(analysis, _outcome(analysis))
    exog = np.column_stack([np.ones(len(design.x)), design.x.to_numpy()])
    groups = cluster_groups(analysis)
    cov = {} if groups is None else {"cov_type": "cluster", "cov_kwds": {"groups": groups, **_CR1}}
    # the rank check, a decomposition of the whole matrix, sets only the degrees of freedom of
    # the model, which neither the Wald test, the covariance nor any reader of the fit uses
    result = _fit_quietly(
        lambda: Logit(event.to_numpy(), exog, check_rank=False).fit(
            method="newton", maxiter=_MAX_ITER, disp=0, **cov
        )
    )
    # the slopes only: the intercept of an uncentred covariate (a year) is far from zero
    largest_coefficient = float(np.max(np.abs(result.params[1:])))
    if float(np.max(result.bse[1:])) > _SEPARATION_SE or largest_coefficient > _SEPARATION_COEF:
        raise NotComputedError("separation")
    if not _converged(result):
        raise NotComputedError("not_converged")
    return design, result


def _diagnose_logistic(analysis: Analysis) -> list[DiagnosticResult]:
    try:
        design, result = _logit(analysis)
    except NotComputedError as failure:
        if failure.reason in ("separation", "not_converged"):
            return [
                DiagnosticResult(check="separation", bad=failure.reason == "separation"),
                _convergence(failure),
            ]
        return []
    # The size of the largest standard error shows how close the fit is to separation.
    return [
        DiagnosticResult(check="separation", value=float(np.max(result.bse)), bad=False),
        _convergence(None),
        *_vif(design),
        *_few_clusters(cluster_groups(informative_rows(analysis))),
    ]


#: The metric a plan asks of a logistic regression to read its average marginal effect: the risk
#: difference standardized over the analysed rows (g-computation), not the conditional odds ratio.
STANDARDIZED_RD = "standardized_risk_difference"


@family(AnalysisFamily.logistic_regression, p_kind="symmetric", diagnose=_diagnose_logistic)
def logistic_regression(analysis: Analysis) -> Estimate:
    """The log odds ratio of the event level per exposure step, with Wald interval and test. Rows
    of a repeated unit use standard errors clustered by unit (CR1). The rows of a covariate level
    that holds one outcome level are left out (``informative_rows``); ``n_used`` counts the rest.
    A row whose ``metric`` is ``standardized_risk_difference`` asks for the average marginal effect
    of the exposure instead (``marginal.average_marginal_effect``): the standardized risk
    difference with its delta-method interval, on the same fitted model."""
    if analysis.row.metric == STANDARDIZED_RD:
        from logos_analysis.marginal import average_marginal_effect

        effect = average_marginal_effect(analysis)
        return _wald_estimate(
            STANDARDIZED_RD,
            effect.value,
            effect.se,
            effect.p_value,
            analysis,
            effect.n_used,
            min_cell=_smallest_cell(informative_rows(analysis), by_outcome=True),
        )
    _, result = _logit(analysis)
    return _wald_estimate(
        "log_odds_ratio",
        float(result.params[1]),
        float(result.bse[1]),
        float(result.pvalues[1]),
        analysis,
        int(result.nobs),
        min_cell=_smallest_cell(informative_rows(analysis), by_outcome=True),
    )


# ordinal_regression


@dataclass(frozen=True)
class _OrdinalFit:
    """A fitted proportional-odds model: the slopes, then the threshold parameters."""

    params: pd.Series
    bse: pd.Series
    pvalues: pd.Series
    nobs: int
    mle_retvals: dict[str, bool]


def _cumulative_logit_nll(theta: np.ndarray, x: np.ndarray, codes: np.ndarray, levels: int):
    """The negative log likelihood and its gradient. The first threshold parameter is the
    first cut; each later one is the log of the gap to the cut before it."""
    slopes, steps = theta[: x.shape[1]], theta[x.shape[1] :]
    cuts = np.concatenate([[steps[0]], steps[0] + np.cumsum(np.exp(steps[1:]))])
    edges = np.concatenate([[-np.inf], cuts, [np.inf]])
    eta = x @ slopes
    upper = special.expit(edges[codes + 1] - eta)
    lower = special.expit(edges[codes] - eta)
    prob = np.clip(upper - lower, 1e-300, None)
    upper_density = upper * (1 - upper)
    lower_density = lower * (1 - lower)
    d_eta = -(upper_density - lower_density) / prob
    d_cut = np.zeros(levels - 1)
    np.add.at(
        d_cut,
        np.minimum(codes, levels - 2),
        np.where(codes < levels - 1, upper_density / prob, 0.0),
    )
    np.add.at(d_cut, np.maximum(codes - 1, 0), np.where(codes > 0, -lower_density / prob, 0.0))
    d_steps = np.empty(levels - 1)
    d_steps[0] = d_cut.sum()
    d_steps[1:] = np.cumsum(d_cut[::-1])[::-1][1:] * np.exp(steps[1:])
    return -np.log(prob).sum(), -np.concatenate([x.T @ d_eta, d_steps])


def _fit_cumulative_logit(x: pd.DataFrame, codes: np.ndarray) -> _OrdinalFit:
    """Fit by BFGS on the analytic gradient. The covariance is the inverse of the Hessian
    taken by central differences of that gradient; a covariance that is not finite and
    positive definite counts as a fit that did not converge."""
    matrix = x.to_numpy(dtype=float)
    levels = int(codes.max()) + 1
    cut_logits = special.logit(np.bincount(codes, minlength=levels).cumsum()[:-1] / len(codes))
    start = np.concatenate(
        [np.zeros(matrix.shape[1]), [cut_logits[0]], np.log(np.maximum(np.diff(cut_logits), 1e-3))]
    )
    args = (matrix, codes, levels)

    def mean_nll(theta: np.ndarray):
        value, gradient = _cumulative_logit_nll(theta, *args)
        return value / len(codes), gradient / len(codes)

    # The tolerance applies to the mean log likelihood, as in the statsmodels fit.
    fit = optimize.minimize(
        mean_nll, start, jac=True, method="BFGS", options={"gtol": 1e-6, "maxiter": 1000}
    )
    theta = fit.x
    hessian = np.empty((len(theta), len(theta)))
    for i in range(len(theta)):
        step = 1e-5 * (1 + abs(theta[i]))
        up, down = theta.copy(), theta.copy()
        up[i] += step
        down[i] -= step
        hessian[i] = (
            _cumulative_logit_nll(up, *args)[1] - _cumulative_logit_nll(down, *args)[1]
        ) / (2 * step)
    hessian = (hessian + hessian.T) / 2
    converged = bool(fit.success) and bool(np.all(np.isfinite(hessian)))
    covariance = np.full_like(hessian, np.nan)
    if converged:
        try:
            np.linalg.cholesky(hessian)
            covariance = np.linalg.inv(hessian)
        except np.linalg.LinAlgError:
            converged = False
    se = np.sqrt(np.diag(covariance))
    converged = converged and bool(np.all(np.isfinite(se)))
    names = [*x.columns, *(f"{i}/{i + 1}" for i in range(levels - 1))]
    return _OrdinalFit(
        params=pd.Series(theta, index=names),
        bse=pd.Series(se, index=names),
        pvalues=pd.Series(2 * stats.norm.sf(np.abs(theta / se)), index=names),
        nobs=len(codes),
        mle_retvals={"converged": converged},
    )


def _ordered(analysis: Analysis):
    design = _design(analysis)
    outcome = _outcome(analysis)
    order = analysis.levels.get(analysis.row.outcome[0], [])
    seen = set(outcome.unique())
    if _is_numeric(outcome) or not seen <= set(order) or len(seen) < 2:
        raise NotComputedError("levels")
    levels = [level for level in order if level in seen]
    codes = pd.Categorical(outcome, categories=levels, ordered=True).codes.astype(np.intp)
    result = _fit_quietly(lambda: _fit_cumulative_logit(design.x, codes))
    if not _converged(result):
        raise NotComputedError("not_converged")
    return design, result


def _diagnose_ordinal(analysis: Analysis) -> list[DiagnosticResult]:
    try:
        design, _ = _ordered(analysis)
    except NotComputedError as failure:
        return [_convergence(failure)] if failure.reason == "not_converged" else []
    return [_convergence(None), *_vif(design)]


@family(AnalysisFamily.ordinal_regression, p_kind="symmetric", diagnose=_diagnose_ordinal)
def ordinal_regression(analysis: Analysis) -> Estimate:
    """The proportional-odds log odds ratio: positive when higher categories become likelier."""
    _, result = _ordered(analysis)
    return _wald_estimate(
        "log_odds_ratio",
        float(result.params[_EXPOSURE]),
        float(result.bse[_EXPOSURE]),
        float(result.pvalues[_EXPOSURE]),
        analysis,
        int(result.nobs),
        min_cell=_smallest_cell(analysis, by_outcome=True),
    )


# multinomial_regression


def _multinomial_fit(outcome: pd.Series, x: pd.DataFrame):
    codes = pd.Categorical(outcome).codes
    exog = np.column_stack([np.ones(len(x)), x.to_numpy()])
    result = _fit_quietly(
        lambda: MNLogit(codes, exog).fit(method="newton", maxiter=_MAX_ITER, disp=0)
    )
    if not _converged(result):
        raise NotComputedError("not_converged")
    return result


def _multinomial(analysis: Analysis):
    design = _design(analysis, multi_level_exposure=True)
    outcome = _outcome(analysis)
    if _is_numeric(outcome) or outcome.nunique() < 3:
        raise NotComputedError("levels")
    covariates = design.x.drop(columns=design.exposure_columns)
    return design, _multinomial_fit(outcome, design.x), _multinomial_fit(outcome, covariates)


def _diagnose_multinomial(analysis: Analysis) -> list[DiagnosticResult]:
    try:
        design, _, _ = _multinomial(analysis)
    except NotComputedError as failure:
        return [_convergence(failure)] if failure.reason == "not_converged" else []
    return [_convergence(None), *_vif(design)]


@family(AnalysisFamily.multinomial_regression, p_kind="omnibus", diagnose=_diagnose_multinomial)
def multinomial_regression(analysis: Analysis) -> Estimate:
    """The likelihood-ratio statistic of the exposure; with no interval, the bounds equal it."""
    _, full, reduced = _multinomial(analysis)
    statistic = max(2 * float(full.llf - reduced.llf), 0.0)
    df = int(full.params.size - reduced.params.size)
    p_value = float(stats.chi2.sf(statistic, df))
    _check_finite(statistic, p_value)
    return Estimate(
        metric="likelihood_ratio",
        value=statistic,
        ci_low=statistic,
        ci_high=statistic,
        ci90_low=statistic,
        ci90_high=statistic,
        p_value=p_value,
        n_used=int(full.nobs),
        min_cell=_smallest_cell(analysis, by_outcome=True),
    )
