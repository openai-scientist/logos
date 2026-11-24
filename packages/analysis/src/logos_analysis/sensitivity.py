"""How strong an unmeasured confounder would have to be to change a main result, measured against
the covariates the program adjusts for. No verdict reads it; a grade may read the identification
word a stage derives from its robustness value and benchmark bounds.

Two pieces, split by what they need:

- ``unmeasured_confounding`` needs the analysed rows, so it runs where the estimate is computed and
  its answer travels with the estimate: for a linear regression the robustness values of Cinelli
  and Hazlett, "Making sense of sensitivity" (2020), and the bounds of each measured covariate used
  as a benchmark (``sensemakr`` of R: ``robustness_value``, ``ovb_bounds``); for a linear or
  logistic regression the interval of the exposure without each covariate in turn.
- ``confounding_block`` needs only those numbers: it turns them, once the result is released, into
  the block of the student report, adding the observed-covariate E-value of McGowan and Greevy
  (2020) from ``logos_analysis.confounding``.

The robustness value and the bounds read the t statistic and the standard error of the estimate
the program reports (HC3 for independent rows), so the sensitivity and the verdict speak about the
same statistic; ``sensemakr`` takes the classical standard error, and the formulas accept any
standard error with the same degrees of freedom. The classical fit is kept as ``robust=False``, the
form the R reference tests. The formulas were compared with PySensemakr (nlapier2/PySensemakr) and
are tested against ``sensemakr`` 0.1.6 and ``tipr`` 1.0.2 of R.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from logos_contract.artifacts import AnalysisFamily
from scipy import stats

from logos_analysis.confounding import observed_covariate_evalue
from logos_analysis.registry import CI_LEVEL, Analysis, NotComputedError, estimate
from logos_analysis.registry.contract import having
from logos_analysis.registry.regression import (
    _design,
    _is_numeric,
    _ols,
    _outcome,
    cluster_groups,
)

NOT_COMPUTED = "not_computed"
COMPUTED = "computed"
#: The claim types the block is read for; a prediction claim has no exposure to confound.
_READ_CLAIMS = ("association", "causal")
#: The benchmark strengths: the unmeasured confounder is as strong as the covariate (kd = ky = 1).
_KD = 1.0
_KY = 1.0
#: The families whose benchmark refits the model without each covariate: the contract families
#: that adjust for covariates.
_FITTED_FAMILIES = having(lambda c: c.adjusts)


def robustness_value(t_statistic: float, dof: int, q: float = 1.0, alpha: float = 0.05) -> float:
    """The robustness value RV_q (``alpha`` 1) or RV_q,alpha: the share of the residual variance of
    both the exposure and the outcome that a confounder must explain to cut the estimate by the
    fraction ``q`` (and to make it insignificant at ``alpha``)."""
    fq = q * abs(t_statistic) / math.sqrt(dof)
    f_crit = abs(stats.t.ppf(alpha / 2, dof - 1)) / math.sqrt(dof - 1)
    fqa = fq - f_crit
    if fqa <= 0:
        return 0.0
    if fq * f_crit > 1:  # the constraint of the confounder's own variance does not bind
        return (fq**2 - f_crit**2) / (1 + fq**2)
    return 2 / (1 + math.sqrt(1 + 4 / fqa**2))


@dataclasses.dataclass(frozen=True)
class Bound:
    """The exposure coefficient after a confounder of the given partial R2 is accounted for."""

    r2dz_x: float
    r2yz_dx: float
    adjusted_estimate: float
    adjusted_se: float
    adjusted_lower: float
    adjusted_upper: float


def benchmark_bound(
    estimate_: float,
    se: float,
    dof: int,
    r2dxj_x: float,
    r2yxj_dx: float,
    kd: float = _KD,
    ky: float = _KY,
    alpha: float = 1 - CI_LEVEL,
) -> Bound:
    """The bound of a confounder ``kd`` times as strong with the exposure and ``ky`` times as
    strong with the outcome as a measured covariate whose partial R2 with the exposure (given the
    other covariates) is ``r2dxj_x`` and with the outcome (given the exposure and the other
    covariates) is ``r2yxj_dx``. Raises ``ValueError`` when no such confounder can exist."""
    r2dz_x = kd * r2dxj_x / (1 - r2dxj_x)
    if r2dz_x >= 1:
        raise ValueError("the covariate explains too much of the exposure to be matched")
    r2zxj_xd = kd * r2dxj_x**2 / ((1 - kd * r2dxj_x) * (1 - r2dxj_x))
    if r2zxj_xd >= 1:
        raise ValueError("the covariate explains too much of the exposure to be matched")
    r2yz_dx = ((math.sqrt(ky) + math.sqrt(r2zxj_xd)) / math.sqrt(1 - r2zxj_xd)) ** 2 * (
        r2yxj_dx / (1 - r2yxj_dx)
    )
    if r2yz_dx >= 1:
        # ``sensemakr`` warns and sets it to 1, which leaves a bound with no standard error: a
        # confounder as strong as the covariate would have to explain all the outcome's variance.
        raise ValueError(
            "a confounder as strong as this covariate would have to explain all the residual "
            "variance of the outcome, so the bound is not given; try a weaker benchmark"
        )
    bias = math.sqrt(r2yz_dx * r2dz_x / (1 - r2dz_x)) * se * math.sqrt(dof)
    adjusted = math.copysign(1.0, estimate_) * (abs(estimate_) - bias)
    adjusted_se = math.sqrt((1 - r2yz_dx) / (1 - r2dz_x)) * se * math.sqrt(dof / (dof - 1))
    reach = float(stats.t.ppf(1 - alpha / 2, dof)) * adjusted_se
    return Bound(r2dz_x, r2yz_dx, adjusted, adjusted_se, adjusted - reach, adjusted + reach)


def _rss(y: np.ndarray, x: np.ndarray) -> float:
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    return float(np.sum((y - x @ beta) ** 2))


def _partial_r2(y: np.ndarray, x: np.ndarray, columns: Sequence[int]) -> float:
    """The share of the residual variance of ``y`` after the other columns of ``x`` that the
    ``columns`` explain (the partial R2 of a group of regressors)."""
    kept = [i for i in range(x.shape[1]) if i not in set(columns)]
    restricted = _rss(y, x[:, kept])
    return (restricted - _rss(y, x)) / restricted if restricted > 0 else 0.0


def _covariate_columns(analysis: Analysis) -> dict[str, list[str]]:
    """The design columns that each covariate owns: one for a number, one per non-base level for
    a categorical covariate."""
    owned: dict[str, list[str]] = {}
    for name in analysis.row.covariates:
        alone = dataclasses.replace(
            analysis, row=analysis.row.model_copy(update={"covariates": [name]})
        )
        design = _design(alone)
        owned[name] = list(design.x.columns[len(design.exposure_columns) :])
    return owned


def _linear(analysis: Analysis, robust: bool = True) -> dict[str, Any]:
    """The robustness values and benchmark bounds of the exposure coefficient of the OLS fit of
    the row, with the standard error the estimate of the program has (HC3), or the classical one
    when ``robust`` is False. ``{"gap": reason}`` when they cannot be given."""
    if analysis.design is not None:
        return {"gap": "the rows carry a survey design, which the robustness value does not read"}
    if robust and cluster_groups(analysis) is not None:
        return {
            "gap": "the rows repeat a unit, so the estimate has cluster-robust standard errors, "
            "which the robustness value does not read"
        }
    design = _design(analysis)
    outcome = _outcome(analysis)
    if not _is_numeric(outcome):
        return {"gap": "the outcome is not a number"}
    y = outcome.astype(float).to_numpy()
    x = design.x.to_numpy(dtype=float)
    full = np.column_stack([np.ones(len(y)), x])
    dof = len(y) - int(np.linalg.matrix_rank(full))
    if dof < 2:
        return {"gap": "too few rows beyond the model's parameters"}
    beta = np.linalg.lstsq(full, y, rcond=None)[0]
    if robust:
        se = float(_ols(analysis)[2].bse[1])
    else:
        sigma2 = _rss(y, full) / dof
        se = math.sqrt(sigma2 * float(np.linalg.pinv(full.T @ full)[1, 1]))
    if not se > 0:
        return {"gap": "the standard error of the exposure is zero"}
    value = float(beta[1])
    t_statistic = value / se
    found: dict[str, Any] = {
        "estimate": value,
        "se": se,
        "dof": dof,
        "t": t_statistic,
        "partial_r2": t_statistic**2 / (t_statistic**2 + dof),
        "rv_q": robustness_value(t_statistic, dof, alpha=1.0),
        "rv_qa": robustness_value(t_statistic, dof, alpha=1 - CI_LEVEL),
        "bounds": [],
    }
    owned = _covariate_columns(analysis)
    names = list(design.x.columns)
    exposure_at = 1  # the intercept comes first
    treatment_x = np.column_stack([full[:, 0], full[:, exposure_at + 1 :]])
    for covariate, columns in owned.items():
        at_full = [1 + names.index(c) for c in columns]
        at_treatment = [i - 1 for i in at_full]  # the treatment model has no exposure column
        r2yxj_dx = _partial_r2(y, full, at_full)
        r2dxj_x = _partial_r2(full[:, exposure_at], treatment_x, at_treatment)
        try:
            bound = benchmark_bound(value, se, dof, r2dxj_x, r2yxj_dx)
        except (ValueError, ZeroDivisionError) as error:
            found["bounds"].append({"covariate": covariate, "gap": str(error)})
            continue
        sign_kept = math.copysign(1.0, value) * bound.adjusted_estimate
        found["bounds"].append(
            {
                "covariate": covariate,
                **dataclasses.asdict(bound),
                "reaches_zero": sign_kept <= 0,
                "ci_includes_zero": bound.adjusted_lower <= 0 <= bound.adjusted_upper,
            }
        )
    computed = [b for b in found["bounds"] if "gap" not in b]
    if computed:
        found["largest"] = min(
            computed, key=lambda b: math.copysign(1.0, value) * b["adjusted_estimate"]
        )["covariate"]
    return found


def _without_each(analysis: Analysis, family: AnalysisFamily) -> list[dict[str, Any]]:
    """The estimate and interval of the exposure, as the registry computes them, without each
    covariate in turn (the covariates that stay are the row's others). ``left_out`` names the
    covariate taken out and ``kept`` the ones that stay; ``covariate`` is the same name as
    ``left_out`` and is kept for the readers that have it: it is the column that is *not* in the
    model of that fit."""
    fits: list[dict[str, Any]] = []
    for name in analysis.row.covariates:
        kept = [c for c in analysis.row.covariates if c != name]
        reduced = dataclasses.replace(
            analysis, row=analysis.row.model_copy(update={"covariates": kept})
        )
        try:
            found = estimate(reduced, family)
        except NotComputedError as error:
            fits.append(
                {
                    "covariate": name,
                    "left_out": name,
                    "gap": f"the model without it does not fit ({error.reason})",
                }
            )
            continue
        fits.append(
            {
                "covariate": name,
                "left_out": name,
                "kept": kept,
                "value": found.value,
                "ci_low": found.ci_low,
                "ci_high": found.ci_high,
            }
        )
    return fits


def _linear_part(analysis: Analysis, family: AnalysisFamily) -> dict[str, Any]:
    if family != AnalysisFamily.linear_regression:
        return {"gap": f"the robustness value is given for linear regression, not {family.value}"}
    try:
        return _linear(analysis)
    except NotComputedError as error:
        return {"gap": f"the model does not fit ({error.reason})"}


def unmeasured_confounding(analysis: Analysis, family: AnalysisFamily) -> dict[str, Any]:
    """The numbers of the sensitivity block that need the rows, for the main program that
    ``family`` computed: ``linear`` (robustness values and benchmark bounds, or a gap) and
    ``without`` (the interval of the exposure without each covariate, or a gap)."""
    if not analysis.row.covariates:
        without: dict[str, Any] = {
            "gap": "the program adjusts for no measured covariate, so there is nothing to benchmark"
        }
    elif family in _FITTED_FAMILIES:
        without = {"fits": _without_each(analysis, family)}
    else:
        without = {"gap": f"no benchmark is given for the {family.value} family"}
    return {"linear": _linear_part(analysis, family), "without": without}


def _not_computed(reason: str) -> dict[str, Any]:
    return {"status": NOT_COMPUTED, "reason": reason}


def _robustness(sealed: Mapping[str, Any]) -> dict[str, Any]:
    linear = sealed.get("linear") or {}
    if "gap" in linear or not linear:
        return _not_computed(linear.get("gap", "no linear result was recorded"))
    return {"status": COMPUTED, **linear}


def _benchmark_evalues(
    sealed: Mapping[str, Any],
    estimate_: Mapping[str, Any],
    outcome_sd: float | None,
    scale: float | None,
    rare: bool | None,
) -> dict[str, Any]:
    without = sealed.get("without") or {}
    if "gap" in without or "fits" not in without:
        return _not_computed(without.get("gap", "no fit without a covariate was recorded"))
    metric = estimate_.get("metric")
    if metric == "linear_coefficient":
        measure = "smd"
        if outcome_sd is None or not outcome_sd > 0:
            return _not_computed("the outcome has no positive standard deviation")
    elif metric == "log_odds_ratio":
        measure = "or"
        if rare is None:
            return _not_computed("the share of rows with the outcome event could not be read")
    else:
        return _not_computed(
            f"the benchmark is given for a coefficient and a log odds ratio, not {metric}"
        )
    if scale is None or not scale > 0:
        return _not_computed("the exposure contrast could not be read from the analysed rows")

    def limits(low: float, high: float) -> tuple[float, float]:
        if measure == "smd":
            return scale * low / outcome_sd, scale * high / outcome_sd  # type: ignore[operator]
        return math.exp(scale * low), math.exp(scale * high)

    low, high = limits(estimate_["ci_low"], estimate_["ci_high"])
    values: list[dict[str, Any]] = []
    for fit in without["fits"]:
        if "gap" in fit:
            values.append({"covariate": fit["covariate"], "gap": fit["gap"]})
            continue
        low_without, high_without = limits(fit["ci_low"], fit["ci_high"])
        try:
            found = observed_covariate_evalue(measure, low, high, low_without, high_without, rare)
        except ValueError as error:
            return _not_computed(str(error))
        values.append({"covariate": fit["covariate"], "evalue": found})
    computed = [v for v in values if "gap" not in v]
    if not computed:
        return _not_computed("no model without a covariate could be fitted")
    return {
        "status": COMPUTED,
        "measure": measure,
        "by_covariate": values,
        "largest": max(computed, key=lambda v: v["evalue"]),
    }


def confounding_block(
    sealed: Mapping[str, Any] | None,
    estimate_: Mapping[str, Any] | None,
    *,
    claim_type: str,
    outcome_sd: float | None,
    scale: float | None,
    rare: bool | None,
) -> dict[str, Any]:
    """The sensitivity block of one main verdict, from the released result.

    ``sealed`` is what ``unmeasured_confounding`` computed (None for a result that carries none),
    ``estimate_`` the program's estimate, ``scale`` the exposure contrast the estimate is read on
    and ``rare`` whether the outcome event is rare (log odds ratio). ``robustness`` and
    ``benchmark_evalue`` each give their numbers or ``not_computed`` with the reason; never a
    guessed number.
    """
    if claim_type not in _READ_CLAIMS:
        reason = (
            f"the claim is a {claim_type or 'unknown'} claim, "
            "so unmeasured confounding is not read for it"
        )
        gap = _not_computed(reason)
        return {"status": NOT_COMPUTED, "robustness": gap, "benchmark_evalue": gap}
    if not estimate_:
        gap = _not_computed("the program has no estimate")
        return {"status": NOT_COMPUTED, "robustness": gap, "benchmark_evalue": gap}
    if not sealed:
        gap = _not_computed("the result carries no sensitivity numbers")
        return {"status": NOT_COMPUTED, "robustness": gap, "benchmark_evalue": gap}
    robustness = _robustness(sealed)
    benchmark = _benchmark_evalues(sealed, estimate_, outcome_sd, scale, rare)
    computed = COMPUTED in (robustness["status"], benchmark["status"])
    return {
        "status": COMPUTED if computed else NOT_COMPUTED,
        "robustness": robustness,
        "benchmark_evalue": benchmark,
    }


__all__ = [
    "Bound",
    "benchmark_bound",
    "confounding_block",
    "robustness_value",
    "unmeasured_confounding",
]
