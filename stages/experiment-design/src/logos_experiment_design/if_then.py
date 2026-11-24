"""The if-then tree of the plan: for each signal that code measures before the unseal, without any
estimate, the branch that the plan registers before the lock. The execution stage reads the tree,
runs the branch of a signal it measures and records which branch fired. Code writes every entry
from the settings; no model text enters the tree."""

from __future__ import annotations

from typing import Any

from logos_contract.handoff import BranchSignal

from logos_experiment_design.settings import ExperimentDesignSettings

REGISTERED, DEFERRED = "registered", "deferred"

#: The rule of the merge branch, stated in the plan so that it is fixed before any row is read.
MERGE_RULE = (
    "Every level of the exposure or of a categorical covariate with fewer rows than the threshold "
    "is merged with the other such levels into one level. When one level is that small, it is "
    "merged with the smallest other level. A merge that would leave fewer than two levels, or "
    "that would merge the reference level or the event level of the program, is not applied and "
    "is recorded as a deviation."
)

#: The rule of the separation branch, stated in the plan so that it is fixed before any row is read.
SEPARATION_RULE = (
    "A logistic regression of independent rows leaves out the rows of each level of a "
    "categorical covariate whose rows all hold one outcome level, on the exploration and the "
    "confirmation rows alike: that level's coefficient has no finite value, and the estimate of "
    "the exposure is the fit on the other rows, the value the maximum likelihood fit approaches. "
    "The result counts only the rows it used. A level of the exposure is never left out. "
    "When a fit still separates, every level of a categorical covariate with fewer rows than the "
    "threshold is merged with the other such levels into one level, and the program's family is "
    "fitted again. When one level is that small, it is merged with the smallest other level. The "
    "first level is the reference of the model and is not merged. A merge that would leave fewer "
    "than two levels is not applied. When the fit still does not compute, the declared fallback "
    "family runs."
)


def build(limits: ExperimentDesignSettings) -> list[dict[str, Any]]:
    """The tree: one entry per signal, with its threshold, branch, rule and status."""
    return [
        {
            "signal": BranchSignal.non_convergence.value,
            "measure": "a program does not converge or its data separate",
            "threshold": None,
            "branch": "fallback_family",
            "rule": "The fallback family that the program declares runs instead of its family.",
            "status": REGISTERED,
        },
        {
            "signal": BranchSignal.sparse_level.value,
            "measure": "rows of a level of the exposure or of a categorical covariate",
            "threshold": limits.branch_sparse_rows,
            "branch": "merge_levels",
            "rule": MERGE_RULE,
            "status": REGISTERED,
        },
        {
            "signal": BranchSignal.non_linearity.value,
            "measure": "a curved relation of the exposure and the outcome",
            "threshold": None,
            "branch": "spline_robustness",
            "rule": "The main analysis stays as it is; a spline analysis is registered as a "
            "robustness analysis.",
            "status": DEFERRED,
            "reason": "No code measures a curved relation without reading the outcome with the "
            "exposure, and the registry has no spline family, so the branch is deferred.",
        },
        {
            "signal": BranchSignal.row_count_drift.value,
            "measure": "the share by which the analysed rows differ from the planned rows",
            "threshold": limits.branch_row_tolerance,
            "branch": "rerun_power_then_send_back",
            "power_floor": limits.min_power,
            "rule": "The power of the design is computed again at the analysed rows. When it is "
            "below the power floor and the run is still blind, the stage goes back to the "
            "experiment design.",
            "status": REGISTERED,
        },
        {
            "signal": BranchSignal.missing_data.value,
            "measure": "the share of rows with a missing value in the variables of a program",
            "threshold": limits.branch_missing_share,
            "branch": "multiple_imputation",
            "rule": "A multiple imputation analysis of the missing data is registered.",
            "status": DEFERRED,
            "reason": "The multiple imputation branch is deferred; the run records the signal.",
        },
        {
            "signal": BranchSignal.linear_with_covariates.value,
            "measure": "the main program of a hypothesis is a linear regression with at least "
            "one covariate (a fact of the plan; no row is read)",
            "threshold": None,
            "branch": "freedman_lane",
            "rule": "The main analysis stays as it is; a Freedman-Lane permutation test of the "
            "exposure coefficient (residuals of the model without the exposure permuted, the t of "
            "the exposure compared) is computed as a robustness analysis. It changes no verdict.",
            "status": REGISTERED,
        },
        {
            "signal": BranchSignal.separation.value,
            "measure": "a fit separates on the levels of a categorical covariate",
            "threshold": limits.branch_sparse_rows,
            "branch": "merge_covariate_levels_refit",
            "rule": SEPARATION_RULE,
            "status": REGISTERED,
        },
    ]
