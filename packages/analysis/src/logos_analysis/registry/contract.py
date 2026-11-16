"""What an analysis family can do, written once and versioned.

A ``MethodContract`` holds the facts that code outside the estimator reads about a family: the
outcome levels it fits, the exposure it takes, whether it adjusts for covariates, clusters by a
repeated unit or has a design-based estimator, whether a program using it declares a fallback, the
metric of its estimate and what that metric measures, the bounds of the metric, how its p value is
computed, the diagnostics it returns, the claims it can serve and the R reference that tests it.

``version`` rises whenever the estimate, the diagnostics or one of these facts changes. A plan
records the version of each program's family when it is made; execution compares the recorded
version with the registry's and reports a difference as a deviation, not a failure. A test holds
each contract to its registry entry and to its R reference.

Only the families listed in ``CONTRACTS`` have a contract; a reader builds its set as the
contract families that have the fact plus the families it still names itself."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from logos_contract.artifacts import AnalysisFamily

from logos_analysis.registry.core import PKind

OutcomeLevel = Literal["scale", "ordinal", "nominal"]
ClaimType = Literal["association", "causal", "prediction"]


@dataclass(frozen=True)
class Exposure:
    """The exposures a family takes: a number (``scale``), exactly two groups (``two_level``) or
    three or more groups (``many_level``)."""

    scale: bool
    two_level: bool
    many_level: bool


@dataclass(frozen=True)
class MethodContract:
    version: int
    outcome_levels: tuple[OutcomeLevel, ...]
    exposure: Exposure
    #: Whether the estimate adjusts for the program's covariates.
    adjusts: bool
    #: Whether the standard errors are clustered by a repeated unit.
    clusters: bool
    #: Whether a design-based estimator exists for a data card with a survey design.
    survey: bool
    #: Whether the fit can fail to converge or to separate, so a program declares a fallback.
    needs_fallback: bool
    metric: str
    #: What the metric measures; a SESOI of the family is read on this scale.
    metric_words: str
    #: The (lower, upper) values no estimate reaches, or None for an unbounded metric.
    bounds: tuple[float, float] | None
    p_kind: PKind
    #: The check names the family's diagnose can return.
    diagnostics: tuple[str, ...]
    claim_types: tuple[ClaimType, ...]
    #: The R script that writes the reference values of the family, relative to the package root.
    reference: str


_REGRESSION_REFERENCE = "tests/fixtures/regression_reference.R"

CONTRACTS: dict[AnalysisFamily, MethodContract] = {
    AnalysisFamily.linear_regression: MethodContract(
        version=3,
        outcome_levels=("scale",),
        exposure=Exposure(scale=True, two_level=True, many_level=False),
        adjusts=True,
        clusters=True,
        survey=True,
        needs_fallback=False,
        metric="linear_coefficient",
        metric_words="the adjusted difference in outcome units",
        bounds=None,
        p_kind="symmetric",
        diagnostics=("heteroscedasticity", "vif_above_10", "few_clusters"),
        claim_types=("association", "causal", "prediction"),
        reference=_REGRESSION_REFERENCE,
    ),
    AnalysisFamily.logistic_regression: MethodContract(
        version=4,
        outcome_levels=("nominal",),
        exposure=Exposure(scale=True, two_level=True, many_level=False),
        adjusts=True,
        clusters=True,
        survey=True,
        needs_fallback=True,
        metric="log_odds_ratio",
        metric_words="the log odds ratio of the event",
        bounds=None,
        p_kind="symmetric",
        diagnostics=("separation", "not_converged", "vif_above_10", "few_clusters"),
        claim_types=("association", "causal", "prediction"),
        reference=_REGRESSION_REFERENCE,
    ),
}


def having(fact: Callable[[MethodContract], bool]) -> frozenset[AnalysisFamily]:
    """The contract families whose contract has ``fact``."""
    return frozenset(name for name, contract in CONTRACTS.items() if fact(contract))


def differs_in_outcome_units(contract: MethodContract) -> bool:
    """Whether the estimate is a difference of a numeric outcome in its own units: between two
    exposure groups, or per unit of a numeric exposure."""
    return contract.outcome_levels == ("scale",) and contract.exposure.two_level


def version_of(family: AnalysisFamily | str | None) -> int | None:
    """The method version of ``family``, or None when it has no contract."""
    if not family:
        return None
    contract = CONTRACTS.get(AnalysisFamily(family))
    return None if contract is None else contract.version
