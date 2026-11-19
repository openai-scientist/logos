"""Which registry families fit the measurement level of a hypothesis's outcome and exposure.

A family fits an outcome by its measurement level (scale, ordinal or nominal) and an exposure by
whether it is a scale or a set of groups. The dictionary does not count the levels of a nominal
column, so a nominal outcome keeps the two-level and the many-level families; the program is then
compiled on the twin, which refuses a family that does not fit the levels."""

from __future__ import annotations

from typing import Any

from logos_analysis.registry import REGISTRY
from logos_analysis.registry.contract import CONTRACTS, having
from logos_contract.artifacts import AnalysisFamily
from logos_contract.artifacts.dataset import NUMERIC_MEASURES
from logos_recompute.core import CLUSTERED_FAMILIES
from logos_recompute.core import FAMILIES as RECOMPUTED

COVERED, COMPUTED_ONCE = "covered", "computed_once"
#: What a confirmatory result of a family no second path covers can say (S5).
COMPUTED_ONCE_MEANS = (
    "no second, independent computation exists for this family, so its confirmatory result is "
    "reported as computed once and can never be called supported or contradicted"
)


def second_path_of(family: str) -> str:
    """``covered`` when the recompute package recomputes the family, else ``computed_once``."""
    return COVERED if family in RECOMPUTED or family in CLUSTERED_FAMILIES else COMPUTED_ONCE


_F = AnalysisFamily
# Each set below is the families whose method contract has the fact, plus the families without a
# contract that this module still names.
_SCALE = frozenset({_F.mean_difference, _F.rank_difference, _F.anova, _F.kruskal})
_BY_OUTCOME: dict[str, frozenset[AnalysisFamily]] = {
    "scale": _SCALE | having(lambda c: "scale" in c.outcome_levels) | {_F.pearson, _F.spearman},
    "ordinal": having(lambda c: "ordinal" in c.outcome_levels)
    | {_F.rank_difference, _F.kruskal, _F.spearman, _F.ordinal_regression, _F.chi_square},
    "nominal": having(lambda c: "nominal" in c.outcome_levels)
    | {
        _F.chi_square,
        _F.fisher_exact,
        _F.two_proportion,
        _F.mcnemar,
        _F.multinomial_regression,
    },
}
# a count is a number: the families of a scale outcome fit it, and no family of its own exists
_BY_OUTCOME["count"] = _BY_OUTCOME["scale"]
#: The families that take a scale exposure; every other family compares groups.
_SCALE_EXPOSURE = having(lambda c: c.exposure.scale) | {
    _F.pearson,
    _F.spearman,
    _F.ordinal_regression,
    _F.multinomial_regression,
}


def takes_number(family: str | None) -> bool:
    """Whether ``family`` reads its exposure as a number: one estimate per unit of it."""
    return family in {f.value for f in _SCALE_EXPOSURE}


#: Families that can fail to converge or to separate: a program using one declares a fallback.
CONVERGENCE_FAMILIES = having(lambda c: c.needs_fallback) | {
    _F.ordinal_regression,
    _F.multinomial_regression,
}
#: The families that adjust for the program's covariates; every other family ignores them.
ADJUSTING = having(lambda c: c.adjusts) | {_F.ordinal_regression, _F.multinomial_regression}
#: The families that compare exactly two exposure levels (or a number); with more levels they do
#: not compute.
TWO_LEVEL_EXPOSURE = having(lambda c: c.exposure.two_level) | {
    _F.mean_difference,
    _F.rank_difference,
    _F.ordinal_regression,
    _F.two_proportion,
    _F.fisher_exact,
}
#: The families that compare three or more exposure levels.
MANY_LEVEL_EXPOSURE = having(lambda c: c.exposure.many_level) | {_F.anova, _F.kruskal}
#: The metric of each family's estimate and what it measures. The SESOI of a hypothesis is read on
#: this scale; a metric that is not in the outcome's own units needs a SESOI in its own units.
METRIC: dict[AnalysisFamily, tuple[str, str]] = {
    **{name: (c.metric, c.metric_words) for name, c in CONTRACTS.items()},
    _F.mean_difference: ("mean_difference", "the difference of group means, in outcome units"),
    _F.rank_difference: (
        "a12_minus_half",
        "the chance that a comparison row ranks above a reference row, minus one half",
    ),
    _F.anova: ("eta_squared", "the share of outcome variance the groups explain"),
    _F.kruskal: ("epsilon_squared", "the rank-based share of outcome variance the groups explain"),
    _F.ordinal_regression: (
        "log_odds_ratio",
        "the log odds ratio of a higher outcome level (not outcome points)",
    ),
    _F.multinomial_regression: (
        "likelihood_ratio",
        "the likelihood-ratio statistic, which grows with the sample size",
    ),
    _F.chi_square: ("cramers_v", "Cramer's V"),
    _F.fisher_exact: ("log_odds_ratio", "the log odds ratio of the event"),
    _F.two_proportion: ("difference_of_proportions", "the difference of event proportions"),
    _F.mcnemar: ("log_discordant_ratio", "the log ratio of discordant pairs"),
    _F.pearson: ("pearson_r", "the Pearson correlation"),
    _F.spearman: ("spearman_rho", "the Spearman correlation"),
}


#: The metrics whose estimate cannot leave an interval, as (lower, upper) bounds that no data
#: reaches: a SESOI must lie strictly between them. A metric not listed is unbounded.
BOUNDS: dict[str, tuple[float, float]] = {
    **{c.metric: c.bounds for c in CONTRACTS.values() if c.bounds is not None},
    "a12_minus_half": (-0.5, 0.5),
    "pearson_r": (-1.0, 1.0),
    "spearman_rho": (-1.0, 1.0),
    "cramers_v": (0.0, 1.0),
    "difference_of_proportions": (-1.0, 1.0),
    "eta_squared": (0.0, 1.0),
    "epsilon_squared": (0.0, 1.0),
}
#: The values an estimand's effect measure can take: the metric names above.
EFFECT_MEASURES: tuple[str, ...] = tuple(sorted({metric for metric, _ in METRIC.values()}))


def metric_of(family: str) -> str:
    return METRIC[AnalysisFamily(family)][0]


def producing(measure: str) -> list[str]:
    """The families whose estimate is ``measure``, sorted by name."""
    return sorted(f.value for f, (metric, _) in METRIC.items() if metric == measure)


def measure_words(measure: str) -> str:
    """What ``measure`` means, in the words of every family that produces it."""
    meanings = dict.fromkeys(m for metric, m in METRIC.values() if metric == measure)
    return "; or ".join(meanings)


def metric_words(family: str) -> str:
    """The sentence that tells the scale a SESOI of ``family`` is read on."""
    metric, meaning = METRIC[AnalysisFamily(family)]
    return f"the SESOI is read on {metric} of {family}: {meaning}"


#: Transforms that change the measurement level of the variable they touch.
RECODING = ("binarize", "collapse", "scale_sum", "scale_mean")


def registered() -> set[AnalysisFamily]:
    return set(REGISTRY)


def fitting(outcome: dict[str, Any] | None, exposure: dict[str, Any] | None) -> list[str]:
    """The registry families that fit the outcome and exposure dictionary rows, sorted by name.
    A variable with no known measurement level fits every family."""
    fits = set(AnalysisFamily)
    if outcome is not None and outcome.get("measure") in _BY_OUTCOME:
        fits = set(_BY_OUTCOME[outcome["measure"]])
    if exposure is not None and exposure.get("measure"):
        if exposure["measure"] in NUMERIC_MEASURES:
            fits &= _SCALE_EXPOSURE
        else:
            fits -= {_F.pearson, _F.spearman}
    return sorted(f.value for f in fits & registered())


def measures(outcome: dict[str, Any] | None, exposure: dict[str, Any] | None) -> dict[str, Any]:
    """Each effect measure a program can estimate for this outcome and exposure, with the families
    that estimate it: whether the family adjusts for covariates, the outcome transform it needs
    (``scale_mean`` makes a rated outcome a score that the families of a score fit), and whether
    a second, independent computation covers it (``second_path``)."""
    found: dict[str, list[dict[str, Any]]] = {}
    direct = fitting(outcome, exposure)
    scored: list[str] = []
    if outcome is not None and outcome.get("measure") == "ordinal":
        scored = [f for f in fitting({**outcome, "measure": "scale"}, exposure) if f not in direct]
    for family, transform in [*((f, None) for f in direct), *((f, "scale_mean") for f in scored)]:
        found.setdefault(metric_of(family), []).append(
            {
                "family": family,
                "adjusts_for_covariates": AnalysisFamily(family) in ADJUSTING,
                "outcome_transform": transform,
                "second_path": second_path_of(family),
            }
        )
    return dict(sorted(found.items()))
