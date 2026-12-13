"""The metric of each analysis family's estimate, as the plans the bench builds name it."""

from __future__ import annotations

from logos_analysis.registry.contract import CONTRACTS
from logos_contract.artifacts import AnalysisFamily

_F = AnalysisFamily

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


def metric_of(family: str) -> str:
    return METRIC[AnalysisFamily(family)][0]
