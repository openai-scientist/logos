"""The published source of each method the stage runs and names, and the list of those a run used.

A reference is a source that was checked against the publisher's record (title, authors, year,
venue, volume, pages and DOI) or it is not here. ``doi`` is None for a source that has none (a book
of 1919, a paper of 1979 in a journal that gave no DOI to its early issues), never a guess. The
entry of ``tables_and_figures`` lists only the methods the run's own objects show it ran."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from logos_contract.handoff import AnalysisPlan

SLOT_ID = "method_references"
CHART_KEY = "method_references"


def _source(
    authors: str, year: int, title: str, venue: str, doi: str | None = None
) -> dict[str, Any]:
    return {"authors": authors, "year": year, "title": title, "venue": venue, "doi": doi}


#: Each method by the name the stage uses for it: what it is used for here, and its sources.
METHODS: dict[str, dict[str, Any]] = {
    "hc3": {
        "method": "HC3 heteroskedasticity-consistent standard errors",
        "used_for": "the standard errors of a linear regression on independent rows",
        "sources": [
            _source(
                "MacKinnon, J. G., and White, H.",
                1985,
                "Some heteroskedasticity-consistent covariance matrix estimators with improved "
                "finite sample properties",
                "Journal of Econometrics 29(3), 305-325",
                "10.1016/0304-4076(85)90158-7",
            )
        ],
    },
    "cluster_cr1": {
        "method": "cluster-robust standard errors with the small-sample factor (CR1)",
        "used_for": "the standard errors of a regression on rows that repeat a unit",
        "sources": [
            _source(
                "Cameron, A. C., and Miller, D. L.",
                2015,
                "A practitioner's guide to cluster-robust inference",
                "Journal of Human Resources 50(2), 317-372",
                "10.3368/jhr.50.2.317",
            )
        ],
    },
    "breusch_pagan": {
        "method": "Breusch-Pagan test of constant residual spread",
        "used_for": "the heteroscedasticity diagnostic of a linear regression",
        "sources": [
            _source(
                "Breusch, T. S., and Pagan, A. R.",
                1979,
                "A simple test for heteroscedasticity and random coefficient variation",
                "Econometrica 47(5), 1287-1294",
                "10.2307/1911963",
            )
        ],
    },
    "welch": {
        "method": "Welch difference of two group means",
        "used_for": "the mean difference of two groups with unequal spread",
        "sources": [
            _source(
                "Welch, B. L.",
                1947,
                "The generalization of 'Student's' problem when several different population "
                "variances are involved",
                "Biometrika 34(1-2), 28-35",
                "10.1093/biomet/34.1-2.28",
            )
        ],
    },
    "holm": {
        "method": "Holm step-down adjustment over the family of hypotheses, with the claim nulls "
        "of a hypothesis treated as one partition",
        "used_for": "the adjusted p value of each hypothesis",
        "sources": [
            _source(
                "Holm, S.",
                1979,
                "A simple sequentially rejective multiple test procedure",
                "Scandinavian Journal of Statistics 6(2), 65-70",
            ),
            _source(
                "Shaffer, J. P.",
                1986,
                "Modified sequentially rejective multiple test procedures",
                "Journal of the American Statistical Association 81(395), 826-831",
                "10.1080/01621459.1986.10478341",
            ),
            _source(
                "Goeman, J. J., Solari, A., and Stijnen, T.",
                2010,
                "Three-sided hypothesis testing: simultaneous testing of superiority, "
                "equivalence and inferiority",
                "Statistics in Medicine 29(20), 2117-2125",
                "10.1002/sim.4002",
            ),
        ],
    },
    "tost": {
        "method": "two one-sided tests of equivalence against the margin",
        "used_for": "the verdict of a hypothesis that states a smallest effect of interest",
        "sources": [
            _source(
                "Schuirmann, D. J.",
                1987,
                "A comparison of the two one-sided tests procedure and the power approach for "
                "assessing the equivalence of average bioavailability",
                "Journal of Pharmacokinetics and Biopharmaceutics 15(6), 657-680",
                "10.1007/BF01068419",
            ),
            _source(
                "Lakens, D.",
                2017,
                "Equivalence tests: a practical primer for t tests, correlations, and "
                "meta-analyses",
                "Social Psychological and Personality Science 8(4), 355-362",
                "10.1177/1948550617697177",
            ),
        ],
    },
    "freedman_lane": {
        "method": "Freedman-Lane permutation test of a regression coefficient",
        "used_for": "the permutation test of the exposure of a linear regression with covariates",
        "sources": [
            _source(
                "Freedman, D., and Lane, D.",
                1983,
                "A nonstochastic interpretation of reported significance levels",
                "Journal of Business & Economic Statistics 1(4), 292-298",
                "10.1080/07350015.1983.10509354",
            )
        ],
    },
    "e_value": {
        "method": "E-value for unmeasured confounding",
        "used_for": "how strong a hidden cause would have to be to explain an estimate away",
        "sources": [
            _source(
                "VanderWeele, T. J., and Ding, P.",
                2017,
                "Sensitivity analysis in observational research: introducing the E-value",
                "Annals of Internal Medicine 167(4), 268-274",
                "10.7326/M16-2607",
            )
        ],
    },
    "robustness_value": {
        "method": "robustness value and partial R2 bounds of omitted-variable bias",
        "used_for": "how strong a hidden cause would have to be, against the measured covariates",
        "sources": [
            _source(
                "Cinelli, C., and Hazlett, C.",
                2020,
                "Making sense of sensitivity: extending omitted variable bias",
                "Journal of the Royal Statistical Society: Series B 82(1), 39-67",
                "10.1111/rssb.12348",
            )
        ],
    },
    "multiple_imputation": {
        "method": "multiple imputation by chained equations, pooled with Rubin's rules",
        "used_for": "the sensitivity of an estimate to the rows with a missing value",
        "sources": [
            _source(
                "van Buuren, S., and Groothuis-Oudshoorn, K.",
                2011,
                "mice: multivariate imputation by chained equations in R",
                "Journal of Statistical Software 45(3), 1-67",
                "10.18637/jss.v045.i03",
            ),
            _source(
                "Rubin, D. B.",
                1987,
                "Multiple imputation for nonresponse in surveys",
                "Wiley, New York",
                "10.1002/9780470316696",
            ),
            _source(
                "Barnard, J., and Rubin, D. B.",
                1999,
                "Small-sample degrees of freedom with multiple imputation",
                "Biometrika 86(4), 948-955",
                "10.1093/biomet/86.4.948",
            ),
        ],
    },
    "benjamini_hochberg": {
        "method": "Benjamini-Hochberg control of the false discovery rate",
        "used_for": "the screen of the table for pairs the plan does not test",
        "sources": [
            _source(
                "Benjamini, Y., and Hochberg, Y.",
                1995,
                "Controlling the false discovery rate: a practical and powerful approach to "
                "multiple testing",
                "Journal of the Royal Statistical Society: Series B 57(1), 289-300",
                "10.1111/j.2517-6161.1995.tb02031.x",
            )
        ],
    },
    "standardised_difference": {
        "method": "absolute standardised difference of a covariate between exposure groups",
        "used_for": "the balance check before the unseal",
        "sources": [
            _source(
                "Austin, P. C.",
                2009,
                "Balance diagnostics for comparing the distribution of baseline covariates "
                "between treatment groups in propensity-score matched samples",
                "Statistics in Medicine 28(25), 3083-3107",
                "10.1002/sim.3697",
            )
        ],
    },
    "cronbach_alpha": {
        "method": "Cronbach's alpha of a scale",
        "used_for": "the reliability check of the items of a scale before the unseal",
        "sources": [
            _source(
                "Cronbach, L. J.",
                1951,
                "Coefficient alpha and the internal structure of tests",
                "Psychometrika 16(3), 297-334",
                "10.1007/BF02310555",
            )
        ],
    },
    "little_mcar": {
        "method": "Little's test of missing completely at random",
        "used_for": "the screen of the pattern of missing values",
        "sources": [
            _source(
                "Little, R. J. A.",
                1988,
                "A test of missing completely at random for multivariate data with missing values",
                "Journal of the American Statistical Association 83(404), 1198-1202",
                "10.1080/01621459.1988.10478722",
            )
        ],
    },
    "whipple_index": {
        "method": "Whipple index of digit preference",
        "used_for": "the screen for values rounded to a favourite digit",
        "sources": [
            _source(
                "Whipple, G. C.",
                1919,
                "Vital statistics: an introduction to the science of demography",
                "John Wiley and Sons, New York",
            )
        ],
    },
    "iceman": {
        "method": "ICEMAN credibility of effect modification analyses (adapted)",
        "used_for": "the credibility rating of a subgroup candidate",
        "sources": [
            _source(
                "Schandelmaier, S., Briel, M., Varadhan, R., et al.",
                2020,
                "Development of the Instrument to assess the Credibility of Effect Modification "
                "Analyses (ICEMAN) in randomized controlled trials and meta-analyses",
                "CMAJ 192(32), E901-E906",
                "10.1503/cmaj.200077",
            )
        ],
    },
    "strobe": {
        "method": "STROBE statement for reporting observational studies",
        "used_for": "the reporting checklist of the result package",
        "sources": [
            _source(
                "von Elm, E., Altman, D. G., Egger, M., Pocock, S. J., Gotzsche, P. C., and "
                "Vandenbroucke, J. P.",
                2007,
                "The Strengthening the Reporting of Observational Studies in Epidemiology "
                "(STROBE) statement: guidelines for reporting observational studies",
                "The Lancet 370(9596), 1453-1457",
                "10.1016/S0140-6736(07)61602-X",
            )
        ],
    },
}


def _fits(result: Mapping[str, Any], key: str) -> bool:
    return (result.get(key) or {}).get("status") == "computed"


def methods_used(
    plan: AnalysisPlan,
    results: Mapping[str, Mapping[str, Any]],
    verdicts: Sequence[Mapping[str, Any]],
    screen: Mapping[str, Any] | None = None,
    checks: Iterable[str] = (),
) -> list[str]:
    """The keys of ``METHODS`` that the objects of the run show it ran, in the order of the table.
    A method is counted only when its output is there: a result with the standard errors, a
    diagnostic, a verdict adjusted by Holm, a test that computed."""
    done = list(results.values())
    ran = set(checks)
    found = {
        "hc3": any(r.get("se_method") == "hc3" for r in done),
        "cluster_cr1": any(r.get("se_method") == "cluster_cr1" for r in done),
        "breusch_pagan": any(
            d.get("check") == "heteroscedasticity" for r in done for d in r.get("diagnostics") or []
        ),
        "welch": any(
            (r.get("estimate") or {}).get("metric") == "mean_difference"
            and r.get("se_method") != "cluster_cr1"
            for r in done
        ),
        "holm": any("Holm" in str(v.get("reason") or "") for v in verdicts),
        "tost": any((h.get("decision_rule") or {}).get("sesoi") for h in plan.hypotheses)
        and any(r.get("estimate") for r in done),
        "freedman_lane": any(_fits(r, "freedman_lane") for r in done),
        "e_value": any(v.get("confounding_sensitivity") for v in verdicts),
        "robustness_value": any(
            "rv_q" in ((r.get("unmeasured_confounding") or {}).get("linear") or {}) for r in done
        ),
        "multiple_imputation": any(_fits(r, "sensitivity") for r in done),
        "benjamini_hochberg": bool(screen),
        "standardised_difference": "balance" in ran,
        "cronbach_alpha": "reliability" in ran,
        "strobe": bool(done),
    }
    return [key for key in METHODS if found.get(key)]


def reference_entries(
    plan: AnalysisPlan,
    results: Mapping[str, Mapping[str, Any]],
    verdicts: Sequence[Mapping[str, Any]],
    screen: Mapping[str, Any] | None = None,
    checks: Iterable[str] = (),
) -> list[dict[str, Any]]:
    """The entry of ``tables_and_figures`` that lists the sources of the methods the run used;
    none when it used none."""
    used = methods_used(plan, results, verdicts, screen, checks)
    if not used:
        return []
    return [
        {
            "slot_id": SLOT_ID,
            "chart_key": CHART_KEY,
            "data": {"methods": [{"key": key, **METHODS[key]} for key in used]},
        }
    ]
