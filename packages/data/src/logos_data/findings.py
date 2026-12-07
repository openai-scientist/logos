"""Building findings: every check of the suite has an id and a version, and every finding it
gives records them with the parameters and the seed it ran with."""

from __future__ import annotations

from typing import Any

from logos_data.objects import Finding, Part
from logos_data.screening.model import Found, Hit, Skip

#: The checks of suite 1.1 and their versions. A change to what a check computes raises its version.
CHECKS: dict[str, str] = {
    # pre-seal profile
    "key_candidates": "1",
    "unit_candidates": "1",
    "drift": "1",
    "repeated_configuration": "1",
    # moved from the tables package, wrapped
    "co_missing": "1",
    "little_mcar": "1",
    "floor_ceiling": "1",
    "zero_inflation": "1",
    "rounding": "1",
    "rare_event": "1",
    "sparse_levels": "1",
    "mixed_types": "1",
    "linear_combination": "1",
    "cluster_icc": "1",
    "end_codes": "1",
    "extreme_values": "1",
    "cross_rules": "1",
    # new
    "missing_words": "1",
    "exact_duplicates": "1",
    "scale_spread": "1",
    "sorted_by_outcome": "1",
    # after the seal, reading the outcome
    "outcome_profile": "1",
    "outcome_relation": "1",
    "leakage": "1",
    # suite 1.1: wrapped detectors
    "mcd": "1",
    "isolation_forest": "1",
    "change_points": "1",
    "careless": "1",
    # run on request after the seal, never by the suite
    "label_issues": "1",
}
#: Checks the suite does not run: each is asked for on its own.
ON_REQUEST = ("label_issues",)

SKIPPED = "skipped"  # the check did not judge these columns; ``statistics.reason`` says why
CLEAR = "clear"  # the check read these columns and found nothing


def make(
    check: str,
    kind: str,
    columns: list[str],
    *,
    counts: dict[str, Any] | None = None,
    statistics: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
    seed: int | None = None,
    part: Part = "all",
    reads_outcome: bool = False,
    based_on: list[str] | None = None,
) -> Finding:
    return Finding(
        check=check,
        check_version=CHECKS[check],
        kind=kind,
        columns=[str(c) for c in columns],
        counts=counts or {},
        statistics=statistics or {},
        params=params or {},
        seed=seed,
        part=part,
        reads_outcome=reads_outcome,
        based_on=based_on or [],
    )


def skipped(check: str, columns: list[str], reason: str, **more: Any) -> Finding:
    return make(check, SKIPPED, columns, statistics={"reason": reason}, **more)


def from_found(check: str, found: list[Found], **more: Any) -> list[Finding]:
    """Findings from what a moved screening check returned: a hit is a finding of the check's own
    kind, a clear and a skip are recorded as such, so no finding never reads as no look."""
    out: list[Finding] = []
    for item in found:
        if isinstance(item, Skip):
            out.append(skipped(check, item.columns, item.reason, **more))
            continue
        statistics = dict(item.statistic or {})
        if isinstance(item, Hit) and item.levels:
            statistics["levels"] = list(item.levels)
        kind = check if isinstance(item, Hit) else CLEAR
        out.append(
            make(check, kind, item.columns, counts=dict(item.counts), statistics=statistics, **more)
        )
    return out
