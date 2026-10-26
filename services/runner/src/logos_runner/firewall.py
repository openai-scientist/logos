"""The output firewall: the last check before a result leaves the runner.

A result holds numbers about the rows, never the rows. A small count discloses a person, so an
estimate that rests on few rows becomes `not_computed`. Every string must be an id from the
request or a fixed word, so free text cannot carry a cell of the data out."""

from __future__ import annotations

import re

from logos_contract import JobRequest, JobResult
from logos_contract.artifacts import Variable
from logos_contract.jobs import Estimate, RowResult, VariantResult
from pydantic import ValidationError

from logos_runner import __version__

#: The metric names the registry gives to an estimate.
METRICS = frozenset(
    {
        "mean_difference",
        "a12_minus_half",
        "eta_squared",
        "epsilon_squared",
        "pearson_r",
        "spearman_rho",
        "linear_coefficient",
        "log_odds_ratio",
        "likelihood_ratio",
        "cramers_v",
        "difference_of_proportions",
        "log_discordant_ratio",
    }
)
_ERROR = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,60} in [a-z_]{1,30}$")
_DIGEST = re.compile(r"^[0-9a-f]{64}$")


class FirewallError(Exception):
    """The result holds something that must not leave the runner."""


def check(result: JobResult, request: JobRequest) -> JobResult:
    """``result`` with every undisclosable estimate removed; ``FirewallError`` when a string or
    a number is not allowed."""
    try:
        # Rebuilding from a dump checks the enums and that every number is finite.
        result = JobResult.model_validate(result.model_dump(mode="json", by_alias=True))
    except ValidationError as error:
        raise FirewallError("the result does not match the contract") from error
    metrics = {e.experiment_id: e.metric for e in request.spec.experiments} if request.spec else {}
    _check_strings(result, metrics)
    if request.kind == "profile":
        _check_profile(result, request)
        return result
    if request.kind == "count":
        _check_counts(result, request)
        return result
    if request.kind == "explore":
        return _check_patterns(result, request)
    rows = [_row(r, request) for r in result.rows]
    if request.kind == "dry_run":
        rows = [_status_only(r) for r in rows]
    return result.model_copy(update={"rows": rows})


def _check_strings(result: JobResult, metrics: dict[str, str | None]) -> None:
    if result.error is not None and not _ERROR.match(result.error):
        raise FirewallError("the error text is not '<ExceptionType> in <phase>'")
    if result.runner_version != __version__:
        raise FirewallError("the runner version is not this runner's version")
    if result.split_mask_sha256 is not None and not _DIGEST.match(result.split_mask_sha256):
        raise FirewallError("the split digest is not a sha256")
    for row in result.rows:
        if row.experiment_id not in metrics:
            raise FirewallError("a row names an experiment that is not in the request")
        # an agent row's metric is the one its sealed spec row names
        allowed = (
            {metrics[row.experiment_id]} if row.computed_by == "sealed_agent_code" else METRICS
        )
        for estimate in (row.estimate, *(v.estimate for v in row.variants)):
            if estimate is not None and estimate.metric not in allowed:
                raise FirewallError("an estimate names a metric that is not a registry metric")


def _check_patterns(result: JobResult, request: JobRequest) -> JobResult:
    """A pattern names card variables and a registry metric; one that rests on too few rows is
    dropped, never sent."""
    if result.patterns is None:
        return result
    names = {v.name for v in request.card.variables}
    kept = []
    for pattern in result.patterns:
        if pattern.outcome not in names or pattern.exposure not in names:
            raise FirewallError("a pattern names a variable that is not in the card")
        if pattern.pattern_id != f"pat-{pattern.outcome}-{pattern.exposure}":
            raise FirewallError("a pattern id is not built from its variables")
        if pattern.estimate.metric not in METRICS:
            raise FirewallError("an estimate names a metric that is not a registry metric")
        if not _discloses(pattern.estimate, request):
            kept.append(pattern)
    return result.model_copy(update={"patterns": kept})


def _check_profile(result: JobResult, request: JobRequest) -> None:
    """A profile holds names, labels and aggregates. A free-text, identifier or personal-data
    variable lists no value, and a listed level has at least ``min_cell`` rows."""
    ask = request.profile
    if result.profile is not None:
        for v in result.profile.variables:
            _check_values(v, ask.options.min_cell)
    if result.recomputed is not None:
        known = {v.name: v for v in ask.variables}
        for item in result.recomputed:
            if item.name not in known:
                raise FirewallError("a recomputed summary names a variable that was not asked")
            if not set(item.absent_codes) <= set(known[item.name].missing_values):
                raise FirewallError("an absent code is not a missing code of the request")


def _check_values(v: Variable, min_cell: int) -> None:
    if v.values and (v.kind in ("identifier", "free_text") or "possible_pii" in v.flags):
        raise FirewallError(f"{v.name} lists values but holds free text, an id or personal data")
    if any(x.count is not None and x.count < min_cell for x in v.values):
        raise FirewallError(f"{v.name} lists a level with fewer rows than min_cell")


def _check_counts(result: JobResult, request: JobRequest) -> None:
    if result.status != "done":
        return
    if result.counts is None or len(result.counts) != len(request.count):
        raise FirewallError("the counts do not match the variable sets of the request")
    if any(n < 0 for n in result.counts):
        raise FirewallError("a count is negative")


def _discloses(estimate: Estimate, request: JobRequest) -> bool:
    """True when the estimate rests on too few rows, cells or residual degrees of freedom."""
    min_cell = request.card.min_cell
    if estimate.n_used < min_cell:
        return True
    if estimate.min_cell is not None and estimate.min_cell < min_cell:
        return True
    return (
        estimate.residual_df is not None and estimate.residual_df < request.limits.min_residual_df
    )


def _row(row: RowResult, request: JobRequest) -> RowResult:
    if row.estimate is not None and _discloses(row.estimate, request):
        return RowResult(
            experiment_id=row.experiment_id,
            status="not_computed",
            reason="disclosure",
            family=row.family,
            fallback=row.fallback,
        )
    variants = [_variant(v, request) for v in row.variants]
    return row.model_copy(update={"variants": variants})


def _status_only(row: RowResult) -> RowResult:
    """A dry-run row keeps whether it ran and why not; every number came from synthetic data."""
    return RowResult(
        experiment_id=row.experiment_id,
        status=row.status,
        reason=row.reason,
        family=row.family,
        fallback=row.fallback,
    )


def _variant(variant: VariantResult, request: JobRequest) -> VariantResult:
    if variant.estimate is not None and _discloses(variant.estimate, request):
        return VariantResult(variant=variant.variant, status="not_computed", reason="disclosure")
    return variant
