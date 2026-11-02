"""The output firewall: the last check before a result leaves the runner.

A result holds numbers about the rows, never the rows. A small count discloses a person, so an
estimate that rests on few rows becomes `not_computed`. Every string must be an id from the
request or a fixed word, so free text cannot carry a cell of the data out."""

from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass
from typing import Any

from logos_contract import JobRequest, JobResult
from logos_contract.artifacts import Variable
from logos_contract.jobs import Estimate, RowResult, VariantResult
from logos_tables.blind import FLAG
from logos_tables.relations import TOO_FEW_ROWS, UNKNOWN_COLUMN
from pydantic import ValidationError

from logos_runner import __version__
from logos_runner.environment import SANDBOX, SANDBOX_DIGEST, runtime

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

#: The keys and words that the operations of ``logos_tables.ops`` write into an answer on their
#: own: the keys of ``ops.py``, ``quality.py`` (``profile_quality``, ``missingness_patterns``,
#: ``text_variants``), ``numeric_anomalies.py``, ``imputation.py`` (the sensitivity answer, whose
#: signed numbers are a size and a ``negative`` flag), ``keys.py``, ``checks.py`` (``CheckRun``,
#: ``order_candidates``), ``blind.py``, ``association.py`` (the ``exposure_scan`` answer) and
#: ``relations.py``, and their fixed values (the ``pass`` and ``fail`` status, a
#: kind, a reason, the ``numeric`` and ``categorical`` kinds, the ``spearman`` method).
TABLE_WORDS = frozenset(
    {
        "quality", "rows", "duplicate_rows", "timeliness", "columns", "completeness",
        "validity", "consistency", "uniqueness", "value", "reason", "min_year", "max_year",
        "keys", "unique", "missing", "row_sequence", "hash", "replayed_hash", "patterns",
        "n_missing", "column", "by", "kind", "levels", "variants", "id", "counts",
        "n_changed", "source", "runs", "check_id", "rows_checked", "failing", "below",
        "above", "status", "candidates", "lo", "hi", "violations", "complete", "flags",
        "flag", "overlap", "error",
        "suspect_codes", "near_copies", "scale_shifts", "negative", "n_rows", "pairs",
        "compared", "limited", "power", "extremes", "n_beyond", "skew", "lopsided",
        "structured_missingness", "text_variants", "code", "pass", "fail", "no check yet",
        "not measured from the rows", FLAG,
        "n", "quantiles", "values", "mean", "sd", "integer", "label", "count", "merged",
        "correlation", "matrix", "n_min", "method", "spearman", "numeric", "categorical",
        "parts", "mask_digest",
        "imputed", "imputations", "outcome_sd", "complete_case", "grid", "reaches", "tipping",
        "abs", "estimate", "ci_low", "ci_high", "p_value", "df", "fmi", "delta",
        "too_few_rows", "categorical_missing", "no_exposure_variation", "unknown_variable",
        "exposure_scan", "exposure", "outcome", "tests", "skipped", "se", "effect",
    }
)  # fmt: skip
# "fewer than <n> non-missing rows" is a reason of ``profile_quality``.
_FEWER = re.compile(r"^fewer than [0-9]+ non-missing rows$")
# The two forms of an error answer in ``ops.py``; the inner text is a ``RecipeError`` message.
_TABLE_ERROR = re.compile(
    r"^(?:a step cannot be applied|the recipe cannot be applied) \((.*)\)$", re.S
)
# ``ops.cleaned`` reports the type of a pandas error instead of its message.
_ERROR_TYPES = frozenset({"ValueError", "KeyError", "TypeError"})
# The messages of ``RecipeError`` in ``recipe.py``; the group is a string of the request.
_RECIPE_REPR = (
    re.compile(r"^unknown cast type (.+)$", re.S),
    re.compile(r"^unknown step kind (.+)$", re.S),
    re.compile(r"^step needs a range or levels check, got (.+)$", re.S),
)
_RECIPE_PLAIN = re.compile(r"^check (.+) is not on column (.+)$", re.S)
# The two fixed error texts of ``relations.py``.
_RELATIONS_ERRORS = frozenset({UNKNOWN_COLUMN, TOO_FEW_ROWS})


def _unsigned(answer: dict[str, Any]) -> dict[str, Any]:
    """``answer`` with the numbers that may be negative made positive, so that the one rule
    "not negative" still holds everywhere else. Only a ``relations`` answer has such numbers: a
    rank correlation (``correlation.matrix``) is between -1 and 1, and the quantile ``values``
    and the ``mean`` of a numeric column are in the unit of the column (a log or a difference
    can be below zero). Anything not shaped as ``relations.py`` writes it is left as it is, so
    the "not negative" rule refuses it."""
    if "correlation" not in answer:
        return answer

    def positive(x: Any) -> Any:
        if isinstance(x, list):
            return [positive(v) for v in x]
        if isinstance(x, int | float) and not isinstance(x, bool):
            return abs(x)
        return x

    out = dict(answer)
    correlation = answer["correlation"]
    if isinstance(correlation, dict) and "matrix" in correlation:
        out["correlation"] = {**correlation, "matrix": positive(correlation["matrix"])}
    columns = answer.get("columns")
    if isinstance(columns, dict):
        signed = {}
        for name, stats in columns.items():
            if isinstance(stats, dict) and stats.get("kind") == "numeric":
                stats = dict(stats)
                if "mean" in stats:
                    stats["mean"] = positive(stats["mean"])
                quantiles = stats.get("quantiles")
                if isinstance(quantiles, dict) and "values" in quantiles:
                    stats["quantiles"] = {**quantiles, "values": positive(quantiles["values"])}
            signed[name] = stats
        out["columns"] = signed
    return out


class FirewallError(Exception):
    """The result holds something that must not leave the runner."""


@dataclass(frozen=True)
class TableNames:
    """What a table answer may name besides the request's own strings: the column names of the
    table and the labels of the levels that at least ``min_cell`` rows have."""

    columns: frozenset[str] = frozenset()
    levels: frozenset[str] = frozenset()


def check(result: JobResult, request: JobRequest, names: TableNames | None = None) -> JobResult:
    """``result`` with every undisclosable estimate removed; ``FirewallError`` when a string or
    a number is not allowed. A ``table`` result needs the ``names`` of its table."""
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
    if request.kind == "table":
        _check_table(result, request, names or TableNames())
        return result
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
    _check_environment(result.environment)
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


def _check_environment(environment: dict[str, str] | None) -> None:
    """The environment names this runner's own build and versions, or a sandbox image id."""
    if environment is None:
        return
    own = runtime()
    for key, value in environment.items():
        if key == SANDBOX:
            allowed = SANDBOX_DIGEST.match(value) is not None
        else:
            allowed = key in own and own[key] == value
        if not allowed:
            raise FirewallError("the environment holds a key or a value that is not allowed")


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


def _request_strings(node: Any) -> set[str]:
    """Every string, and every dict key, in ``node``."""
    if isinstance(node, str):
        return {node}
    if isinstance(node, dict):
        return set().union(*(_request_strings(k) | _request_strings(v) for k, v in node.items()))
    if isinstance(node, list):
        return set().union(*(_request_strings(v) for v in node))
    return set()


def _check_table(result: JobResult, request: JobRequest, names: TableNames) -> None:
    """One answer per call; every number finite and not negative (``_unsigned`` names the
    exceptions); every string and key a column, a level label, a digest, a word of the operations
    or a string of the request."""
    calls = request.table.calls
    if result.status == "done" and (result.table is None or len(result.table) != len(calls)):
        raise FirewallError("the table answers do not match the calls of the request")
    asked = _request_strings(request.table.model_dump(mode="json"))

    def allowed(text: str) -> bool:
        return (
            text in TABLE_WORDS
            or text in asked
            or text in names.columns
            or text in names.levels
            or bool(_DIGEST.match(text) or _FEWER.match(text))
            or (text.startswith("text:") and text[len("text:") :] in names.columns)
        )

    def walk(node: Any) -> None:
        if isinstance(node, bool) or node is None:
            return
        if isinstance(node, int | float):
            if not math.isfinite(node) or node < 0:
                raise FirewallError("a table answer holds a number that is negative or not finite")
        elif isinstance(node, str):
            if not allowed(node):
                raise FirewallError("a table answer holds a string that is not allowed")
        elif isinstance(node, list):
            for item in node:
                walk(item)
        elif isinstance(node, dict):
            for key, value in node.items():
                walk(key)
                walk(value)
        else:
            raise FirewallError("a table answer holds a value that is not JSON")

    def error_allowed(text: str) -> bool:
        if text in _RELATIONS_ERRORS:
            return True
        outer = _TABLE_ERROR.match(text)
        if outer is None:
            return False
        inner = outer.group(1)
        if inner in _ERROR_TYPES:
            return True
        for pattern in _RECIPE_REPR:
            if (m := pattern.match(inner)) is not None:
                try:
                    shown = ast.literal_eval(m.group(1))
                except (ValueError, SyntaxError):
                    return False
                return shown is None or (isinstance(shown, str) and allowed(shown))
        if (m := _RECIPE_PLAIN.match(inner)) is not None:
            return all(allowed(part) for part in m.groups())
        return False

    for answer in result.table or []:
        if set(answer) == {"error"}:
            if not isinstance(answer["error"], str) or not error_allowed(answer["error"]):
                raise FirewallError("a table answer holds an error text that is not allowed")
        else:
            walk(_unsigned(answer))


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
