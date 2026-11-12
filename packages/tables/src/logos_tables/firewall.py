"""The firewall of a table answer: the last check before an answer leaves the place that
computed it, the runner for a file on the researcher's machine, the engine for a file on the
Platform.

An answer holds numbers about the rows, never the rows. Every string must be a column name, a
level label that at least ``min_cell`` rows have, a digest, a fixed word of the operations or a
string of the request, so free text cannot carry a cell of the data out."""

from __future__ import annotations

import ast
import contextlib
import math
import re
from dataclasses import dataclass
from typing import Any

import pandas as pd
from logos_contract.jobs import TableAsk

from logos_tables.blind import FLAG
from logos_tables.harmonise import normalise_text
from logos_tables.masks import MISSING_TOKENS, TOKEN_ANOMALY
from logos_tables.ops import (
    OPS,
    answer_calls,
    cleaned,
    exposure_scan,
    impute_sensitivity,
    table_one,
)
from logos_tables.recipe import RecipeError
from logos_tables.relations import TOO_FEW_ROWS, UNKNOWN_COLUMN
from logos_tables.scramble import SCRAMBLE_IMPOSSIBLE, scrambled_for
from logos_tables.tiers import (
    OUTCOME_BEFORE_UNSEAL,
    REFUSED_BEFORE_UNSEAL,
    refused_before_unseal,
)

DEFAULT_MIN_CELL = 5
# ``screening`` and ``cross_rules`` name levels too, each at least ``min_cell`` rows; the other
# operations not listed need no label
_LEVEL_OPS = ("missingness", "relations", "table_one", "screening", "cross_rules")
#: What a cloud answer says in place of an answer the firewall stopped. It names no cell.
WITHHELD = "the answer was withheld because it broke a rule of the output firewall"

_DIGEST = re.compile(r"^[0-9a-f]{64}$")
#: The keys and words that the operations of ``logos_tables.ops`` write into an answer on their
#: own: the keys of ``ops.py``, ``quality.py`` (``profile_quality``, ``text_variants``),
#: ``cross_rules.py`` (the families of a rule between columns and their parameters),
#: ``numeric_anomalies.py``, ``imputation.py`` (the sensitivity answer, whose
#: signed numbers are a size and a ``negative`` flag), ``keys.py``, ``checks.py`` (``CheckRun``,
#: ``order_candidates``), ``blind.py``, ``association.py`` (the ``exposure_scan`` answer) and
#: ``relations.py`` (its ``exposure_r2`` answer included), ``covariate_screen.py``,
#: ``collinearity.py``, ``unit_icc.py``, ``dominance.py``, ``screening/`` (its check ids,
#: categories, severities, statistic names and reasons), ``tiers.py`` (the reason a call is
#: refused before unseal),
#: ``table_one`` (its group words) and their fixed values (the
#: ``pass`` and ``fail`` status, a kind, a reason, the ``numeric`` and ``categorical`` kinds, the
#: ``spearman`` method).
TABLE_WORDS = frozenset(
    {
        "quality", "rows", "duplicate_rows", "timeliness", "columns", "completeness",
        "validity", "consistency", "uniqueness", "value", "reason", "min_year", "max_year",
        "keys", "unique", "missing", "row_sequence", "hash", "replayed_hash", "patterns",
        "n_missing", "column", "by", "kind", "levels", "variants", "id", "counts",
        "n_changed", "source", "runs", "check_id", "rows_checked", "failing", "below",
        "above", "status", "candidates", "lo", "hi", "violations", "complete", "flags",
        "complete_within", "per_level", "distinct", "filled", "within",
        "statistics", "min", "p1", "p25", "median", "p75", "p99", "max",
        "level_rows", "unlisted",
        "flag", "overlap", "error",
        "suspect_codes", "near_copies", "scale_shifts", "unit_breaks", "cut",
        "mixed_units", "ratio",
        "negative", "n_rows", "pairs",
        "compared", "limited", "power", "extremes", "n_beyond", "skew", "lopsided",
        "structured_missingness", "text_variants", "code", "pass", "fail", "no check yet",
        "not measured from the rows", FLAG,
        "n", "quantiles", "values", "mean", "sd", "integer", "label", "count", "merged",
        "correlation", "matrix", "n_min", "method", "spearman", "numeric", "categorical",
        "parts", "mask_digest", "units", "copies", "unit_candidates", "n_units",
        "exposure_r2", "r2", "unit_icc", "icc", "unit",
        "imputed", "imputations", "outcome_sd", "complete_case", "grid", "reaches", "tipping",
        "abs", "estimate", "ci_low", "ci_high", "p_value", "df", "fmi", "delta",
        "too_few_rows", "categorical_missing", "no_exposure_variation", "unknown_variable",
        "exposure_scan", "exposure", "outcome", "tests", "skipped", "se", "effect",
        "covariate_screen", "collinearity", "vif", "mostly_missing", "constant", "many_levels",
        "dominance", "n_blocks", "blocks", "name", "weight", "draws", "seed", "rank_probability",
        "too_many_blocks", "too_few_blocks", "exploration_rows_only",
        "table_one", "groups", "suppressed", "share", "low", "middle", "high",
        OUTCOME_BEFORE_UNSEAL,
        "screening", "findings", "not_applicable", "category", "severity", "statistic",
        "major", "minor", "plausibility", "value_completeness", "leakage", "missing_share",
        "order_unconfirmed",
        "missing_pattern", "co_missing", "little_mcar", "missing_model", "pattern_share",
        "jaccard", "little_d2", "missing_auc", "n_pattern", "n_patterns", "n_both", "n_either",
        "not_estimable", "no_missing_pattern", "too_few_columns", "too_many_columns",
        "no_predictors",
        "gated_missing", "gated_share", "n_closed", "break_off", "stopped_share", "n_stopped",
        "blank_kinds", "n_not_asked", "n_left_blank", "completers", "completers_effect",
        "n_filled",
        "shapes", "continuous", "bounded", "zero_inflated", "zero_inflation", "floor_ceiling",
        "rounding", "rare_event", "sparse_levels", "zero_share", "floor_share", "ceiling_share",
        "whipple", "minor_share", "sparse_share", "n_zero", "n_at_end", "n_on_five", "n_minor",
        "n_levels", "n_sparse", "n_in_sparse",
        "cluster_icc", "drift", "linear_combination", "positivity", "ks_d", "outside_share",
        "n_outside", "not_measured", "no_covariates", "check_failed", "not_finite", "not_read",
        "conformance", "infinite_values", "mixed_types", "unusual_text", "n_infinite",
        "n_minority", "n_control", "n_long", "infinite_share", "minority_share", "unusual_share",
        "token_words", "may_be_answer", TOKEN_ANOMALY, *MISSING_TOKENS,
        "family", "params", "tolerance", "when", "allowed", "start_age",
        "not_greater", "date_order", "sum_equals", "not_asked", "conditional_levels",
        "conditional_max", "limits",
        "lead_scan", "target", "noise_bar", "permutations", "level", "no_target_variation",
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
# The two fixed error texts of ``relations.py`` and the text of a call refused before unseal.
_RELATIONS_ERRORS = frozenset(
    {UNKNOWN_COLUMN, TOO_FEW_ROWS, REFUSED_BEFORE_UNSEAL, SCRAMBLE_IMPOSSIBLE}
)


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
    """An answer holds something that must not leave."""


@dataclass(frozen=True)
class TableNames:
    """What a table answer may name besides the request's own strings: the column names of the
    table and the labels of the levels that at least ``min_cell`` rows have."""

    columns: frozenset[str] = frozenset()
    levels: frozenset[str] = frozenset()


def _request_strings(node: Any) -> set[str]:
    """Every string, and every dict key, in ``node``."""
    if isinstance(node, str):
        return {node}
    if isinstance(node, dict):
        return set().union(*(_request_strings(k) | _request_strings(v) for k, v in node.items()))
    if isinstance(node, list):
        return set().union(*(_request_strings(v) for v in node))
    return set()


def check_answers(answers: list[dict[str, Any]], ask: TableAsk, names: TableNames) -> None:
    """``check_answer`` for each of ``answers``; the strings of the request are read once."""
    asked = _asked(ask)
    for answer in answers:
        _check(answer, asked, names)


def check_answer(answer: dict[str, Any], ask: TableAsk, names: TableNames) -> None:
    """Every number of ``answer`` finite and not negative (``_unsigned`` names the exceptions);
    every string and key a column, a level label, a digest, a word of the operations or a string
    of the request. ``FirewallError`` when one rule breaks."""
    _check(answer, _asked(ask), names)


def _asked(ask: TableAsk) -> set[str]:
    """The strings of the request ``ask``: the same for every answer of one batch."""
    return _request_strings(ask.model_dump(mode="json"))


def _check(answer: dict[str, Any], asked: set[str], names: TableNames) -> None:
    """The rule walk of ``check_answer``, with ``asked`` the strings of the request."""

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

    if set(answer) == {"error"}:
        if not isinstance(answer["error"], str) or not error_allowed(answer["error"]):
            raise FirewallError("a table answer holds an error text that is not allowed")
    else:
        walk(_unsigned(answer))


def min_cell_of(ask: TableAsk) -> int:
    """The largest ``min_cell`` among the calls, never below ``DEFAULT_MIN_CELL``: a request may
    raise the floor a level label needs, never lower it."""
    found = [
        call.args["min_cell"]
        for call in ask.calls
        if isinstance(call.args.get("min_cell"), int)
        and not isinstance(call.args["min_cell"], bool)
    ]
    return max([DEFAULT_MIN_CELL, *found])


def level_labels(frame: pd.DataFrame, min_cell: int) -> set[str]:
    """Labels that at least ``min_cell`` rows of one column have: the cell text, its normalised
    text, and the normalised text of each ``;``-separated part."""
    labels: set[str] = set()
    # the same few words stand in many columns, and many cells split into the same parts
    normalised: dict[str, str] = {}

    def normal(text: str) -> str:
        if text not in normalised:
            normalised[text] = normalise_text(text)
        return normalised[text]

    for column in frame.columns:
        cells = frame[column].dropna().astype(str).value_counts()
        parts: dict[str, int] = {}
        for cell, n in cells.items():
            if n >= min_cell:
                labels.update((cell, normal(cell)))
            for part in cell.split(";"):
                text = normal(part)
                if text:
                    parts[text] = parts.get(text, 0) + int(n)
        labels.update(text for text, n in parts.items() if n >= min_cell)
    return labels


def screened(
    answers: list[dict[str, Any]], ask: TableAsk, names: TableNames
) -> list[dict[str, Any]]:
    """``answers`` with each answer that breaks a rule replaced by an error answer that names no
    cell, so the caller treats it as a call that failed and nothing of it reaches a model."""
    out = []
    asked = _asked(ask)
    for answer in answers:
        try:
            _check(answer, asked, names)
        except FirewallError:
            answer = {"error": WITHHELD}
        out.append(answer)
    return out


def names_of(frame: pd.DataFrame, ask: TableAsk) -> TableNames:
    """The names an answer to ``ask`` over ``frame`` may hold: the columns, and the level labels
    of the table and of its cleaned form."""
    min_cell = min_cell_of(ask)
    columns = {str(c) for c in frame.columns}
    labelled = any(call.op in _LEVEL_OPS for call in ask.calls)
    levels = level_labels(frame, min_cell) if labelled else set()
    if labelled and ask.recipe is not None:
        # a recipe that cannot apply answers every call with its error; no label is shown
        with contextlib.suppress(RecipeError):
            levels |= level_labels(cleaned(frame, ask.recipe), min_cell)
    return TableNames(frozenset(columns), frozenset(levels))


def answer_screened(frame: pd.DataFrame, ask: TableAsk) -> list[dict[str, Any]]:
    """``answer_calls`` over ``frame`` (missing cells already missing) with the firewall applied
    to each answer: the answers a model may see for a table the engine holds."""
    return screened(answer_gated(frame, ask), ask, names_of(frame, ask))


def answer_gated(frame: pd.DataFrame, ask: TableAsk) -> list[dict[str, Any]]:
    """One answer per call of ``ask`` over ``frame`` (missing cells already missing). A call whose
    information tier is not allowed at this point of the run (``logos_tables.tiers``) is not
    computed: it answers the refusal, in its place in the order."""
    read = scrambled_for(frame, ask)
    if read is None:
        return [{"error": SCRAMBLE_IMPOSSIBLE} for _ in ask.calls]
    refused = refused_before_unseal(ask, scrambled=ask.scramble_exposure)
    allowed = [c for c, no in zip(ask.calls, refused, strict=True) if not no]
    computed = iter(answer_calls(read, allowed, ask.recipe) if allowed else [])
    return [{"error": REFUSED_BEFORE_UNSEAL} if no else next(computed) for no in refused]


# The operations a stage calls directly on a frame it holds. A table job cannot ask for them:
# its ``exposure_scan`` is the one in ``OPS``, which reads only the exploration rows.
_UNLISTED = {
    "exposure_scan": exposure_scan,
    "impute_sensitivity": impute_sensitivity,
    "table_one": table_one,
}


def screened_call(frame: pd.DataFrame, op: str, args: dict[str, Any]) -> dict[str, Any]:
    """The answer of operation ``op`` over ``frame`` (missing cells already missing), with the
    rules of ``answer_screened``: the strings of ``args`` and the columns of ``frame`` are
    allowed, level labels only for the operations that name levels, at the floor ``min_cell`` of
    ``args`` or ``DEFAULT_MIN_CELL``, whichever is larger. An answer that breaks a rule is
    replaced by an error answer that names no cell; a clean answer comes back unchanged."""
    found = args.get("min_cell")
    floor = found if isinstance(found, int) and not isinstance(found, bool) else 0
    min_cell = max(DEFAULT_MIN_CELL, floor)
    levels = level_labels(frame, min_cell) if op in _LEVEL_OPS else set()
    names = TableNames(frozenset(str(c) for c in frame.columns), frozenset(levels))
    answer = (_UNLISTED.get(op) or OPS[op])(frame, args)
    try:
        _check(answer, _request_strings(args), names)
    except FirewallError:
        return {"error": WITHHELD}
    return answer
