"""The firewall of a table answer: the last check before an answer leaves the place that
computed it, the runner for a file on the researcher's machine, the engine for a file on the
Platform.

An answer holds numbers about the rows, never the rows. Every string must be a column name, a
level label that at least ``min_cell`` rows have, a digest, a fixed word of the operations or a
string of the request, so free text cannot carry a cell of the data out."""

from __future__ import annotations

import ast
import contextlib
import json
import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from logos_contract.disclosure import DEFAULT_MIN_CELL
from logos_contract.jobs import TableAsk, TableCall

from logos_tables.blind import FLAG
from logos_tables.blind_review import OUTCOME_JOINT
from logos_tables.harmonise import normalise_text
from logos_tables.masks import MISSING_TOKENS, TOKEN_ANOMALY
from logos_tables.ops import (
    OPS,
    OUTCOME_BLIND,
    answer_calls,
    cleaned,
    exposure_scan,
    impute_sensitivity,
    table_one,
)
from logos_tables.recipe import RecipeError
from logos_tables.relations import TOO_FEW_ROWS, TOO_FEW_VALUES, UNKNOWN_COLUMN, Rows, _part_rows
from logos_tables.scramble import SCRAMBLE_IMPOSSIBLE, scrambled_for
from logos_tables.split import LEGACY_COPY_RULE, split_digests, split_labels
from logos_tables.tiers import (
    COUNTS_EVERY_ROW,
    OUTCOME_BEFORE_UNSEAL,
    REFUSED_BEFORE_UNSEAL,
    reads_values,
    refused_before_unseal,
)

# ``screening`` and ``cross_rules`` name levels too, each at least ``min_cell`` rows; the other
# operations not listed need no label
_LEVEL_OPS = (
    "missingness",
    "relations",
    "table_one",
    "screening",
    "cross_rules",
    "marginals",
    "balance",
    "positivity",
    "missing_by",
    "spread",
)
#: What a cloud answer says in place of an answer the firewall stopped. It names no cell.
WITHHELD = "the answer was withheld because it broke a rule of the output firewall"
#: What a call answers while the results are sealed when its operation is not outcome-blind or
#: does not declare every outcome of the sealed analysis.
NOT_BLIND = (
    "not_outcome_blind: while the results are sealed, only an outcome-blind check that declares "
    "every outcome of the analysis reads rows other than the exploration part"
)
#: What a call answers while the results are sealed when its answer reads an outcome with another
#: column: it changed when the outcome's present values were shuffled among its rows.
JOINT_READ = (
    "outcome_read_jointly: the answer changed when the values of an outcome were shuffled among "
    "its rows, so it reads the outcome together with another column; it was withheld"
)

SPLIT_MISMATCH = (
    "split_mismatch: the split the call names labels the rows otherwise than the run's split, "
    "so it was not computed; name the run's fractions, unit column and outcomes"
)
#: The seed of the shuffle the blind guard compares an answer with.
GUARD_SEED = 20261113

_DIGEST = re.compile(r"^[0-9a-f]{64}$")
#: The keys and words that the operations of ``logos_tables.ops`` write into an answer on their
#: own: the keys of ``ops.py``, ``quality.py`` (``profile_quality``, ``text_variants``),
#: ``cross_rules.py`` (the families of a rule between columns and their parameters),
#: ``numeric_anomalies.py``, ``imputation.py`` (the sensitivity answer, whose
#: signed numbers are a size and a ``negative`` flag), ``keys.py``, ``checks.py`` (``CheckRun``,
#: ``order_candidates``), ``blind.py``, ``association.py`` (the ``exposure_scan`` answer) and
#: ``relations.py`` (its ``exposure_r2`` answer included), ``covariate_screen.py``,
#: ``collinearity.py``, ``unit_icc.py``, ``dominance.py``, ``screening/`` (its check ids,
#: categories, severities, statistic names, reasons and the rows its values were read on),
#: ``tiers.py`` (the reason a call is refused before unseal), ``answer_gated`` (the rows an answer
#: was read on),
#: ``table_one`` (its group words), ``blind_review.py`` (the checks of a blind review),
#: ``implication.py`` (the ``partial_association`` answer and its skip words) and their
#: fixed values (the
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
        "level_rows", "unlisted", "bins", "edges",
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
        "table_one", "groups", "suppressed", "share", "low", "middle", "high", "up_to",
        OUTCOME_BEFORE_UNSEAL,
        "screening", "findings", "not_applicable", "category", "severity", "statistic",
        "major", "minor", "plausibility", "value_completeness", "leakage", "missing_share",
        "order_unconfirmed", "outcome_zero_missing",
        "missing_pattern", "co_missing", "little_mcar", "missing_model", "pattern_share",
        "jaccard", "little_d2", "missing_auc", "n_pattern", "n_patterns", "n_both", "n_either",
        "not_estimable", "no_missing_pattern", "too_few_columns", "too_many_columns",
        "no_predictors", "no_earlier_measure", "no_outcome_named", "too_few_core_columns",
        "too_few_units", "too_few_rows_per_unit", "read_clear",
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
        "marginals", "balance", "smd", "arms", "covariates", "imbalanced", "threshold",
        "empty_cells", "thin_cells", "sparsity", "missing_by", "spread", "reliability", "alpha",
        "alpha_if_dropped", "items",
        "metric", "n_used",
        "a12_minus_half", "cramers_v", "difference_of_proportions", "epsilon_squared",
        "eta_squared", "likelihood_ratio", "linear_coefficient", "log_discordant_ratio",
        "log_odds_ratio", "mean_difference", "pearson_r", "spearman_rho",
        "missing_variable", "not_converged", "separation", "design_invalid",
        "design_unsupported", "unsupported",
        "partial_association", "anchor", "partial_r2", "df_resid", "no_numeric_side",
        "implied_r2", "perfect_fit",
        "leverage", "residuals", "influence", "form", "convention", "2p/n", "4/n", "n_above",
        "p5", "p90", "p95", "beyond", "kurtosis", "normality", "jarque_bera",
        "estimate_after", "same_sign", "excludes_zero", "excludes_zero_after", "n_dropped",
        "heteroscedasticity", "breusch_pagan", "by_fitted", "by_level",
        "reset", "ramsey_reset", "by_exposure", "p", "exploration", "value_rows",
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
# The texts of a blind review: an outcome named where it would be read jointly, a call that is not
# outcome-blind while sealed, and an answer the blind guard withheld.
_RELATIONS_ERRORS = frozenset(
    {
        UNKNOWN_COLUMN,
        TOO_FEW_ROWS,
        TOO_FEW_VALUES,
        REFUSED_BEFORE_UNSEAL,
        SCRAMBLE_IMPOSSIBLE,
        OUTCOME_JOINT,
        NOT_BLIND,
        JOINT_READ,
        SPLIT_MISMATCH,
    }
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


#: The arguments of a call that name a split: ``rows`` (the parts it reads) and ``split``.
SPLIT_ARGS = ("rows", "split")


def anchored(ask: TableAsk, file_sha256: str) -> TableAsk:
    """``ask`` with every split its calls name seeded by the digest of the file that holds the
    rows, so that the parts are those of the file in hand and not of a seed the caller made up.
    An ``estimate`` call always gets a split, and so does the run's split the ask states. The
    fractions, unit and outcomes the calls name are checked against the run's split by
    ``answer_gated``."""

    def seeded(call: TableCall) -> TableCall:
        args = dict(call.args)
        for key in SPLIT_ARGS:
            if isinstance(args.get(key), dict) or (key == "split" and call.op == "estimate"):
                args[key] = {**(args.get(key) or {}), "seed_sha256": file_sha256}
        return call.model_copy(update={"args": args})

    split = None if ask.split is None else {**ask.split, "seed_sha256": file_sha256}
    return ask.model_copy(update={"calls": [seeded(call) for call in ask.calls], "split": split})


def canonical_spec(spec: dict[str, Any]) -> str:
    """One text for the split a call names, the parts it reads left out."""
    return json.dumps({k: v for k, v in spec.items() if k != "parts"}, sort_keys=True, default=str)


def split_mismatches(frame: pd.DataFrame, ask: TableAsk) -> list[bool]:
    """For each call of ``ask``, whether a split it names labels the rows of ``frame`` otherwise
    than the run's split (``TableAsk.split_mask_sha256``): its digest differs, or it cannot be
    drawn. None differ while the ask states no digest."""
    wanted = ask.split_mask_sha256
    if wanted is None:
        return [False] * len(ask.calls)
    drawn: dict[str, bool] = {}

    def differs(spec: dict[str, Any]) -> bool:
        key = canonical_spec(spec)
        if key not in drawn:
            try:
                unit = spec.get("unit_column")
                labels = split_labels(
                    len(frame),
                    str(spec["seed_sha256"]),
                    spec["fractions"],
                    None if unit is None else frame[unit],
                    frame,
                    list(spec.get("outcomes") or []),
                    str(spec.get("copy_rule") or LEGACY_COPY_RULE),
                )
            except (KeyError, TypeError, ValueError, ZeroDivisionError):
                drawn[key] = True
            else:
                drawn[key] = wanted not in split_digests(labels)
        return drawn[key]

    return [
        any(differs(call.args[key]) for key in SPLIT_ARGS if isinstance(call.args.get(key), dict))
        for call in ask.calls
    ]


def answer_gated(frame: pd.DataFrame, ask: TableAsk) -> list[dict[str, Any]]:
    """One answer per call of ``ask`` over ``frame`` (missing cells already missing). A call whose
    information tier is not allowed at this point of the run (``logos_tables.tiers``) is not
    computed: it answers the refusal, in its place in the order. Before the Lock of a run with a
    split (``explored``) a call that reads the values of a column reads the exploration rows and no
    others (``on_exploration``). While the results are sealed (``TableAsk.blind_outcomes``) a call
    on sealed rows that is not outcome-blind answers ``NOT_BLIND``, and an answer the blind guard
    finds reading an outcome jointly answers ``JOINT_READ``."""
    read = scrambled_for(frame, ask)
    if read is None:
        return [{"error": SCRAMBLE_IMPOSSIBLE} for _ in ask.calls]
    refused = refused_before_unseal(ask, scrambled=ask.scramble_exposure)
    blind = blind_refused(ask)
    allowed = [c for c, no, b in zip(ask.calls, refused, blind, strict=True) if not (no or b)]
    answers: list[dict[str, Any]] = []
    if allowed:
        try:
            read = read if ask.recipe is None else cleaned(read, ask.recipe)
        except RecipeError as exc:
            answers = [{"error": f"the recipe cannot be applied ({exc})"} for _ in allowed]
        else:
            chosen = [on_exploration(c, ask) for c in allowed]
            calls = [call for call, _ in chosen]
            part = _exploration_part(read, ask) if any(w == _PART for _, w in chosen) else None
            mismatched = split_mismatches(read, ask.model_copy(update={"calls": calls}))
            answers = [
                {"error": SPLIT_MISMATCH} if m else _answer_on(read, part, call, where)
                for (call, where), m in zip(chosen, mismatched, strict=True)
            ]
            if sealed(ask):
                answers = [
                    {"error": JOINT_READ}
                    if on_sealed_rows(call)
                    and reads_outcome_jointly(read, call, answer, ask.blind_outcomes)
                    else answer
                    for call, answer in zip(allowed, answers, strict=True)
                ]
    computed = iter(answers)
    return [
        {"error": REFUSED_BEFORE_UNSEAL} if no else {"error": NOT_BLIND} if b else next(computed)
        for no, b in zip(refused, blind, strict=True)
    ]


# -- before the Lock: the values of every column are read on the exploration rows --------------

#: The part of the split every value is read on before the Lock, and what an answer the gate read
#: there says under ``rows``.
EXPLORATION = "exploration"
#: How the gate gives a call the exploration rows: as its ``rows`` argument, or as the only rows of
#: the table.
_ROWS, _PART = "rows", "part"


def explored(ask: TableAsk) -> bool:
    """Whether the calls of ``ask`` read the values of a column on the exploration rows alone: the
    run has a split (``TableAsk.split``), and no Lock sealed its results nor were they unsealed.
    Until the question names an outcome every column may be one, so this holds for each column."""
    return ask.split is not None and not ask.unsealed and not sealed(ask)


def on_exploration(call: TableCall, ask: TableAsk) -> tuple[TableCall, str | None]:
    """``call`` as it reads the exploration rows of the run's split, and how the gate gives them:
    None when the call is read as asked (it reads no value, it names those rows already, or the
    ask is not ``explored``), ``_ROWS`` when its ``rows`` argument now names them, ``_PART`` when
    it is computed on them alone. A call that names other rows, or the rows of another split, is
    read on the run's exploration rows; it is never refused for it."""
    if not explored(ask) or not reads_values(call):
        return call, None
    rows = {**(ask.split or {}), "parts": [EXPLORATION]}
    if call.args.get("rows") == rows:
        return call, None
    if "rows" in call.args or call.op in COUNTS_EVERY_ROW:
        return call.model_copy(update={"args": {**call.args, "rows": rows}}), _ROWS
    return call, _PART


def _exploration_part(frame: pd.DataFrame, ask: TableAsk) -> pd.DataFrame | None:
    """The exploration rows of ``frame`` under the run's split; None when the split cannot be drawn
    on it (a unit column the table lacks, a split that names no seed)."""
    try:
        return _part_rows(frame, Rows.model_validate({**(ask.split or {}), "parts": [EXPLORATION]}))
    except ValueError:
        return None


def _answer_on(
    frame: pd.DataFrame, part: pd.DataFrame | None, call: TableCall, where: str | None
) -> dict[str, Any]:
    """The answer of ``call`` over ``frame``, or over ``part`` when the gate gives it the
    exploration rows alone. An answer the gate read on those rows says so under ``rows``."""
    if where == _PART and part is None:
        return {"error": UNKNOWN_COLUMN}
    (answer,) = answer_calls(part if where == _PART else frame, [call])
    if where is None or set(answer) == {"error"}:
        return answer
    return {**answer, "rows": EXPLORATION}


# -- the blind guard: what a sealed run may compute on rows other than the exploration part ---


def sealed(ask: TableAsk) -> bool:
    """Whether ``ask`` is made while the results of a locked analysis are sealed."""
    return bool(ask.blind_outcomes) and not ask.unsealed


def on_sealed_rows(call: TableCall) -> bool:
    """Whether ``call`` reads rows other than the exploration part: every row when it names no
    part, or a named part that is not the exploration part."""
    if call.op == "estimate":  # it reads the exploration rows and no others, whatever it is asked
        return False
    rows = call.args.get("rows")
    parts = rows.get("parts") if isinstance(rows, dict) else None
    return not parts or any(part != "exploration" for part in parts)


def declares_outcomes(op: str, args: dict[str, Any], outcomes: list[str]) -> bool:
    """Whether operation ``op`` is outcome-blind and its ``args`` declare every one of
    ``outcomes``, so that it keeps each of them out of a joint read."""
    declared = args.get("outcomes")
    named = {str(o) for o in declared} if isinstance(declared, list) else set()
    return OUTCOME_BLIND.get(op, False) and set(outcomes) <= named


def blind_refused(ask: TableAsk) -> list[bool]:
    """For each call of ``ask``, whether the seal refuses it: the results are sealed, the call
    reads sealed rows, and its operation is not outcome-blind or does not declare every outcome."""
    if not sealed(ask):
        return [False] * len(ask.calls)
    return [
        on_sealed_rows(c) and not declares_outcomes(c.op, c.args, ask.blind_outcomes)
        for c in ask.calls
    ]


def outcome_shuffled(
    frame: pd.DataFrame, outcomes: list[str], within: np.ndarray | None, seed: int = GUARD_SEED
) -> pd.DataFrame:
    """``frame`` with the present values of each outcome shuffled among the rows where it is
    present, separately inside and outside the rows ``within`` marks (all rows when None). The
    empty cells stay where they are, so each outcome keeps its distribution on the rows a call
    reads and its empty cells, and loses every relation with the other columns."""
    rng = np.random.default_rng(seed)
    groups = [np.ones(len(frame), bool)] if within is None else [within, ~within]
    out = frame.copy()
    for name in outcomes:
        if name not in out.columns:
            continue
        values = out[name].to_numpy(dtype=object, copy=True)
        present = out[name].notna().to_numpy()
        for group in groups:
            rows = np.flatnonzero(group & present)
            values[rows] = values[rows[rng.permutation(len(rows))]]
        out[name] = pd.Series(values, index=out.index).astype(frame[name].dtype)
    return out


def _within(frame: pd.DataFrame, call: TableCall) -> np.ndarray | None:
    """The rows ``call`` reads when it names parts of the split, as a mask over ``frame``."""
    rows = call.args.get("rows")
    if not isinstance(rows, dict):
        return None
    try:
        kept = _part_rows(frame, Rows.model_validate(rows)).index
    except ValueError:  # the answer is an error already; the shuffle needs no part
        return None
    return frame.index.isin(kept)


def same_answer(left: Any, right: Any) -> bool:
    """Whether two answers are the same, numbers up to the rounding of a sum taken in another
    order."""
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(same_answer(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(same_answer, left, right))
    if isinstance(left, bool) or isinstance(right, bool):
        return left == right
    if isinstance(left, int | float) and isinstance(right, int | float):
        if math.isnan(left) or math.isnan(right):
            return math.isnan(left) and math.isnan(right)
        return math.isclose(left, right, rel_tol=1e-9, abs_tol=1e-12)
    return left == right


def reads_outcome_jointly(
    frame: pd.DataFrame, call: TableCall, answer: dict[str, Any], outcomes: list[str]
) -> bool:
    """Whether ``answer`` (of ``call`` over ``frame``) reads an outcome together with another
    column: the same call over ``frame`` with the outcomes' values shuffled among their rows gives
    another answer. An error answer reads nothing."""
    if set(answer) == {"error"}:
        return False
    shuffled = outcome_shuffled(frame, outcomes, _within(frame, call))
    return not same_answer(answer, OPS[call.op](shuffled, call.args))


#: The answers of a call the gate did not compute: the seal's refusal, the tier's refusal before
#: the unseal (it is checked first), and a scramble that could not be made.
_GATE_REFUSALS = (NOT_BLIND, REFUSED_BEFORE_UNSEAL, SCRAMBLE_IMPOSSIBLE)


def check_sealed(answers: list[dict[str, Any]], ask: TableAsk) -> None:
    """``FirewallError`` when an answer to a call the seal refuses is anything but a refusal of
    the gate: the runner checks again, apart from the computation, that nothing else left."""
    refusals = [{"error": text} for text in _GATE_REFUSALS]
    if not answers:
        return  # a job that failed answers nothing
    if len(answers) != len(ask.calls):
        # an answer out of place could be read as the answer of another call
        raise FirewallError("the answers do not match the calls one to one")
    for answer, refused in zip(answers, blind_refused(ask), strict=True):
        if refused and answer not in refusals:
            raise FirewallError("a call that is not outcome-blind answered while sealed")


def blind_call(
    frame: pd.DataFrame, op: str, args: dict[str, Any], outcomes: list[str]
) -> dict[str, Any]:
    """The answer of operation ``op`` over ``frame`` (sealed rows a stage holds) while the results
    of an analysis of ``outcomes`` are sealed: ``NOT_BLIND`` when the operation is not
    outcome-blind or does not declare every outcome, ``JOINT_READ`` when the blind guard finds the
    answer reading an outcome with another column, otherwise the answer under the rules of
    ``screened_call``."""
    if not declares_outcomes(op, args, outcomes):
        return {"error": NOT_BLIND}
    answer = OPS[op](frame, args)
    if reads_outcome_jointly(frame, TableCall(op=op, args=args), answer, outcomes):
        return {"error": JOINT_READ}
    return _screened(frame, op, args, answer)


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
    return _screened(frame, op, args, (_UNLISTED.get(op) or OPS[op])(frame, args))


def screen_answer(
    frame: pd.DataFrame, op: str, args: dict[str, Any], answer: dict[str, Any]
) -> dict[str, Any]:
    """``answer`` of ``op``, which a caller computed over ``frame`` itself, under the rules of
    ``screened_call``: the answer, or ``WITHHELD`` when it names a cell or level the rules keep."""
    return _screened(frame, op, args, answer)


def _screened(
    frame: pd.DataFrame, op: str, args: dict[str, Any], answer: dict[str, Any]
) -> dict[str, Any]:
    """``answer`` of ``op`` when it passes the rules of ``screened_call``, else ``WITHHELD``."""
    found = args.get("min_cell")
    floor = found if isinstance(found, int) and not isinstance(found, bool) else 0
    min_cell = max(DEFAULT_MIN_CELL, floor)
    levels = level_labels(frame, min_cell) if op in _LEVEL_OPS else set()
    names = TableNames(frozenset(str(c) for c in frame.columns), frozenset(levels))
    try:
        _check(answer, _request_strings(args), names)
    except FirewallError:
        return {"error": WITHHELD}
    return answer
