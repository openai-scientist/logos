"""The ``bundle`` job: analysis code run in the sandbox over one part of a table.

The runner draws the split from the file in hand, seeded by its digest, and computes nothing
unless that split labels the rows as the run's split does (the digest the Platform set). An
``explore`` or ``search`` bundle gets the asked columns of the exploration rows alone: no
confirmation or reserve row reaches it, and a search returns diagnostics, never an estimate. A
``confirm`` bundle gets the confirmation rows, and only when the SHA-256 of its code is the one
the Platform set from a commit; any other code is ``bundle_mismatch``. The run stops at the
job's ``max_seconds``. What the container wrote is read as untrusted: only the fields of
``BundleResult`` leave, and an exception type outside ``BundleErrorType`` leaves as ``Error``."""

from __future__ import annotations

import hashlib
import time
import typing
from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd
from logos_analysis.frame import derive, prepare_part
from logos_analysis.registry import NotComputedError
from logos_analysis.sandbox import Control, Limits, Sandbox, SandboxError, Search
from logos_contract import JobRequest, JobResult
from logos_contract.disclosure import DEFAULT_MIN_CELL, Finding, small_cells, small_level
from logos_contract.jobs import (
    BundleErrorType,
    BundleHook,
    BundleResult,
    NotComputed,
    RefusalCause,
    RefusalRule,
    input_columns,
)
from logos_tables.masks import as_missing
from logos_tables.ops import cleaned, stored
from logos_tables.reading import read_dataset
from logos_tables.recipe import RecipeError, kept_words
from logos_tables.split import (
    CONFIRMATION,
    EXPLORATION,
    LEGACY_COPY_RULE,
    split_digests,
    split_labels,
    split_seed,
)
from pydantic import ValidationError

from logos_runner import __version__
from logos_runner.datasets import file_sha256
from logos_runner.firewall import known_module, message_vocabulary, scrub_message

_ERROR_TYPES = frozenset(typing.get_args(BundleErrorType))
_HOOKS = frozenset(typing.get_args(BundleHook))
#: The harness's word for a key that is not a column of the frame.
_UNDECLARED = "undeclared_column"
_SANDBOX_CODES: dict[str, NotComputed] = {
    "sandbox_unavailable": "sandbox_unavailable",
    "timeout": "timeout",
    "failed": "error",
}


def _not_computed(
    code: NotComputed,
    rule: RefusalRule,
    found: BundleResult | None = None,
    missing: list[str] | None = None,
    *,
    column: str | None = None,
    min_cell: int | None = None,
) -> JobResult:
    """A job that computed nothing, with the rule behind it. ``min_cell`` is named, never the
    count or the level that fell below it."""
    return JobResult(
        status="not_computed",
        not_computed=code,
        cause=RefusalCause(rule=rule, column=column, min_cell=min_cell),
        bundle=found,
        missing_columns=missing,
        runner_version=__version__,
    )


def bundle(request: JobRequest, path: Path, sandbox: Sandbox) -> JobResult:
    """The result of the request's bundle over the exploration rows of the file at ``path``."""
    started = time.monotonic()
    ask = request.bundle
    if file_sha256(path) != request.snapshot_sha256:
        return JobResult(status="snapshot_changed", runner_version=__version__)
    if request.disclosure == "strict":  # free code cannot round what it returns
        return _not_computed("disclosure", "free_code_at_strict_disclosure")
    purpose = ask.purpose
    if purpose == "confirm" and (
        ask.commit_sha256 is None
        or hashlib.sha256(ask.code.encode("utf-8")).hexdigest() != ask.commit_sha256
    ):  # only the code a commit names reads the confirmation rows
        return _not_computed("bundle_mismatch", "code_not_committed")
    recipe = None if ask.input is None else ask.input.recipe
    frame = as_missing(
        stored(read_dataset(path, ask.filename, ask.max_unpacked_bytes).frame),
        None if recipe is None else kept_words(recipe.steps),
    )
    if recipe is not None:  # the table the split is drawn over, as the registry's primary table
        try:
            frame = cleaned(frame, recipe)
        except RecipeError:
            return _not_computed("error", "code_result_unusable")
    unit = ask.split.unit_column
    control = ask.control
    made = {str(step.into) for step in ask.derive}
    read = [n for step in ask.derive for n in step.variables if n not in made]
    named = (input_columns(ask) | set(read)) - made
    if control is not None:
        named |= set(control.exposure) - made
    absent = sorted(named - {str(c) for c in frame.columns})
    if absent:
        return _not_computed(
            "missing_variable", "column_absent", missing=absent[:64], column=absent[0]
        )
    if control is not None and not set(control.exposure) <= set(ask.columns):
        lacking = sorted(set(control.exposure) - set(ask.columns))
        return _not_computed(
            "missing_variable", "column_absent", missing=lacking[:64], column=lacking[0]
        )
    try:
        labels = split_labels(
            len(frame),
            request.snapshot_sha256,
            ask.split.fractions,
            None if unit is None else frame[unit],
            frame,
            ask.split.outcomes,
            ask.split.copy_rule or LEGACY_COPY_RULE,
        )
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return _not_computed("split_mismatch", "split_differs")
    if ask.split_mask_sha256 not in split_digests(labels):  # None too: no run split, no rows
        return _not_computed("split_mismatch", "split_differs")
    wanted = CONFIRMATION if purpose == "confirm" else EXPLORATION
    # a column the plan derives is made on the rows of this part alone, so a z-score never reads
    # the other part's rows
    taken = list(dict.fromkeys([*(c for c in ask.columns if c not in made), *read]))
    if ask.input is not None:  # every column the specification reads, on the part alone
        taken = sorted(named)
    part = frame.loc[labels == wanted, taken].reset_index(drop=True)
    n_rows = len(part)
    if n_rows == 0:
        return _not_computed("too_few_rows", "no_rows_in_part")
    empty: dict[str, int | None] = {}
    if ask.input is not None:
        try:
            part, counted = prepare_part(
                part,
                population=list(ask.input.population),
                drop_rows=list(ask.input.drop_rows),
                declared_missing=ask.input.declared_missing,
                missing_rules=list(ask.input.missing_codes),
                steps=list(ask.derive),
                complete_on=list(ask.input.complete_on),
                keep=list(ask.columns),
            )
        except NotComputedError as error:
            return _not_computed(error.reason, "code_result_unusable")
        empty = {name: _withheld(n, ask.min_cell) for name, n in counted.items()}
        n_rows = len(part)
        if n_rows == 0:
            return _not_computed("too_few_rows", "no_rows_in_part")
    elif ask.derive:
        try:
            part = derive(part, list(ask.derive))
        except NotComputedError as error:
            return _not_computed(error.reason, "code_result_unusable")
        empty = {
            name: _withheld(int(part[name].isna().sum()), ask.min_cell)
            for name in dict.fromkeys(made)
        }
        part = part[ask.columns]
    small = None if purpose == "search" else _small_exposure_level(part, ask, control, ask.min_cell)
    if small is not None:
        return _not_computed(
            "disclosure",
            "small_exposure_level",
            column=small.column,
            min_cell=ask.min_cell,
        )
    parquet = BytesIO()
    part.to_parquet(parquet, index=False)
    seconds = request.limits.max_seconds - (time.monotonic() - started)
    if seconds <= 0:
        return _not_computed("timeout", "sandbox_refused")
    limits = Limits(
        seconds,
        None
        if control is None
        else Control(list(control.exposure), control.k, control.seed, control.alpha),
        Search(ask.folds, split_seed(request.snapshot_sha256), ask.outcome, ask.exposure)
        if purpose == "search"
        else None,
    )
    n_units = None if unit is None else int(frame.loc[labels == wanted, unit].nunique())
    if n_units is not None and n_units < ask.min_cell:
        n_units = None  # a few units is a small cell, so the count stays here
    return _result(
        sandbox.run(ask.code, parquet.getvalue(), limits),
        n_rows,
        purpose,
        ask.min_cell,
        n_units,
        empty,
        message_vocabulary(ask),
    )


def _small_exposure_level(part: Any, ask: Any, control: Any, min_cell: int) -> Finding | None:
    """The level of the exposure with fewer than ``min_cell`` rows in the part handed over, or
    None. The runner counts them itself, in the rows it gives the code. A column whose every value
    is a number and that has many distinct values (a measured exposure) has no levels to count;
    the file's values arrive as text, so a number is told by its value, not by the column's
    type. A numeric column the dataset recorded as a measurement (``ask.measured``) is one too,
    however few distinct values it has."""
    names = [*([ask.exposure] if ask.exposure else []), *(control.exposure if control else [])]
    for name in dict.fromkeys(names):
        if name not in part.columns:
            continue
        column = part[name].dropna()
        numeric = bool(pd.to_numeric(column, errors="coerce").notna().all())
        counts = {str(level): int(n) for level, n in column.value_counts().items()}
        measured = str(name) in ask.measured
        if found := small_level(str(name), counts, min_cell, numeric=numeric, measured=measured):
            return found
    return None


def _result(
    found: dict | SandboxError,
    n_rows: int,
    purpose: str = "explore",
    min_cell: int = DEFAULT_MIN_CELL,
    n_units: int | None = None,
    derived_empty: dict[str, int | None] | None = None,
    known: frozenset[str] = frozenset(),
) -> JobResult:
    """The job result of what the sandbox gave, read as untrusted. A search gives diagnostics and
    never an estimate, whatever the container wrote; the other purposes give an estimate. An
    estimate whose own ``n_used`` is below ``min_cell`` is withheld; its larger ``n_used`` is the
    code's statement, which the result marks as such."""
    if isinstance(found, SandboxError):
        return _not_computed(_SANDBOX_CODES[found.kind], "sandbox_refused")
    error = found.get("error")
    if error is not None:
        failure = _failure(error, known)
        if failure is None:
            return _not_computed("error", "code_result_unusable")
        code: NotComputed = "undeclared_column" if failure["type"] == _UNDECLARED else "error"
        return _not_computed(
            code,
            "code_result_unusable",
            BundleResult(n_rows=n_rows, error=failure, derived_empty=derived_empty or {}),
        )
    searching = purpose == "search"
    diagnostics = found.get("diagnostics") if searching else None
    if isinstance(diagnostics, dict) and "fold_error" in diagnostics:
        # the container's account of a failed fold is read as untrusted, like the run's failure
        diagnostics = {**diagnostics, "fold_error": _failure(diagnostics["fold_error"], known)}
    try:
        result = BundleResult(
            n_rows=n_rows,
            n_units=n_units,
            derived_empty=derived_empty or {},
            estimate=None if searching else found.get("estimate"),
            negative_control=None if searching else found.get("negative_control"),
            diagnostics=diagnostics,
        )
    except ValidationError:
        return _not_computed("error", "code_result_unusable")
    if searching:
        if result.diagnostics is None:
            return _not_computed("error", "code_result_unusable")
        return JobResult(status="done", bundle=result, runner_version=__version__)
    if result.estimate is None or result.estimate.n_used > n_rows:
        return _not_computed("error", "code_result_unusable")
    if small_cells({"n_used": result.estimate.n_used}, min_cell):
        return _not_computed("disclosure", "small_estimate_support", min_cell=min_cell)
    result.support = "stated_by_code"
    return JobResult(status="done", bundle=result, runner_version=__version__)


def _failure(error: Any, known: frozenset[str]) -> dict[str, Any] | None:
    """The type, line and phase of a failure the container reported, and the module of a failed
    import when the closed list holds it; None when it is not a failure. The words of its text
    stay only when ``known`` or the closed vocabulary vouches for them."""
    if not isinstance(error, dict):
        return None
    kind = error.get("type")
    line = error.get("line")
    if line is not None and (not isinstance(line, int) or isinstance(line, bool) or line < 1):
        line = None
    phase = error.get("phase")
    if phase not in ("load", "import", "analyze", "control"):
        return None
    kind = kind if kind in _ERROR_TYPES else "Error"
    failure = {"type": kind, "line": line, "phase": phase}
    if isinstance(error.get("message"), str) and (said := scrub_message(error["message"], known)):
        failure["message"] = said
    if kind in ("ImportError", "ModuleNotFoundError") and isinstance(error.get("module"), str):
        failure["module"] = known_module(error["module"])
    if kind == "AttributeError" and error.get("hook") in _HOOKS:
        failure["hook"] = error["hook"]
    return failure


def _withheld(empty: int, min_cell: int) -> int | None:
    """The rows where a derived column is empty; none when a few rows, which is a small cell."""
    return None if 0 < empty < min_cell else empty
