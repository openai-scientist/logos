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
from logos_analysis.sandbox import Control, Limits, Sandbox, SandboxError, Search
from logos_contract import JobRequest, JobResult
from logos_contract.jobs import BundleErrorType, BundleHook, BundleResult, NotComputed
from logos_tables.masks import as_missing
from logos_tables.ops import stored
from logos_tables.reading import read_dataset
from logos_tables.split import (
    CONFIRMATION,
    EXPLORATION,
    split_digests,
    split_labels,
    split_seed,
)
from pydantic import ValidationError

from logos_runner import __version__
from logos_runner.datasets import file_sha256
from logos_runner.firewall import known_module

#: Most distinct values of an exposure column whose values count as levels.
_MAX_LEVELS = 20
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
    code: NotComputed, found: BundleResult | None = None, missing: list[str] | None = None
) -> JobResult:
    return JobResult(
        status="not_computed",
        not_computed=code,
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
        return _not_computed("disclosure")
    purpose = ask.purpose
    if purpose == "confirm" and (
        ask.commit_sha256 is None
        or hashlib.sha256(ask.code.encode("utf-8")).hexdigest() != ask.commit_sha256
    ):  # only the code a commit names reads the confirmation rows
        return _not_computed("bundle_mismatch")
    frame = as_missing(stored(read_dataset(path, ask.filename, ask.max_unpacked_bytes).frame))
    unit = ask.split.unit_column
    control = ask.control
    named = {*ask.columns, *ask.split.outcomes, *([unit] if unit else [])}
    if control is not None:
        named |= set(control.exposure)
    absent = sorted(named - {str(c) for c in frame.columns})
    if absent:
        return _not_computed("missing_variable", missing=absent[:64])
    if control is not None and not set(control.exposure) <= set(ask.columns):
        return _not_computed(
            "missing_variable", missing=sorted(set(control.exposure) - set(ask.columns))[:64]
        )
    try:
        labels = split_labels(
            len(frame),
            request.snapshot_sha256,
            ask.split.fractions,
            None if unit is None else frame[unit],
            frame,
            ask.split.outcomes,
        )
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return _not_computed("split_mismatch")
    if ask.split_mask_sha256 not in split_digests(labels):  # None too: no run split, no rows
        return _not_computed("split_mismatch")
    wanted = CONFIRMATION if purpose == "confirm" else EXPLORATION
    part = frame.loc[labels == wanted, ask.columns].reset_index(drop=True)
    n_rows = len(part)
    if n_rows == 0:
        return _not_computed("too_few_rows")
    if purpose != "search" and _small_exposure_level(part, ask, control, ask.min_cell):
        return _not_computed("disclosure")
    parquet = BytesIO()
    part.to_parquet(parquet, index=False)
    seconds = request.limits.max_seconds - (time.monotonic() - started)
    if seconds <= 0:
        return _not_computed("timeout")
    limits = Limits(
        seconds,
        None
        if control is None
        else Control(list(control.exposure), control.k, control.seed, control.alpha),
        Search(ask.folds, split_seed(request.snapshot_sha256), ask.outcome, ask.exposure)
        if purpose == "search"
        else None,
    )
    return _result(sandbox.run(ask.code, parquet.getvalue(), limits), n_rows, purpose, ask.min_cell)


def _small_exposure_level(part: Any, ask: Any, control: Any, min_cell: int) -> bool:
    """Whether a level of the exposure has fewer than ``min_cell`` rows in the part handed over.
    The runner counts them itself, in the rows it gives the code. A column whose every value is a
    number and that has more than ``_MAX_LEVELS`` distinct values (a measured exposure) has no
    levels to count; the file's values arrive as text, so a number is told by its value, not by
    the column's type."""
    names = [*([ask.exposure] if ask.exposure else []), *(control.exposure if control else [])]
    for name in dict.fromkeys(names):
        if name not in part.columns:
            continue
        column = part[name].dropna()
        numbers = pd.to_numeric(column, errors="coerce")
        if numbers.notna().all() and numbers.nunique() > _MAX_LEVELS:
            continue
        if (column.value_counts() < min_cell).any():
            return True
    return False


def _result(
    found: dict | SandboxError, n_rows: int, purpose: str = "explore", min_cell: int = 5
) -> JobResult:
    """The job result of what the sandbox gave, read as untrusted. A search gives diagnostics and
    never an estimate, whatever the container wrote; the other purposes give an estimate. An
    estimate whose own ``n_used`` is below ``min_cell`` is withheld; its larger ``n_used`` is the
    code's statement, which the result marks as such."""
    if isinstance(found, SandboxError):
        return _not_computed(_SANDBOX_CODES[found.kind])
    error = found.get("error")
    if error is not None:
        failure = _failure(error)
        if failure is None:
            return _not_computed("error")
        code: NotComputed = "undeclared_column" if failure["type"] == _UNDECLARED else "error"
        return _not_computed(code, BundleResult(n_rows=n_rows, error=failure))
    searching = purpose == "search"
    try:
        result = BundleResult(
            n_rows=n_rows,
            estimate=None if searching else found.get("estimate"),
            negative_control=None if searching else found.get("negative_control"),
            diagnostics=found.get("diagnostics") if searching else None,
        )
    except ValidationError:
        return _not_computed("error")
    if searching:
        if result.diagnostics is None:
            return _not_computed("error")
        return JobResult(status="done", bundle=result, runner_version=__version__)
    if result.estimate is None or result.estimate.n_used > n_rows:
        return _not_computed("error")
    if result.estimate.n_used < min_cell:
        return _not_computed("disclosure")
    result.support = "stated_by_code"
    return JobResult(status="done", bundle=result, runner_version=__version__)


def _failure(error: Any) -> dict[str, Any] | None:
    """The type, line and phase of a failure the container reported, and the module of a failed
    import when the closed list holds it; None when it is not a failure."""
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
    if kind in ("ImportError", "ModuleNotFoundError") and isinstance(error.get("module"), str):
        failure["module"] = known_module(error["module"])
    if kind == "AttributeError" and error.get("hook") in _HOOKS:
        failure["hook"] = error["hook"]
    return failure
