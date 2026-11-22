"""The ``bundle`` job: analysis code run in the sandbox over the exploration rows of a table.

The runner draws the split from the file in hand, seeded by its digest, and computes nothing
unless that split labels the rows as the run's split does (the digest the Platform set). The
sandbox gets the asked columns of the exploration rows alone: no confirmation or reserve row
reaches it. The run stops at the job's ``max_seconds``. What the container wrote is read as
untrusted: only the fields of ``BundleResult`` leave, and an exception type outside
``BundleErrorType`` leaves as ``Error``."""

from __future__ import annotations

import time
import typing
from io import BytesIO
from pathlib import Path
from typing import Any

from logos_analysis.sandbox import Control, Limits, Sandbox, SandboxError
from logos_contract import JobRequest, JobResult
from logos_contract.jobs import BundleErrorType, BundleResult, NotComputed
from logos_tables.masks import as_missing
from logos_tables.ops import stored
from logos_tables.reading import read_dataset
from logos_tables.split import EXPLORATION, split_digests, split_labels
from pydantic import ValidationError

from logos_runner import __version__
from logos_runner.datasets import file_sha256

_ERROR_TYPES = frozenset(typing.get_args(BundleErrorType))
#: The harness's word for a key that is not a column of the frame.
_UNDECLARED = "undeclared_column"
_SANDBOX_CODES: dict[str, NotComputed] = {
    "sandbox_unavailable": "sandbox_unavailable",
    "timeout": "timeout",
    "failed": "error",
}


def _not_computed(code: NotComputed, found: BundleResult | None = None) -> JobResult:
    return JobResult(
        status="not_computed", not_computed=code, bundle=found, runner_version=__version__
    )


def bundle(request: JobRequest, path: Path, sandbox: Sandbox) -> JobResult:
    """The result of the request's bundle over the exploration rows of the file at ``path``."""
    started = time.monotonic()
    ask = request.bundle
    if file_sha256(path) != request.snapshot_sha256:
        return JobResult(status="snapshot_changed", runner_version=__version__)
    if request.disclosure == "strict":  # free code cannot round what it returns
        return _not_computed("disclosure")
    frame = as_missing(stored(read_dataset(path, ask.filename, ask.max_unpacked_bytes).frame))
    unit = ask.split.unit_column
    control = ask.control
    named = {*ask.columns, *ask.split.outcomes, *([unit] if unit else [])}
    if control is not None:
        named |= set(control.exposure)
    if not named <= {str(c) for c in frame.columns}:
        return _not_computed("missing_variable")
    if control is not None and not set(control.exposure) <= set(ask.columns):
        return _not_computed("missing_variable")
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
    part = frame.loc[labels == EXPLORATION, ask.columns].reset_index(drop=True)
    n_rows = len(part)
    if n_rows == 0:
        return _not_computed("too_few_rows")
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
    )
    return _result(sandbox.run(ask.code, parquet.getvalue(), limits), n_rows)


def _result(found: dict | SandboxError, n_rows: int) -> JobResult:
    """The job result of what the sandbox gave, read as untrusted."""
    if isinstance(found, SandboxError):
        return _not_computed(_SANDBOX_CODES[found.kind])
    error = found.get("error")
    if error is not None:
        failure = _failure(error)
        if failure is None:
            return _not_computed("error")
        code: NotComputed = "undeclared_column" if failure["type"] == _UNDECLARED else "error"
        return _not_computed(code, BundleResult(n_rows=n_rows, error=failure))
    try:
        result = BundleResult(
            n_rows=n_rows,
            estimate=found.get("estimate"),
            negative_control=found.get("negative_control"),
        )
    except ValidationError:
        return _not_computed("error")
    if result.estimate is None or result.estimate.n_used > n_rows:
        return _not_computed("error")
    return JobResult(status="done", bundle=result, runner_version=__version__)


def _failure(error: Any) -> dict[str, Any] | None:
    """The type, line and phase of a failure the container reported; None when it is not one."""
    if not isinstance(error, dict):
        return None
    kind = error.get("type")
    line = error.get("line")
    if line is not None and (not isinstance(line, int) or isinstance(line, bool) or line < 1):
        line = None
    phase = error.get("phase")
    if phase not in ("load", "import", "analyze", "control"):
        return None
    return {"type": kind if kind in _ERROR_TYPES else "Error", "line": line, "phase": phase}
