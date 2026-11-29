"""Runs one analysis bundle inside the sandbox image.

Reads a tar of ``bundle.py``, ``input.parquet`` and ``params.json`` on stdin, writes the bundle
into the scratch folder (a tmpfs) and the result as JSON on stdout. While the bundle runs, its own
output goes to stderr. The bundle defines ``analyze(frame) -> dict`` with the keys
in ``ESTIMATE_KEYS``. It runs on the frame, and for the negative control on ``k`` frames whose
exposure columns are permuted. The result holds the estimate, the control counts and, on a
failure, the exception type, the line in the bundle, the phase and the exception's text (and, for
an import that failed, the name of the module). The text can hold a value of the data; the runner
scrubs it before it leaves.
With ``search`` in the params the harness instead scores the bundle's fit hooks by k-fold
(``diagnose``) and returns the diagnostics it computed, no estimate.

This file imports nothing but the standard library, numpy and pandas: the image holds nothing of
the runner."""

from __future__ import annotations

import importlib.util
import io
import json
import math
import os
import re
import sys
import tarfile
import tempfile
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

INPUTS = ("bundle.py", "input.parquet", "params.json")
ESTIMATE_KEYS = ("value", "ci_low", "ci_high", "ci90_low", "ci90_high", "p_value", "n_used")
UNDECLARED_COLUMN = "undeclared_column"
BAD_OUTPUT = "BadOutput"
_TYPE_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,60}$")
_MESSAGE_CHARS = 600


class BadOutput(Exception):
    """``analyze`` returned something that is not an estimate."""


def _estimate(output: object) -> dict:
    """The seven estimate numbers of ``output``; ``BadOutput`` for a missing key, a value that
    is not a finite number or a p-value outside 0..1."""
    if not isinstance(output, dict) or any(key not in output for key in ESTIMATE_KEYS):
        raise BadOutput
    estimate = {}
    for key in ESTIMATE_KEYS:
        value = output[key]
        if isinstance(value, bool) or not isinstance(value, int | float | np.number):
            raise BadOutput
        value = float(value)
        if not math.isfinite(value):
            raise BadOutput
        estimate[key] = value
    if not 0.0 <= estimate["p_value"] <= 1.0 or estimate["n_used"] < 0:
        raise BadOutput
    estimate["n_used"] = int(estimate["n_used"])
    return estimate


def _line(error: BaseException, bundle: Path) -> int | None:
    """The line of the innermost frame that lies in the bundle file."""
    line = None
    for frame in traceback.extract_tb(error.__traceback__):
        if Path(frame.filename).resolve() == bundle.resolve():
            line = frame.lineno
    return line


def _error(error: BaseException, bundle: Path, phase: str, frame: pd.DataFrame | None) -> dict:
    name = type(error).__name__
    if isinstance(error, KeyError) and frame is not None and error.args:
        try:
            declared = error.args[0] in frame.columns
        except TypeError:  # an unhashable key is not a column name
            declared = False
        if not declared:
            name = UNDECLARED_COLUMN
    if not _TYPE_NAME.match(name):
        name = "Error"
    found = {"type": name, "line": _line(error, bundle), "phase": phase}
    if text := str(error).strip():
        found["message"] = text[:_MESSAGE_CHARS]
    if isinstance(error, ImportError) and isinstance(error.name, str):
        # the top-level module the import named; the runner keeps it only when it is on its list
        found["module"] = error.name.split(".", 1)[0]
    return found


def _load(bundle: Path):
    spec = importlib.util.spec_from_file_location("bundle", bundle)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _permuted(frame: pd.DataFrame, exposure: list[str], rng) -> pd.DataFrame:
    order = rng.permutation(len(frame))
    out = frame.copy()
    for column in exposure:
        out[column] = frame[column].to_numpy()[order]
    return out


#: Probabilities are held inside these bounds before a log or a weight is taken.
_PROBABILITY_FLOOR = 1e-6
_WEIGHT_FLOOR = 0.01


def _predictions(hook, model, test: pd.DataFrame) -> np.ndarray:
    """What a ``predict_*`` hook gave for the rows of ``test``: one finite number per row."""
    out = np.asarray(hook(model, test.copy()), dtype=float)
    if out.shape != (len(test),) or not np.isfinite(out).all():
        raise BadOutput
    return out


def fold_numbers(rows: int, folds: int, seed: int) -> np.ndarray:
    """The fold of each row: a seeded permutation dealt round-robin, so folds differ by one row."""
    return np.random.default_rng(seed).permutation(rows) % folds


def _smd_max(frame: pd.DataFrame, skip: list[str], exposed: np.ndarray, p: np.ndarray):
    """The largest standardised mean difference of the numeric covariates between the exposure
    groups after inverse-probability weighting; none when no covariate varies."""
    weight = np.where(
        exposed == 1, 1 / np.clip(p, _WEIGHT_FLOOR, 1), 1 / np.clip(1 - p, _WEIGHT_FLOOR, 1)
    )
    worst = None
    short = False
    for name in frame.columns:
        if name in skip:
            continue
        x = pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float)
        ok = np.isfinite(x)
        if not ok.any():
            continue
        treated, control = ok & (exposed == 1), ok & (exposed == 0)
        if treated.sum() < 2 or control.sum() < 2:
            short = True
            continue
        spread = math.sqrt((np.var(x[treated], ddof=1) + np.var(x[control], ddof=1)) / 2)
        if spread == 0:
            continue
        gap = abs(
            np.average(x[treated], weights=weight[treated])
            - np.average(x[control], weights=weight[control])
        )
        worst = max(worst or 0.0, gap / spread)
    return worst, short and worst is None


def _coded_exposure(values: pd.Series) -> np.ndarray | None:
    """A two-level text exposure as 0/1: the level that sorts first (case-folded) is the
    reference, 0, and the other is the exposed level, 1; a missing value stays missing. None
    when the column does not hold exactly two levels."""
    present = values.dropna().astype(str)
    levels = sorted(present.unique(), key=lambda s: (s.casefold(), s))
    if len(levels) != 2:
        return None
    coded = np.where(values.isna(), np.nan, (values.astype(str) == levels[1]).astype(float))
    return coded.astype(float)


def diagnose(module, frame: pd.DataFrame, search: dict, bundle: Path | None = None) -> dict:
    """Score the hooks of a bundle by k-fold over ``frame``; every number is computed here, from
    the predictions the hooks gave for rows they were not fitted on.

    The bundle defines ``fit_outcome(train) -> model`` and ``predict_outcome(model, test) ->
    array``; with an exposure it also defines ``fit_exposure`` and ``predict_exposure``. A fold
    whose hook raises or returns something that is not one finite number per row is a failure of
    that fold; the others still count, and the first such failure is returned as ``fold_error``
    (its type, its line in ``bundle`` and its text) so the code can be repaired. A held-out
    exposure probability outside ``search["overlap_bounds"]`` counts as lacking overlap; the
    bounds come with the run, and the harness holds no default of its own."""
    outcome, exposure, k = search["outcome"], search.get("exposure"), search["folds"]
    hooks = [(module.fit_outcome, module.predict_outcome)]
    if exposure is not None:
        hooks.append((module.fit_exposure, module.predict_exposure))
    y = pd.to_numeric(frame[outcome], errors="coerce").to_numpy(dtype=float)
    a = None
    if exposure is not None:
        a = pd.to_numeric(frame[exposure], errors="coerce").to_numpy(dtype=float)
    binary = a is not None and set(np.unique(a[np.isfinite(a)])) <= {0.0, 1.0}
    fold = fold_numbers(len(frame), k, search["seed"])
    predicted = [np.full(len(frame), np.nan) for _ in hooks]
    failures = 0
    fold_error = None
    for number in range(k):
        test = np.flatnonzero(fold == number)
        train = frame.iloc[np.flatnonzero(fold != number)]
        try:
            gave = [
                _predictions(predict, fit(train.copy()), frame.iloc[test]) for fit, predict in hooks
            ]
        except Exception as error:  # a fold the hooks cannot fit is counted, not hidden
            failures += 1
            if fold_error is None:
                fold_error = _error(error, bundle or Path(), "analyze", None)
            continue
        for column, values in zip(predicted, gave, strict=True):
            column[test] = values
    seen = np.isfinite(predicted[0]) & np.isfinite(y)
    outcome_loss = float(np.mean((y[seen] - predicted[0][seen]) ** 2)) if seen.any() else None
    exposure_loss = overlap = smd = None
    not_applicable: dict[str, str] = {}
    unresolved: dict[str, str] = {}  # a measure that could apply but has no value, and why
    measures = ("exposure_cv_loss", "overlap_outside_share", "smd_max")
    if exposure is None:
        for measure in measures:
            not_applicable[measure] = "no_exposure"
    elif not np.isfinite(a).any():  # a text exposure: two levels read as 0/1, else not computed
        a = _coded_exposure(frame[exposure])
        if a is None:
            for measure in measures:
                unresolved[measure] = "exposure_levels"
        else:
            binary = True
    if exposure is not None and a is not None and not unresolved:
        a_hat = predicted[1]
        seen_a = np.isfinite(a_hat) & np.isfinite(a)
        if not binary:  # a continuous exposure has a loss but no overlap and no balance
            not_applicable["overlap_outside_share"] = "exposure_not_binary"
            not_applicable["smd_max"] = "exposure_not_binary"
            if seen_a.any():
                exposure_loss = float(np.mean((a[seen_a] - a_hat[seen_a]) ** 2))
        elif seen_a.any():
            p = np.clip(a_hat[seen_a], _PROBABILITY_FLOOR, 1 - _PROBABILITY_FLOOR)
            hit = a[seen_a]
            exposure_loss = float(-np.mean(hit * np.log(p) + (1 - hit) * np.log(1 - p)))
            low, high = search["overlap_bounds"]
            overlap = float(np.mean((a_hat[seen_a] < low) | (a_hat[seen_a] > high)))
            covariates = frame[seen_a].reset_index(drop=True)
            smd, short = _smd_max(covariates, [outcome, exposure], hit, a_hat[seen_a])
            if smd is None:
                if short:
                    unresolved["smd_max"] = "too_few_rows"
                else:
                    not_applicable["smd_max"] = "no_covariate"
        else:
            for measure in measures if binary else measures[:1]:
                unresolved[measure] = "no_fold_scored"
    if exposure is not None and a is not None:
        # a value that is not finite is a failed computation, not a number
        values = {
            "exposure_cv_loss": exposure_loss,
            "overlap_outside_share": overlap,
            "smd_max": smd,
        }
        for measure, value in values.items():
            if value is not None and not math.isfinite(value):
                values[measure] = None
                unresolved[measure] = "non_finite"
        exposure_loss, overlap, smd = values.values()
    status = {}
    for measure, value in (
        ("exposure_cv_loss", exposure_loss),
        ("overlap_outside_share", overlap),
        ("smd_max", smd),
    ):
        if value is not None:
            status[measure] = "computed"
        elif measure in not_applicable:
            status[measure] = "not_applicable"
        elif unresolved.get(measure) == "non_finite":
            status[measure] = "failed"
        elif unresolved.get(measure) == "too_few_rows":
            status[measure] = "indeterminate"
        else:
            status[measure] = "not_computed"
            unresolved.setdefault(measure, "no_fold_scored")
    return {
        "outcome_cv_loss": outcome_loss,
        "exposure_cv_loss": exposure_loss,
        "overlap_outside_share": overlap,
        "smd_max": smd,
        "not_applicable": not_applicable,
        "status": status,
        "status_reason": unresolved,
        "converged": failures == 0 and outcome_loss is not None,
        "fold_failures": failures,
        "fold_error": fold_error,
        "folds": k,
    }


def _members(data: bytes) -> dict[str, bytes]:
    """The three known members of the input tar, by name; nothing else is read."""
    found = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tar:
        for member in tar.getmembers():
            if member.name in INPUTS and member.isfile():
                found[member.name] = tar.extractfile(member).read()
    return found


def run(data: bytes, scratch: Path) -> dict:
    """Run the bundle in the input tar ``data``, writing it into ``scratch``; returns the result."""
    bundle = scratch / "bundle.py"
    result: dict = {"estimate": None, "negative_control": None, "diagnostics": None, "error": None}
    phase = "load"
    frame = None
    try:
        files = _members(data)
        bundle.write_bytes(files["bundle.py"])
        params = json.loads(files["params.json"].decode("utf-8"))
        frame = pd.read_parquet(io.BytesIO(files["input.parquet"]))
        phase = "import"
        module = _load(bundle)
        search = params.get("search")
        if search:
            # A search bundle is scored, never run for an estimate: ``analyze`` is not called.
            phase = "analyze"
            wanted = ["fit_outcome", "predict_outcome"]
            if search.get("exposure") is not None:
                wanted += ["fit_exposure", "predict_exposure"]
            for hook in wanted:
                if not hasattr(module, hook):  # named before scoring, so the repair can add it
                    result["error"] = {
                        "type": "AttributeError",
                        "line": None,
                        "phase": phase,
                        "hook": hook,
                    }
                    break
            else:
                result["diagnostics"] = diagnose(module, frame, search, bundle)
            return result
        analyze = module.analyze
        phase = "analyze"
        result["estimate"] = _estimate(analyze(frame.copy()))
        control = params.get("control")
        if control and control["k"] > 0:
            phase = "control"
            rng = np.random.default_rng(control["seed"])
            significant = 0
            for _ in range(control["k"]):
                permuted = _permuted(frame, control["exposure"], rng)
                if _estimate(analyze(permuted))["p_value"] < control["alpha"]:
                    significant += 1
            result["negative_control"] = {"k": control["k"], "n_significant": significant}
    except BadOutput as error:
        result["error"] = {"type": BAD_OUTPUT, "line": _line(error, bundle), "phase": phase}
    except BaseException as error:  # the bundle is not trusted: whatever it raises ends only it
        result["error"] = _error(error, bundle, phase, frame)
    if result["error"] is not None:
        result["estimate"] = result["negative_control"] = result["diagnostics"] = None
    return result


def main() -> None:
    data = sys.stdin.buffer.read()
    # The result leaves on the stdout the harness keeps; the bundle's fd 1 and sys.stdout are
    # stderr, so its prints never mix with the result.
    sys.stdout.flush()
    result_fd = os.dup(1)
    os.dup2(2, 1)
    scratch = Path(tempfile.mkdtemp(prefix="work-"))
    result = run(data, scratch)
    with os.fdopen(result_fd, "w", encoding="utf-8") as out:
        out.write(json.dumps(result))


if __name__ == "__main__":
    main()
