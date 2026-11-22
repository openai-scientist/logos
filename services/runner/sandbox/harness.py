"""Runs one analysis bundle inside the sandbox image.

Reads a tar of ``bundle.py``, ``input.parquet`` and ``params.json`` on stdin, writes the bundle
into the scratch folder (a tmpfs) and the result as JSON on stdout. While the bundle runs, its own
output goes to stderr. The bundle defines ``analyze(frame) -> dict`` with the keys
in ``ESTIMATE_KEYS``. It runs on the frame, and for the negative control on ``k`` frames whose
exposure columns are permuted. The result holds the estimate, the control counts and, on a
failure, only the exception type, the line in the bundle and the phase: never a message.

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
    return {"type": name, "line": _line(error, bundle), "phase": phase}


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
    result: dict = {"estimate": None, "negative_control": None, "error": None}
    phase = "load"
    frame = None
    try:
        files = _members(data)
        bundle.write_bytes(files["bundle.py"])
        params = json.loads(files["params.json"].decode("utf-8"))
        frame = pd.read_parquet(io.BytesIO(files["input.parquet"]))
        phase = "import"
        analyze = _load(bundle).analyze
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
        result["estimate"] = result["negative_control"] = None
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
