"""The kernel: one long-lived Python process inside the kernel container, for one study.

It reads one JSON request per line and writes one JSON reply per line, each reply carrying the
``id`` of its request; its first line, before any request, is ``{"id": "hello", ...}`` with the
versions of its libraries. Each Workspace of the study has its own tables and its own namespace,
so one Workspace never sees the variables of another. The requests:

- ``load`` (``ws``, ``name``, ``parquet`` in base64): the table ``name``; replies its digest.
- ``exec`` (``ws``, ``code``, ``seed``): runs ``code`` in the Workspace's namespace, where each
  table is bound to its name as a fresh copy, so the code reads the tables and never changes them.
- ``step`` (``ws``, ``name``, ``code``, ``seed``): the same, then the value bound to ``name`` is
  the new table; replies its digest.
- ``digest`` (``ws``, ``name``) and ``reset`` (``ws``: the Workspace's tables and namespace go).

Code gives its results with ``emit(name, value)``; they leave in the reply as ``outputs``, made
JSON-native here (a frame becomes its rows, so the host withholds it). Nothing else leaves: what
code prints goes nowhere, and an error leaves as the name of a builtin exception and a line
number, never its message. ``seed()`` returns the seed the host gave the run; the global random
generators are seeded with it before each run, and every math library runs on one thread.

The host reads every reply as untrusted: this file runs with the agent's code in the same
process, so nothing here is a rule of what may leave. That is the host's ``CellDisclosure``.
This file imports only the standard library, numpy, pandas and pyarrow (through pandas).
"""

import os

for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_var] = "1"

import base64  # noqa: E402 - the thread counts above must be set before numpy loads
import builtins  # noqa: E402
import contextlib  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
import traceback  # noqa: E402
from importlib import metadata  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

LIBRARIES = ("numpy", "pandas", "pyarrow", "scipy", "statsmodels", "scikit-learn")
CELL = "<cell>"


class Workspace:
    def __init__(self) -> None:
        self.tables: dict[str, pd.DataFrame] = {}
        self.namespace: dict = {"__builtins__": builtins, "__name__": "__cell__"}


WORKSPACES: dict[str, Workspace] = {}


def versions() -> dict[str, str]:
    found = {"python": sys.version.split()[0]}
    for name in LIBRARIES:
        with contextlib.suppress(metadata.PackageNotFoundError):
            found[name] = metadata.version(name)
    return found


def digest(frame: pd.DataFrame) -> str:
    """The hash of a table: its column names and types, then its values in row order."""
    h = hashlib.sha256()
    h.update(json.dumps([[str(c), str(t)] for c, t in frame.dtypes.items()]).encode("utf-8"))
    h.update(frame.to_csv(index=False, lineterminator="\n").encode("utf-8"))
    return h.hexdigest()


def jsonable(value, depth: int = 0):
    """``value`` as JSON-native data, the same on every run of the same code."""
    if depth > 64:
        raise ValueError("an emitted value is nested too deep")
    if value is None or isinstance(value, bool | str):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, np.generic):
        return jsonable(value.item(), depth + 1)
    if isinstance(value, pd.DataFrame):
        return [jsonable(row, depth + 1) for row in value.to_dict("records")]
    if isinstance(value, pd.Series | pd.Index | np.ndarray):
        return [jsonable(item, depth + 1) for item in value.tolist()]
    if isinstance(value, dict):
        return {str(k): jsonable(v, depth + 1) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [jsonable(item, depth + 1) for item in value]
    if isinstance(value, set | frozenset):
        items = [jsonable(item, depth + 1) for item in value]
        return sorted(items, key=lambda item: json.dumps(item, sort_keys=True))
    return str(value)


def run(ws: Workspace, code: str, seed: int, outputs: dict) -> None:
    namespace = ws.namespace
    for name, frame in ws.tables.items():
        namespace[name] = frame.copy()

    def emit(name, value) -> None:
        if not isinstance(name, str):
            raise TypeError("emit needs a name")
        outputs[name] = jsonable(value)

    def given_seed() -> int:
        random.seed(seed)
        np.random.seed(seed % 2**32)
        return seed

    namespace["emit"], namespace["seed"] = emit, given_seed
    namespace.setdefault("pd", pd)
    namespace.setdefault("np", np)
    random.seed(seed)
    np.random.seed(seed % 2**32)
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        exec(compile(code, CELL, "exec"), namespace)


def handle(request: dict) -> dict:
    op = request["op"]
    ws = WORKSPACES.setdefault(request["ws"], Workspace())
    if op == "load":
        frame = pd.read_parquet(io.BytesIO(base64.b64decode(request["parquet"])))
        ws.tables[request["name"]] = frame
        return {"digest": digest(frame), "n": len(frame)}
    if op == "digest":
        return {"digest": digest(ws.tables[request["name"]])}
    if op == "reset":
        WORKSPACES.pop(request["ws"], None)
        return {}
    if op in ("exec", "step"):
        outputs: dict = {}
        if op == "step" and request["name"] not in ws.tables:
            raise KeyError("no such table")
        run(ws, request["code"], int(request["seed"]), outputs)
        found: dict = {"outputs": outputs}
        if op == "step":
            table = ws.namespace.get(request["name"])
            if not isinstance(table, pd.DataFrame):
                raise TypeError("a step must leave a table under its name")
            ws.tables[request["name"]] = table.copy()
            found["digest"] = digest(table)
        return found
    raise ValueError("unknown op")


def error(exc: BaseException) -> dict:
    """The error of a request, without its message: a builtin exception's name and the line of
    the code where it rose."""
    kind = type(exc)
    name = kind.__name__ if kind.__module__ == "builtins" else "Exception"
    line = None
    if isinstance(exc, SyntaxError) and exc.filename == CELL:
        line = exc.lineno
    for frame in traceback.extract_tb(exc.__traceback__):
        if frame.filename == CELL:
            line = frame.lineno
    return {"ok": False, "error": name, "line": line}


def main() -> None:
    # The protocol keeps the process's own stdin and stdout; the code's fd 0 and 1 are /dev/null,
    # so what it prints or reads never mixes with a reply.
    requests = os.fdopen(os.dup(0), "r", encoding="utf-8")
    replies = os.fdopen(os.dup(1), "w", encoding="utf-8")
    null = os.open(os.devnull, os.O_RDWR)
    os.dup2(null, 0)
    os.dup2(null, 1)
    sys.stdin = open(os.devnull, encoding="utf-8")  # noqa: SIM115 - lives as long as the kernel
    sys.stdout = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115

    def reply(found: dict) -> None:
        replies.write(json.dumps(found, allow_nan=False) + "\n")
        replies.flush()

    reply({"id": "hello", "ok": True, "versions": versions()})
    for line in requests:
        if not line.strip():
            continue
        rid = None
        try:
            request = json.loads(line)
            rid = request.get("id")
            found = {"ok": True, **handle(request)}
        except BaseException as exc:  # noqa: BLE001 - the kernel outlives a failing cell
            found = error(exc)
        try:
            reply({"id": rid, **found})
        except (TypeError, ValueError) as exc:
            reply({"id": rid, **error(exc)})


if __name__ == "__main__":
    main()
