"""What the platform's code does with each table and at each size, with no model called.

- ``tables``: every public table of the sixty topics through the data core of the Data Workspace
  (read, checked cell by cell against its file, profiled, every check of the suite). What an
  assistant would make of the findings needs a model; that they come out, how many and how fast
  does not.
- ``sizes``: Bank drawn again at 1 thousand to 1 million rows, through the same data core and
  through a locked comparison of groups and of two models, as Design locks and Execution reads
  them (``calibrate.study``). Where it breaks, and how long each part takes.

Each line goes to ``eval/probe.jsonl``, a run that broke as well, with the peak memory of the
process so far (``peak_megabytes``): run one size per command to read it for that size."""

from __future__ import annotations

import json
import sys
import tempfile
import time
import traceback
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from logos_eval import calibrate, tables

Json = dict[str, Any]
KEPT = tables.ROOT / "eval" / "probe.jsonl"
SIZES = (1_000, 10_000, 41_188, 285_000, 1_000_000)


#: the fields of the process's memory counters on Windows, after the first two
SIZES_OF_MEMORY = (
    "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
    "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage",
)  # fmt: skip


def peak_megabytes() -> float:
    """The most memory this process has held so far, as the system counts it."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        *((f, ctypes.c_size_t) for f in SIZES_OF_MEMORY)]  # fmt: skip

        counters = Counters(cb=ctypes.sizeof(Counters))
        psapi, kernel = ctypes.WinDLL("psapi"), ctypes.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
        return round(counters.PeakWorkingSetSize / 1e6, 1)
    import resource

    kilo = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(kilo / (1e6 if sys.platform == "darwin" else 1e3), 1)


def _keep(line: Json) -> Json:
    line["peak_megabytes"] = peak_megabytes()
    held = {}
    if KEPT.exists():
        for text in KEPT.read_text(encoding="utf-8").splitlines():
            x = json.loads(text)
            held[(x["probe"], x["name"])] = x
    held[(line["probe"], line["name"])] = line
    text = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in held.values())
    KEPT.write_text(text, encoding="utf-8", newline="\n")
    return line


def checked(path: Path, outcome: str | None = None, positive: str | None = None) -> Json:
    """The data core on one file: how long, and what it found."""
    from logos_data.record import MemoryRecord
    from logos_dataset.study import check

    started = time.perf_counter()
    if outcome:
        done = check(path, MemoryRecord(), outcome=outcome, positive=positive,
                     seal_text="tail_by_order:0.2")  # fmt: skip
    else:
        done = check(path, MemoryRecord(), allow_unsealed=True)
    kinds: dict[str, int] = {}
    for f in done.findings:
        kinds[f.check] = kinds.get(f.check, 0) + 1
    return {"seconds": round(time.perf_counter() - started, 1), "findings": len(done.findings),
            "by_check": dict(sorted(kinds.items()))}  # fmt: skip


def _broke(error: BaseException) -> Json:
    where = traceback.extract_tb(error.__traceback__)[-1]
    return {"error": f"{type(error).__name__}: {error}"[:300],
            "where": f"{Path(where.filename).name}:{where.lineno}"}  # fmt: skip


def table_probe(name: str) -> Json:
    csv, _ = tables.paths(name)
    line: Json = {"probe": "tables", "name": name,
                  "topics": [t["id"] for t in tables.topics() if t["table"] == name]}  # fmt: skip
    try:
        frame, _ = tables.load(name)
        line |= {"rows": len(frame), "columns": frame.shape[1]}
        line |= checked(csv)
    except Exception as error:  # noqa: BLE001 - a table that breaks is a line too
        line |= _broke(error)
    return _keep(line)


def run_tables(names: list[str] | None = None):
    for name in names or sorted({t["table"] for t in tables.topics()}):
        yield table_probe(name)


def size_probe(n: int) -> Json:
    """Bank at ``n`` rows: the data core, then a comparison of groups and of two models."""
    line: Json = {"probe": "sizes", "name": str(n), "rows": n}
    rng = np.random.default_rng([n, 11])
    raw, _ = tables.load("uci_bank")
    frame = raw.iloc[rng.integers(0, len(raw), n)].reset_index(drop=True)
    try:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "calls.csv"
            frame.to_csv(path, index=False)
            line["megabytes"] = round(path.stat().st_size / 1e6, 1)
            line["data"] = checked(path, outcome="y", positive="yes")
    except Exception as error:  # noqa: BLE001
        line["data"] = _broke(error)
    del raw, frame
    sealed = n // 5
    cells = {
        "groups": replace(calibrate.CELLS["bank-1000-margin"], name=f"size-groups-{n}",
                          rows=sealed),
        "models": replace(calibrate.CELLS["models-null-auc-1000"], name=f"size-models-{n}",
                          rows=sealed, learn=n - sealed, more=min(sealed, 20_000)),
    }  # fmt: skip
    for kind, cell in cells.items():
        calibrate.CELLS[cell.name] = cell
        started = time.perf_counter()
        try:
            found = calibrate.study(cell.name, 0)
            line[kind] = {"seconds": round(time.perf_counter() - started, 1),
                          "conclusions": [r.get("conclusion") for r in found],
                          "not_computed": [r["not_computed"] for r in found
                                           if "not_computed" in r]}  # fmt: skip
        except Exception as error:  # noqa: BLE001
            line[kind] = _broke(error)
        finally:
            calibrate.protocols.cache_clear()
            del calibrate.CELLS[cell.name]
    return _keep(line)


def run_sizes(sizes: list[int] | None = None):
    for n in sizes or SIZES:
        yield size_probe(n)
