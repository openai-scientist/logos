"""Time the table computations over the grid of sizes, one cell per process.

    python -m logos_eval.latency --out DIR [--rows 1000 10000] [--columns 20 170] [--threads N]
                                 [--min-free-gb 3]

Run it alone, with no test suite at the same time. Before each cell it stops when the free memory
is below ``--min-free-gb``, so a grid cut short is reported as such. Writes ``latency.json`` and
prints the table of the groups that miss their target (``targets.py``)."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from logos_eval.latency.targets import GRID_COLUMNS, GRID_ROWS, over_target


def free_gb() -> float | None:
    """Free physical memory in GB; None when the platform gives no reading."""
    if sys.platform == "win32":
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_ulong),
                ("load", ctypes.c_ulong),
                *[(n, ctypes.c_ulonglong) for n in ("total", "free", "pt", "pf", "vt", "vf", "ve")],
            ]

        status = Status()
        status.length = ctypes.sizeof(status)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        return status.free / 2**30
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 2**20
    except OSError:
        return None
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--rows", type=int, nargs="+", default=list(GRID_ROWS))
    parser.add_argument("--columns", type=int, nargs="+", default=list(GRID_COLUMNS))
    parser.add_argument("--threads", type=int, default=None, help="BLAS threads of each cell")
    parser.add_argument("--min-free-gb", type=float, default=3.0)
    args = parser.parse_args()
    env = dict(os.environ)
    if args.threads:
        for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            env[name] = str(args.threads)
    cells, stopped = [], None
    for rows in sorted(args.rows):
        for columns in sorted(args.columns):
            free = free_gb()
            if free is not None and free < args.min_free_gb:
                stopped = f"stopped before {rows}x{columns}: {free:.1f} GB free"
                break
            done = subprocess.run(
                [sys.executable, "-m", "logos_eval.latency.measure", str(rows), str(columns)],
                capture_output=True,
                text=True,
                env=env,
            )
            if done.returncode:
                stopped = f"{rows}x{columns} failed: {done.stderr.strip()[-300:]}"
                break
            cells.append(json.loads(done.stdout.strip().splitlines()[-1]))
            print(f"{rows}x{columns} done", flush=True)
        if stopped:
            break
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "latency.json").write_text(
        json.dumps({"threads": args.threads, "cells": cells, "stopped": stopped}, indent=1)
    )
    for line in over_target(cells):
        print(line)
    if stopped:
        print(stopped)
    return 1 if stopped else 0


if __name__ == "__main__":
    raise SystemExit(main())
