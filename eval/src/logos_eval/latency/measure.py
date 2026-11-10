"""Time and memory of the stage's table computations on one table size.

The groups follow the prelude: read the file, profile, mark the missing cells, quality, keys, hash,
the numeric oddities (``missingness``), the text variants, and each check of ``screening`` on its
own. A group is run once, alone in the process. Memory is the peak of the process after the group,
which never falls: read it as "the most the process held up to here"."""

from __future__ import annotations

import dataclasses
import json
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from logos_contract.jobs import ProfileOptions, TableCall
from logos_dataset import screen
from logos_dataset.settings import DatasetSettings
from logos_tables import ops
from logos_tables.masks import as_missing
from logos_tables.profiling import profile
from logos_tables.reading import read_dataset
from logos_tables.screening import registry

from logos_eval.latency.table import survey_table

Row = dict[str, Any]


def peak_megabytes() -> float | None:
    """The peak memory of this process in MB; None when the platform gives no reading."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                *[
                    (n, ctypes.c_size_t)
                    for n in (
                        "WorkingSetSize",
                        "QuotaPeakPagedPoolUsage",
                        "QuotaPagedPoolUsage",
                        "QuotaPeakNonPagedPoolUsage",
                        "QuotaNonPagedPoolUsage",
                        "PagefileUsage",
                        "PeakPagefileUsage",
                    )
                ],
            ]

        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        kernel, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD]
        ok = psapi.GetProcessMemoryInfo(
            kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        )
        return counters.PeakWorkingSetSize / 2**20 if ok else None
    try:
        import resource
    except ImportError:
        return None
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def _timed(group: str, run: Callable[[], Any], out: list[Row]) -> Any:
    start = time.perf_counter()
    value = run()
    out.append(
        {
            "group": group,
            "seconds": round(time.perf_counter() - start, 3),
            "peak_mb": peak_megabytes(),
        }
    )
    return value


def _timed_checks(out: list[Row]) -> Callable[[], None]:
    """Replace each check of the registry by one that adds its own time to ``out``."""
    original = registry.CHECKS

    def wrap(check: registry.Check) -> registry.Check:
        def run(view: Any, _run: Callable = check.run, _id: str = check.id) -> Any:
            start = time.perf_counter()
            try:
                return _run(view)
            finally:
                out.append(
                    {
                        "group": f"screening.{_id}",
                        "seconds": round(time.perf_counter() - start, 3),
                        "peak_mb": peak_megabytes(),
                    }
                )

        return dataclasses.replace(check, run=run)

    registry.CHECKS = tuple(wrap(c) for c in original)
    return lambda: setattr(registry, "CHECKS", original)


def measure(rows: int, columns: int, seed: int = 7) -> list[Row]:
    """The timings of one table size, one row per group."""
    settings = DatasetSettings()
    out: list[Row] = []
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "survey.csv"
        survey_table(rows, columns, seed).to_csv(path, index=False)
        loaded = _timed("read", lambda: read_dataset(path, "survey.csv"), out)
        options = ProfileOptions.model_validate(
            {n: getattr(settings, n) for n in ProfileOptions.model_fields}
        )
        variables = _timed("profile", lambda: profile(loaded.frame, loaded, options), out)
        frame = _timed("as_missing", lambda: as_missing(ops.stored(loaded.frame)), out)
    identifiers = [v.name for v in variables if v.kind == "identifier"] or ["respondent_id"]
    numeric = [v.name for v in variables if v.type == "numeric"]
    codes = {v.name: v.missing_values for v in variables if v.missing_values}
    dates = [v.name for v in variables if v.type == "date"]
    not_groups = [v.name for v in variables if v.kind in screen.NOT_GROUP_KINDS]
    survey = [
        TableCall(op="quality", args={"min_cell": settings.min_cell, "identifiers": identifiers}),
        TableCall(op="keys", args={"columns": identifiers}),
        TableCall(op="hash", args={}),
    ]
    _timed("quality_keys_hash", lambda: ops.answer_calls(frame, survey), out)
    missingness = TableCall(
        op="missingness",
        args={
            "numeric": numeric,
            "min_cell": settings.min_cell,
            "identifiers": identifiers,
            "missing_codes": codes,
            "max_columns": settings.numeric_compare_max,
            "outlier_distance": settings.outlier_distance,
            "skew_max": settings.skew_max,
            "threads": settings.screening_threads,
        },
    )
    _timed("missingness", lambda: ops.answer_calls(frame, [missingness]), out)
    _timed(
        "text_variants",
        lambda: ops.answer_calls(frame, [TableCall(op="text_variants", args={})]),
        out,
    )
    call = screen.screening_call(
        settings, numeric, dates, identifiers, codes, not_groups=not_groups
    )
    restore = _timed_checks(out)
    try:
        _timed("screening", lambda: ops.answer_calls(frame, [call]), out)
    finally:
        restore()
    return out


def main(argv: list[str]) -> None:
    rows, columns = int(argv[0]), int(argv[1])
    print(json.dumps({"rows": rows, "columns": columns, "groups": measure(rows, columns)}))


if __name__ == "__main__":
    main(sys.argv[1:])
