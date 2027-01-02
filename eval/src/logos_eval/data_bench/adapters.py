"""What each tool finds on a table, in the words of the mapping: the dataset core (``core``), a few
lines of pandas (``simple``) and the library floors (``library``).

The profiler runs in a process and an environment of its own (``uv run --no-project``, pinned in
``PROFILER``), so its numpy and pandas are not the bench's and it is no dependency of this
project. It reads no documentation: it is a floor, not a system that understands the data."""

from __future__ import annotations

import io
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd

from logos_eval.data_bench import plain_statistics
from logos_eval.data_bench.key import sha256

#: the profiler and the Python it runs on
PROFILER = ("--python", "3.12", "--with", "ydata-profiling==4.18.4", "--with", "setuptools<81")
SCRIPT = Path(__file__).with_name("profile_alerts.py")
#: library -> (its pinned environment, the script that reads its alerts)
LIBRARIES: dict[str, tuple[tuple[str, ...], Path]] = {
    "ydata": (PROFILER, SCRIPT),
    "deepchecks": (
        ("--python", "3.12", "--with", "deepchecks==0.19.1", "--with", "scikit-learn==1.5.2",
         "--with", "numpy==1.26.4", "--with", "pandas==2.2.3", "--with", "setuptools<81"),
        Path(__file__).with_name("deepchecks_alerts.py"),
    ),
    "pyod": (
        ("--python", "3.12", "--with", "pyod==2.0.5", "--with", "pandas==2.3.3",
         "--with", "scikit-learn==1.7.2"),
        Path(__file__).with_name("pyod_alerts.py"),
    ),
}  # fmt: skip
#: what runs the profiler and reads the memory and CPU of its processes
WATCHED = Path(__file__).with_name("watched.py")


def profiler_hash(name: str = "ydata") -> str:
    """The sha256 of the floor: the pinned library and the script that reads its alerts."""
    pinned, path = LIBRARIES[name]
    script = path.read_bytes().replace(b"\r\n", b"\n")
    return sha256(json.dumps(pinned).encode() + b"\0" + script)


def library(
    frames: dict[str, pd.DataFrame], taken: dict[str, Any] | None = None, name: str = "ydata"
) -> dict[str, list[dict[str, Any]]]:
    """table -> the alerts of the library ``name`` on that table, each a finding whose ``file``
    is the table. ``taken`` receives the time, memory and CPU of the profiler over all the
    tables."""
    pinned, script = LIBRARIES[name]
    with tempfile.TemporaryDirectory() as folder:
        given = []
        for table, frame in frames.items():
            path = Path(folder) / f"{len(given)}.csv"
            frame.to_csv(path, index=False, lineterminator="\n")
            given.append(f"{table}={path}")
        out = Path(folder) / "alerts.json"
        done = subprocess.run(
            [
                "uv",
                "run",
                "--no-project",
                "--python",
                "3.12",
                "--with",
                "psutil",
                "python",
                "-I",
                str(WATCHED),
                str(Path(folder) / "taken.json"),
                "uv",
                "run",
                "--no-project",
                *pinned,
                "python",
                "-I",
                str(script),
                str(out),
                *given,
            ],
            cwd=folder,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=3600,
        )
        if done.returncode:
            raise RuntimeError(f"{name} failed: {done.stderr.strip()[-600:]}")
        alerts = json.loads(out.read_text(encoding="utf-8"))
        if taken is not None:
            taken |= json.loads((Path(folder) / "taken.json").read_text(encoding="utf-8"))
    return {table: [a for a in alerts if a["file"] == table] for table in frames}


def _plain(value: Any) -> Any:
    return json.loads(json.dumps(value, default=float))


def simple(frames: dict[str, pd.DataFrame]) -> dict[str, list[dict[str, Any]]]:
    """table -> what a few lines of pandas find on it, read from its file as pandas reads one."""
    return {
        table: _plain(plain_statistics.findings(
            pd.read_csv(io.StringIO(frame.to_csv(index=False)), low_memory=False)))
        for table, frame in frames.items()
    }  # fmt: skip


def core(frames: dict[str, pd.DataFrame]) -> dict[str, list[dict[str, Any]]]:
    """table -> what the checks of the dataset core find on it: no agent, no document, and no
    outcome named."""
    from logos_data.record import MemoryRecord
    from logos_dataset.study import check

    out = {}
    with tempfile.TemporaryDirectory() as folder:
        for table, frame in frames.items():
            path = Path(folder) / f"{len(out)}.csv"
            frame.to_csv(path, index=False, lineterminator="\n")
            made = check(str(path), MemoryRecord(), header=True, source="the bench")
            out[table] = [
                {"kind": f.kind, "columns": list(f.columns),
                 "numbers": _plain({**f.counts, **f.statistics})}
                for f in made.findings if f.kind not in ("clear", "skipped")
            ]  # fmt: skip
            # a check that broke reads as a skip there: said here, or its silence would be a miss
            out[table] += [
                {"kind": "check_failed", "columns": [], "numbers": {"check": f.check}}
                for f in made.findings
                if str(f.statistics.get("reason")).startswith("check_failed:")
            ]
    return out
