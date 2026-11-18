"""The facts of how the run computed its programs, written by code from its own clock and its own
host: when the run started, one run per program, one attempt per execution of it (a retry adds an
attempt, never a run), how each attempt ended, and the environment it ran in.

The record holds no estimate and no data row. A value the host cannot give is None, never a
placeholder."""

from __future__ import annotations

import hashlib
import os
import platform
from importlib import metadata
from pathlib import Path
from typing import Any

from logos_engine.harness import Workspace
from logos_engine.publish import PlatformClosed

from logos_execution.report.package import LIBRARIES
from logos_execution.workspace import mapping, now, put

OBJECT = "run_record"
ENVIRONMENT_ID = "env-1"
LOCKFILE = "uv.lock"


#: What stands in the place of the lockfile in an image that carries none: the installed
#: distributions, each as ``name==version`` on its own line, sorted.
INSTALLED = "installed distributions"


def lockfile_sha256() -> str | None:
    """The sha256 of the ``uv.lock`` above this package, or None when the install has none."""
    for folder in Path(__file__).resolve().parents:
        path = folder / LOCKFILE
        if path.is_file():
            return hashlib.sha256(path.read_bytes()).hexdigest()
    return None


def _installed() -> dict[str, str]:
    """The version of each distribution installed in this process, by name."""
    return {d.metadata["Name"]: d.version for d in metadata.distributions() if d.metadata["Name"]}


def _version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def installed_sha256(installed: dict[str, str]) -> str:
    """The sha256 of the installed distributions as ``name==version`` lines, sorted by name."""
    lines = sorted(f"{name.lower()}=={version}" for name, version in installed.items())
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def environment() -> dict[str, Any]:
    """The runtime, the lockfile and its digest, the package count, the versions of the analysis
    libraries and the host of this process, all read from the process itself. An image with no
    ``uv.lock`` is pinned by the digest of its installed distributions, and ``lockfile`` says so."""
    installed = _installed()
    digest = lockfile_sha256()
    return {
        "environment_id": ENVIRONMENT_ID,
        "runtime": f"{platform.python_implementation()} {platform.python_version()}",
        "lockfile": LOCKFILE if digest else INSTALLED,
        "lockfile_sha256": digest or installed_sha256(installed),
        "packages": len(installed),
        "libraries": {name: _version(name) for name in LIBRARIES},
        "hardware": f"{platform.machine()}, {os.cpu_count()} cpus",
        "os": platform.platform(),
    }


def start(ws: Workspace) -> None:
    """Open the record: the start time and the environment, no run yet."""
    put(
        ws,
        OBJECT,
        {"started_at": now(), "environments": [environment()], "runs": [], "attempts": []},
    )


def exit_reason(error: BaseException | None) -> str:
    """How an attempt ended, from the exception that ended it (None for success)."""
    if error is None:
        return "succeeded"
    if isinstance(error, MemoryError):
        return "out_of_memory"
    if isinstance(error, TimeoutError):
        return "timeout"
    if isinstance(error, PlatformClosed):
        return "cancelled"
    return "error"


def _run(entry_id: str, envelope: str) -> dict[str, Any]:
    return {
        "run_id": entry_id,
        "job_id": f"local-{entry_id}",
        "envelope": envelope,
        "status": "running",
        "status_reason": None,
    }


def attempt(
    ws: Workspace,
    entry_id: str,
    envelope: str,
    started_at: str,
    reason: str,
    detail: str | None,
) -> None:
    """Record one execution of a program that began at ``started_at`` and ends now. The run of the
    program is made on its first attempt; a later attempt adds to the same run and moves its
    status."""
    record = mapping(ws, OBJECT)
    runs = [r for r in record.get("runs", []) if r["run_id"] != entry_id]
    old = next((r for r in record.get("runs", []) if r["run_id"] == entry_id), None)
    run = old or _run(entry_id, envelope)
    attempts = list(record.get("attempts", []))
    done = sum(1 for a in attempts if a["run_id"] == entry_id)
    attempts.append(
        {
            "attempt_id": f"{entry_id}-attempt-{done + 1}",
            "run_id": entry_id,
            "retry_index": done,
            "exit_reason": reason,
            "environment_id": ENVIRONMENT_ID,
            "worker": None,
            "started_at": started_at,
            "ended_at": now(),
        }
    )
    ok = reason == "succeeded"
    status = "completed" if ok else "cancelled" if reason == "cancelled" else "failed"
    runs.append({**run, "status": status, "status_reason": None if ok else detail})
    put(ws, OBJECT, {**record, "runs": runs, "attempts": attempts})


def not_run(ws: Workspace, entry_id: str, envelope: str, why: str) -> None:
    """Record a program that was never executed: a run with no attempt."""
    record = mapping(ws, OBJECT)
    runs = [r for r in record.get("runs", []) if r["run_id"] != entry_id]
    runs.append({**_run(entry_id, envelope), "status": "skipped", "status_reason": why})
    put(ws, OBJECT, {**record, "runs": runs})
