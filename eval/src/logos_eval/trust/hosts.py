"""CPU and memory of the platform's containers and of the sandbox hosts, read with
``docker stats`` (read only) while a run goes on."""

from __future__ import annotations

import asyncio
import json
import re
import subprocess
from collections.abc import Callable
from typing import Any

UNITS = {"B": 1, "KB": 1e3, "MB": 1e6, "GB": 1e9, "KIB": 1024, "MIB": 1024**2, "GIB": 1024**3}


def _bytes(text: str) -> float:
    found = re.fullmatch(r"\s*([\d.]+)\s*([A-Za-z]+)\s*", text)
    if not found or found[2].upper() not in UNITS:
        raise ValueError(f"not a size: {text!r}")
    return float(found[1]) * UNITS[found[2].upper()]


def parse(output: str) -> dict[str, dict[str, float]]:
    """The output of ``docker stats --no-stream --format '{{json .}}'``: per container, the CPU
    percent and the memory in bytes."""
    found: dict[str, dict[str, float]] = {}
    for line in output.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        found[row["Name"]] = {
            "cpu_pct": float(row["CPUPerc"].rstrip("%")),
            "mem_bytes": _bytes(row["MemUsage"].split("/")[0]),
        }
    return found


def docker_stats(names: list[str] | None = None) -> dict[str, dict[str, float]]:
    done = subprocess.run(
        ["docker", "stats", "--no-stream", "--format", "{{json .}}", *(names or [])],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if done.returncode:
        raise RuntimeError(f"docker stats failed: {done.stderr.strip()[-200:]}")
    return parse(done.stdout)


class Sampler:
    """Reads the stats every ``every`` seconds until stopped, keeps the peak and the mean."""

    def __init__(
        self,
        read: Callable[[], dict[str, dict[str, float]]] = docker_stats,
        every: float = 5.0,
    ) -> None:
        self.read, self.every = read, every
        self.samples: list[dict[str, dict[str, float]]] = []
        self.failed = 0
        self._task: asyncio.Task | None = None

    async def _loop(self) -> None:
        while True:
            try:
                self.samples.append(await asyncio.to_thread(self.read))
            except (RuntimeError, OSError, ValueError, subprocess.SubprocessError):
                self.failed += 1
            await asyncio.sleep(self.every)

    async def __aenter__(self) -> Sampler:
        self._task = asyncio.create_task(self._loop())
        return self

    async def __aexit__(self, *_: Any) -> None:
        assert self._task is not None
        self._task.cancel()
        await asyncio.gather(self._task, return_exceptions=True)

    def summary(self) -> dict[str, Any]:
        """Per container: peak and mean CPU percent, peak memory in MiB, and the samples held."""
        names = sorted({n for s in self.samples for n in s})
        out: dict[str, Any] = {}
        for name in names:
            rows = [s[name] for s in self.samples if name in s]
            out[name] = {
                "cpu_peak_pct": max(r["cpu_pct"] for r in rows),
                "cpu_mean_pct": sum(r["cpu_pct"] for r in rows) / len(rows),
                "mem_peak_mib": max(r["mem_bytes"] for r in rows) / 1024**2,
                "samples": len(rows),
            }
        return {"containers": out, "unread": self.failed}
