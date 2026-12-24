"""What a run takes of the machine: memory and CPU of its containers, sampled about once a second
while it runs, with the same instrument for every arm (``docker stats``). Memory is not the
container's own peak: a container that lives under a second or two can be missed, so the number of
samples is kept beside each figure. Nothing here changes a run or its result: with no Docker, or
no sample, the figure is missing and says why.

- ``platform``: the container that serves the platform. It is shared by the runs open at once.
- ``sandbox``: the containers that run the agent's code. The plain agent's are its own, by name;
  the platform's carry no run, so they too are shared by the runs open at once.
"""

from __future__ import annotations

import json
import re
import subprocess
import threading
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

Json = dict[str, Any]
UNITS = {"B": 1, "kB": 1e3, "KB": 1e3, "MB": 1e6, "GB": 1e9, "KiB": 2**10, "MiB": 2**20,
         "GiB": 2**30, "TiB": 2**40}  # fmt: skip
SIZE = re.compile(r"([\d.]+)\s*([A-Za-z]+)")
ESCAPE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
#: a gap longer than this is not counted as CPU time: the sampler was held up
LONGEST_GAP_S = 5.0


def megabytes(text: str) -> float | None:
    """The first size of a text as ``docker stats`` writes it, in MB (10^6 bytes)."""
    found = SIZE.search(text or "")
    unit = UNITS.get(found[2]) if found else None
    return round(float(found[1]) * unit / 1e6, 1) if found and unit else None


def sample(line: str) -> Json | None:
    """One container at one moment, from a line of ``docker stats``."""
    text = ESCAPE.sub("", line).strip()
    if not text.startswith("{"):
        return None
    try:
        held = json.loads(text)
        cpu = float(str(held.get("CPUPerc") or "").rstrip("%"))
    except ValueError:  # "--" while a container starts or stops
        return None
    memory = megabytes(str(held.get("MemUsage") or ""))
    if memory is None:
        return None
    return {"name": held.get("Name"), "ram_mb": memory, "cpu_percent": cpu}


def summed(samples: list[Json]) -> Json:
    """Of samples of one role (``at`` seconds, ``name``, ``ram_mb``, ``cpu_percent``): the peak
    of the memory held at one moment, the CPU time and how many samples and containers there are."""
    by_name: dict[str, list[Json]] = defaultdict(list)
    for s in samples:
        by_name[s["name"]].append(s)
    cpu = 0.0
    for held in by_name.values():
        for before, now in zip(held, held[1:], strict=False):
            if (gap := now["at"] - before["at"]) <= LONGEST_GAP_S:
                cpu += gap * now["cpu_percent"] / 100
    last: dict[str, Json] = {}
    peak = None
    for s in samples:  # the containers alive at about the same moment hold memory together
        last = {n: o for n, o in last.items() if s["at"] - o["at"] <= LONGEST_GAP_S}
        last[s["name"]] = s
        peak = max(peak or 0.0, sum(o["ram_mb"] for o in last.values()))
    return {"peak_ram_mb": None if peak is None else round(peak, 1),
            "cpu_seconds": round(cpu, 1) if samples else None,
            "samples": len(samples), "containers": len(by_name)}  # fmt: skip


class Watch:
    """The containers ``role_of`` names (``platform``, ``sandbox``, or None), from ``start`` to
    ``stop``; then ``result``."""

    def __init__(self, role_of: Callable[[str], str | None],
                 command: tuple[str, ...] = ("docker", "stats", "--format", "{{json .}}")) -> None:
        self.role_of, self.command = role_of, command
        self.samples: dict[str, list[Json]] = {"platform": [], "sandbox": []}
        self.why: str | None = None
        self._process: subprocess.Popen[str] | None = None
        self._reader: threading.Thread | None = None

    def start(self) -> None:
        self._began = time.monotonic()
        try:
            self._process = subprocess.Popen(
                self.command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                encoding="utf-8", errors="replace",
            )  # fmt: skip
        except OSError as error:
            self.why = f"docker stats did not start: {error}"
            return
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def _read(self) -> None:
        assert self._process and self._process.stdout
        for line in self._process.stdout:
            held = sample(line)
            role = self.role_of(held["name"]) if held and held["name"] else None
            if held and role:
                self.samples[role].append(held | {"at": round(time.monotonic() - self._began, 2)})

    def stop(self) -> None:
        if self._process:
            self._process.terminate()  # our own
            self._process.wait(timeout=10)
        if self._reader:
            self._reader.join(timeout=10)

    def result(self, shared_by: int | None = None) -> Json:
        """``shared_by``: how many runs were open when this one started, itself included."""
        roles = {role: summed(held) for role, held in self.samples.items()}
        peaks = [r["peak_ram_mb"] for r in roles.values() if r["peak_ram_mb"] is not None]
        return {
            "peak_ram_mb": round(sum(peaks), 1) if peaks else None,
            "peak_ram_mb_is": "the peak of the platform's container and that of the sandboxes, "
            "added: an upper bound, since the two need not fall together",
            **roles, "runs_open_when_it_started": shared_by,
            "why": self.why if peaks or self.why else "no sample of a container of the run",
        }  # fmt: skip


def plain_agent(names: Callable[[], list[str]]) -> Watch:
    """The sandboxes a plain agent's run started, and no other's."""
    return Watch(lambda name: "sandbox" if name in names() else None)


def platform(container: str | None, sandboxes: Callable[[], set[str]]) -> Watch:
    """The platform's container and its data sandboxes."""
    held: dict[str, bool] = {}

    def role(name: str) -> str | None:
        if name == container:
            return "platform"
        if name not in held:  # asked once a container: whether the platform started it
            held[name] = name in sandboxes()
        return "sandbox" if held[name] else None

    return Watch(role)


def data_sandboxes() -> set[str]:
    done = subprocess.run(
        ["docker", "ps", "--filter", "label=logos.sandbox=data", "--format", "{{.Names}}"],
        capture_output=True, text=True, timeout=30,
    )  # fmt: skip
    return set(done.stdout.split())


def size_mb(paths: list[Path]) -> float:
    """The size of files, and of all files under folders, in MB."""
    files = [f for p in paths for f in (p.rglob("*") if p.is_dir() else [p]) if f.is_file()]
    return round(sum(f.stat().st_size for f in files) / 1e6, 3)
