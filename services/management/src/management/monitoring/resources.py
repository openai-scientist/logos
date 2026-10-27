"""Process CPU and memory sampling for ``resource.sampled`` events (stdlib only)."""

import os
import sys
import time
from pathlib import Path

try:
    import resource
except ImportError:  # Windows dev machines have no getrusage
    resource = None

_CGROUP_LIMITS = (
    Path("/sys/fs/cgroup/memory.max"),
    Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
)
_UNLIMITED = 1 << 60


def _memory_limit() -> int | None:
    for path in _CGROUP_LIMITS:
        try:
            raw = path.read_text().strip()
        except OSError:
            continue
        if raw.isdigit() and 0 < int(raw) < _UNLIMITED:
            return int(raw)
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return None


def _rss_bytes() -> int | None:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    if resource is None:
        return None
    # Fallback (macOS dev): peak RSS, bytes on darwin and KiB elsewhere.
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


class ResourceSampler:
    """CPU percent is process CPU time over wall time since the previous sample."""

    def __init__(self) -> None:
        self._memory_limit = _memory_limit()
        self._last_cpu = time.process_time()
        self._last_wall = time.monotonic()

    def sample(self) -> dict[str, float | int] | None:
        try:
            cpu, wall = time.process_time(), time.monotonic()
            elapsed = wall - self._last_wall
            cpu_percent = max(0.0, (cpu - self._last_cpu) / elapsed * 100) if elapsed > 0 else 0.0
            self._last_cpu, self._last_wall = cpu, wall
            result: dict[str, float | int] = {"cpu_percent": round(cpu_percent, 2)}
            rss = _rss_bytes()
            if rss is not None:
                result["rss_bytes"] = rss
                if self._memory_limit:
                    result["memory_percent"] = round(rss / self._memory_limit * 100, 2)
            return result
        except Exception:  # sampling must never break the telemetry writer
            return None
