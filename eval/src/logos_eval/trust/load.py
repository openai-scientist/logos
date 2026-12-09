"""Load and the grid of table sizes, both measured from the client side.

- ``levels``: the same study run 1, 5 and 10 at once; for each level the latency of the turns, the
  errors, and the CPU and memory of the containers while it ran.
- ``grid``: tables of 1,000 to 200,000 rows by 20 and 170 columns put through intake and checks,
  each time against the old latency package's targets (``TARGETS``, copied as data).

Both belong to the scripted model: what they print is diagnostic, never a benchmark number."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

import numpy as np

from logos_eval.trust import hosts, perfstats

LEVELS = (1, 5, 10)
GRID_ROWS = (1_000, 10_000, 50_000, 200_000)
GRID_COLUMNS = (20, 170)
#: Copied from git f83dc9bb2^:eval/src/logos_eval/latency/targets.py (the old latency package):
#: seconds a group may take at 170 columns, by the largest row count of its step. The groups of
#: one table add up to about 3 minutes at 50,000 rows by 170 columns, which with the model's
#: description (2 min), the repair agents (4 min) and the hand-over (1 min) makes about 10 minutes
#: for the stage of the data, not counting the researcher's time.
TARGETS: dict[str, dict[int, float]] = {
    "read": {1_000: 2, 10_000: 3, 50_000: 5},
    "profile": {1_000: 6, 10_000: 8, 50_000: 15},
    "as_missing": {1_000: 3, 10_000: 4, 50_000: 8},
    "quality_keys_hash": {1_000: 2, 10_000: 8, 50_000: 20},
    "missingness": {1_000: 8, 10_000: 15, 50_000: 45},
    "text_variants": {1_000: 1, 10_000: 3, 50_000: 6},
    "screening": {1_000: 20, 10_000: 45, 50_000: 80},
}
NARROW_SHARE = 0.25
#: What the public API lets a client time, and the old group it is held to: the intake (reading
#: the file into a table) against ``read``; the checks job against the whole ``screening``.
PHASES = {"intake": "read", "checks": "screening"}
SOURCE = "git f83dc9bb2^:eval/src/logos_eval/latency/targets.py"


def target(group: str, rows: int, columns: int) -> float | None:
    """Seconds ``group`` may take on a table of this size; beyond the last step the target grows
    in proportion to the rows. None when the group has no target."""
    steps = TARGETS.get(group)
    if not steps:
        return None
    known = sorted(steps)
    base = next((steps[r] for r in known if rows <= r), None)
    if base is None:
        base = steps[known[-1]] * rows / known[-1]
    return base if columns >= 100 else base * NARROW_SHARE


def table_csv(rows: int, columns: int, seed: int = 0) -> bytes:
    """A table of numbers, with some words and holes, of the size asked."""
    rng = np.random.default_rng(seed)
    numeric = max(1, columns - 2)
    values = rng.normal(size=(rows, numeric)).round(4)
    values[rng.random(values.shape) < 0.02] = np.nan
    names = [f"x{i}" for i in range(numeric)] + ["group", "y"]
    words = rng.choice(["a", "b", "c", "d"], size=rows)
    outcome = rng.integers(0, 2, size=rows)
    lines = [",".join(names)]
    for row, word, y in zip(values, words, outcome, strict=True):
        cells = ("" if np.isnan(v) else repr(float(v)) for v in row)
        lines.append(",".join([*cells, str(word), str(int(y))]))
    return ("\n".join(lines) + "\n").encode()


def over_target(cells: Sequence[dict[str, Any]]) -> list[str]:
    """One line per phase that took longer than its target."""
    lines = []
    for cell in cells:
        for phase, seconds in cell["seconds"].items():
            limit = target(PHASES[phase], cell["rows"], cell["columns"])
            if limit is not None and seconds > limit:
                size = f"{cell['rows']}x{cell['columns']}"
                lines.append(f"{size} {phase}: {seconds:.1f} s > {limit:.1f} s")
    return lines


def grid_report(cells: Sequence[dict[str, Any]]) -> str:
    lines = ["Lưới cỡ bảng (chẩn đoán, không phải số benchmark)"]
    lines.append(f"Mốc: {SOURCE}; intake so với `read`, checks so với `screening`")
    lines.append("| dòng | cột | intake (s) | checks (s) |")
    lines.append("| --- | --- | --- | --- |")
    lines += [
        f"| {c['rows']} | {c['columns']} | {c['seconds']['intake']:.1f} | "
        f"{c['seconds']['checks']:.1f} |"
        for c in cells
    ]
    over = over_target(cells)
    lines.append("Pha vượt mốc: " + ("; ".join(over) if over else "không"))
    return "\n".join(lines)


async def grid(
    measure: Callable[[int, int, bytes], Awaitable[dict[str, float]]],
    rows: Sequence[int] = GRID_ROWS,
    columns: Sequence[int] = GRID_COLUMNS,
) -> list[dict[str, Any]]:
    """Every size, one after another so the sizes do not load each other. ``measure`` puts one
    table through the platform and returns the seconds of ``intake`` and ``checks``."""
    cells = []
    for c in columns:
        for r in rows:
            cells.append({"rows": r, "columns": c, "seconds": await measure(r, c, table_csv(r, c))})
    return cells


async def levels(
    one_study: Callable[[int, int], Awaitable[dict[str, Any]]],
    studies: Sequence[int] = LEVELS,
    sampler: Callable[[], hosts.Sampler] = hosts.Sampler,
) -> list[dict[str, Any]]:
    """Each level in turn: ``one_study(level, i)`` runs study ``i`` of ``level`` at once and returns
    ``{"turn_s": [...], "errors": n, "ok": bool}``. CPU and memory are sampled while it runs."""
    results = []
    for level in studies:
        started = time.monotonic()
        async with sampler() as watching:
            runs = await asyncio.gather(
                *(one_study(level, i) for i in range(level)), return_exceptions=True
            )
        broke = [r for r in runs if isinstance(r, BaseException)]
        done = [r for r in runs if not isinstance(r, BaseException)]
        times = [t for r in done for t in r["turn_s"]]
        results.append(
            {
                "studies": level,
                "wall_s": time.monotonic() - started,
                "turn_latency_s": perfstats.summary(times),
                "studies_ok": sum(1 for r in done if r["ok"]),
                "errors": sum(r["errors"] for r in done) + len(broke),
                "hosts": watching.summary(),
            }
        )
    return results


def levels_report(results: Sequence[dict[str, Any]]) -> str:
    lines = ["Tải (chẩn đoán, không phải số benchmark)"]
    lines.append("| study cùng lúc | xong | lỗi | lượt | trung vị (s) | p95 (s) | max (s) |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for r in results:
        t = r["turn_latency_s"]
        cells = [f"{t[k]:.2f}" if t[k] is not None else "-" for k in ("median", "p95", "max")]
        lines.append(
            f"| {r['studies']} | {r['studies_ok']}/{r['studies']} | {r['errors']} | {t['n']} | "
            + " | ".join(cells)
            + " |"
        )
    for r in results:
        for name, h in r["hosts"]["containers"].items():
            lines.append(
                f"{r['studies']} study, {name}: CPU đỉnh {h['cpu_peak_pct']:.0f}%, "
                f"RAM đỉnh {h['mem_peak_mib']:.0f} MiB ({h['samples']} mẫu)"
            )
        if r["hosts"]["unread"]:
            lines.append(f"{r['studies']} study: {r['hosts']['unread']} lần đọc docker stats hỏng")
    return "\n".join(lines)
