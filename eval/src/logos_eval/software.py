"""LOGOS, the plain agent and the library read as software, in one table: how many runs ended well,
how long they took, what their calls did, and what they took of the machine and of the budget.

Every figure tells the N it is of. A median is of the runs that kept the value; a figure nobody
kept is empty, never 0. Tail percentiles follow ``latency.SMALL``. Only ``run.json``,
``events.jsonl`` and the ledger are read, so a kept batch gives the table again."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from logos_eval import latency

Json = dict[str, Any]
Kept = tuple[str, Json, list[Json], str, int | None]
#: the first of the three ways the runs are cut: the platform version
BASE = 0
P95 = 0.95


def _span(run: Json) -> tuple[float, float] | None:
    a, b = latency._at(run.get("started")), latency._at(run.get("finished"))
    return None if a is None or b is None else (a.timestamp(), b.timestamp())


def busy_hours(spans: list[tuple[float, float]]) -> float:
    """The hours in which at least one of the runs was open."""
    total, end = 0.0, float("-inf")
    for a, b in sorted(spans):
        total += max(b - max(a, end), 0.0)
        end = max(end, b)
    return total / 3600


def measures(run: Json, events: list[Json]) -> Json:
    """One run's figures; None for what it did not keep."""
    part = latency.split(run, events)
    used = run.get("measured") or {}
    tokens = [used] if used else list((run.get("used") or {}).values())
    taken = run.get("usage") or {}
    cpu = [r["cpu_seconds"] for r in (taken.get("platform"), taken.get("sandbox"))
           if r and r.get("cpu_seconds") is not None]  # fmt: skip
    wall = part["wall"]

    def total(key: str) -> float | None:
        held = [t[key] for t in tokens if t.get(key) is not None]
        return sum(held) if held else None

    return {
        "wall_s": wall,
        "system_s": None if wall is None else max(wall - part["waiting_for_the_person"], 0.0),
        "peak_ram_mb": run.get("peak_ram_mb"),
        "cpu_s": sum(cpu) if cpu else None,
        "package_mb": run.get("package_mb"),
        "input_tokens": total("input_tokens"), "output_tokens": total("output_tokens"),
        "usd": run.get("usd"), "usd_cached": total("usd_if_cached_is_cheaper"),
    }  # fmt: skip


def _calls(events: list[list[Json]], layer: str) -> Json:
    held = [e for one in events for e in one if e.get("layer") == layer]
    took = [e["duration_ms"] / 1000 for e in held if e.get("duration_ms") is not None]
    bad = sum(str(e.get("status") or "").lower() in latency.NOT_DONE for e in held)
    return {
        "calls": len(held), "calls not done": bad,
        "calls not done, share": round(bad / len(held), 3) if held else None,
        "median s": round(latency.quantile(took, 0.5), 2) if took else None,
        "p95 s": round(latency.quantile(took, P95), 2) if len(took) >= latency.SMALL else None,
    }  # fmt: skip


def line(cut: str, kind: str, runs: list[tuple[Json, list[Json]]]) -> Json:
    got = [measures(run, events) for run, events in runs]
    spans = [s for run, _ in runs if (s := _span(run))]
    ends = Counter(str(run.get("ended") or "broken") for run, _ in runs)
    finished, hours = ends["finished"], busy_hours(spans)
    out: Json = {
        "cut": cut, "kind": kind, "runs": len(runs), "finished": finished,
        "finished, share": round(finished / len(runs), 3),
        "other ends": ", ".join(f"{k} {n}" for k, n in sorted(ends.items()) if k != "finished"),
        "hours open": round(hours, 2),
        "finished an hour": round(finished / hours, 2) if hours else None,
    }  # fmt: skip
    for key in got[0]:
        held = [float(g[key]) for g in got if g[key] is not None]
        places = 4 if key.startswith("usd") else 3 if key == "package_mb" else 1
        out[f"{key} n"] = len(held)
        out[f"{key} median"] = round(latency.quantile(held, 0.5), places) if held else None
        out[f"{key} max"] = round(max(held), places) if held else None
    walls = [g["wall_s"] for g in got if g["wall_s"] is not None]
    out["wall_s p95"] = (round(latency.quantile(walls, P95), 1)
                         if len(walls) >= latency.SMALL else None)  # fmt: skip
    for layer in ("model", "tool"):
        out |= {f"{layer} {k}": v for k, v in _calls([e for _, e in runs], layer).items()}
    return out


def table(kept: list[Kept], ledger: Json | None) -> list[Json]:
    """A row for each kind of run by platform version, then by the size of the table and by how
    many runs were open at once: what the size and the load change."""
    lanes = latency.open_at_once(ledger)
    groups: dict[tuple[int, str, str], list[tuple[Json, list[Json]]]] = defaultdict(list)
    for run_id, run, events, kind, rows in kept:
        cuts = [(BASE, run.get("platform") or "all"), (1, latency.size_of(rows))]
        if run_id in lanes:
            cuts.append((2, f"runs open at once: {lanes[run_id]}"))
        for place, cut in cuts:
            groups[(place, cut, kind)].append((run, events))
    return [{"by": ("version", "rows", "load")[place], **line(cut, kind, runs)}
            for (place, cut, kind), runs in sorted(groups.items())]  # fmt: skip


def turned(rows: list[Json]) -> list[Json]:
    """The rows by version, one column a kind of run: a table a page can hold."""
    held = {f"{r['kind']}, {r['cut']}": r for r in rows if r["by"] == "version"}
    figures = [k for k in next(iter(held.values()), {}) if k not in ("by", "cut", "kind")]
    return [{"figure": k, **{name: r[k] for name, r in held.items()}} for k in figures]
