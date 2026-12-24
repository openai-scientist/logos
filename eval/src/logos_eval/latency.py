"""Latency of a batch at five levels, from the kept evidence only: each run, each Workspace, each
phase (from entering it to entering the next), each model call (by Workspace and role: the
assistant, the critic, the person the bench plays) and each tool (by name). Each run's wall time
is split into model, tools, waiting for critics and waiting for the person. The runs are cut by
arm, by the size of the table and by how many runs were open at once.

Every row tells its n, median, observed range (min, max) and total. Tail percentiles (p90, p95,
p99) are printed only from ``SMALL`` values up, and are labelled descriptive. The raw values are
kept (``build`` returns them) for the report's data folder. Nothing is read but ``run.json``,
``events.jsonl`` and the batch's ledger."""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

Json = dict[str, Any]

#: below this many values no tail percentile is printed
SMALL = 20
SMALL_NOTE = "n < 20: N, median, range and total only"
TAIL_NOTE = "tail percentiles: descriptive"
TAILS = (0.9, 0.95, 0.99)
#: a run with no memory sample: a warning on the run's resources, never on its result
RAM_MISSING = "no RAM sample kept: peak memory not reported; the run's result stands"


def resources(run: Json) -> Json:
    """The peak memory a run kept (``peak_ram_mb``), or a warning that it kept none. A missing
    sample is a gap in performance only: no verdict, validity or rate reads it."""
    peak = run.get("peak_ram_mb")
    return {"peak_ram_mb": peak, "resource_warning": "" if peak is not None else RAM_MISSING}


#: the edges of the table sizes, in rows
SIZES = ((1_000, "< 1k rows"), (10_000, "1k-10k rows"), (float("inf"), ">= 10k rows"))


def _at(text: str | None) -> datetime | None:
    return datetime.fromisoformat(text) if text else None


def _seconds(start: str | None, end: str | None) -> float | None:
    a, b = _at(start), _at(end)
    return None if a is None or b is None else (b - a).total_seconds()


def quantile(values: list[float], q: float) -> float:
    """The q-th quantile by linear interpolation between the closest ranks."""
    ordered = sorted(values)
    k = (len(ordered) - 1) * q
    low = int(k)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (k - low)


def row(level: str, group: str, cut: str, values: list[float], unit: str = "s") -> Json:
    """One row: N, median, observed range and total; the tail percentiles only from ``SMALL``
    values up, labelled descriptive."""
    made: Json = {"level": level, "group": group, "cut": cut, "unit": unit, "n": len(values),
                  "median": round(quantile(values, 0.5), 1), "min": round(min(values), 1),
                  "max": round(max(values), 1), "total": round(sum(values), 1)}  # fmt: skip
    for q in TAILS:
        made[f"p{round(q * 100)}"] = round(quantile(values, q), 1) if len(values) >= SMALL else None
    made["note"] = SMALL_NOTE if len(values) < SMALL else TAIL_NOTE
    return made


def size_of(rows: int | None) -> str:
    if rows is None:
        return "size unknown"
    return next(name for edge, name in SIZES if rows < edge)


def open_at_once(ledger: Json | None) -> dict[str, int]:
    """For each run of the ledger, how many of its runs were open when it opened (itself
    included): the lanes it shared the machine with."""
    runs = [r for r in (ledger or {}).get("runs") or [] if r.get("run") and r.get("opened")]
    out = {}
    for r in runs:
        began = _at(r["opened"])
        out[r["run"]] = sum(
            1
            for o in runs
            if _at(o["opened"]) <= began and (o.get("closed") is None or _at(o["closed"]) > began)
        )
    return out


def phases(events: list[Json]) -> list[tuple[str, str, float]]:
    """(Workspace, phase, seconds) from entering a phase to entering the next. The first phase
    starts with the Workspace, which records no entry into it."""
    out = []
    for space in (e for e in events if e["kind"] == "workspace"):
        entered = sorted(
            (e["start"], e.get("phase") or (e.get("data") or {}).get("phase") or "?")
            for e in events
            if e["kind"] == "phase.entered" and e.get("workspace") == space["workspace"]
        )
        first = next(
            (e.get("phase") for e in sorted(events, key=lambda e: e.get("start") or "")
             if e.get("workspace") == space["workspace"] and e.get("phase")),
            None,
        )  # fmt: skip
        if first and (not entered or entered[0][1] != first):
            entered.insert(0, (space["start"], first))
        ends = [at for at, _ in entered[1:]] + [space["end"]]
        for (at, name), end in zip(entered, ends, strict=True):
            if (took := _seconds(at, end)) is not None:
                out.append((space["workspace"], name, took))
    return out


#: the states of a call that did not succeed: its time is time spent on a retry or a dead end
NOT_DONE = ("refused", "failed", "error", "timeout", "cancelled")


def split(run: Json, events: list[Json]) -> Json:
    """Where a run's wall time went: model inference (each call's duration_ms), waiting for the
    simulated person (the answers' own times), tool calls (duration_ms of the tools that ran)
    and retries (calls that did not succeed, by their status); the critics' turns apart. Model
    and tool time overlap the critics'; the person's time is not the system's. What the parts
    do not cover is at least ``not_told_apart`` (wall minus the parts, which overlap): polling,
    the platform's own work, a retry the record does not show."""
    model = [e for e in events if e["layer"] == "model"]
    tools = [e for e in events if e["layer"] == "tool"]
    critic = [e for e in events if e["kind"] == "turn" and e["layer"] == "subagent"]
    person = [e for e in events if e.get("source") == "bench" and e["kind"] == "answer"]
    failed = [e for e in model + tools if str(e.get("status") or "").lower() in NOT_DONE]
    wall = _seconds(run.get("started"), run.get("finished"))
    made = {
        "wall": wall,
        "model": sum((e.get("duration_ms") or 0) for e in model if e not in failed) / 1000,
        "tools": sum((e.get("duration_ms") or 0) for e in tools if e not in failed) / 1000,
        "retries": sum((e.get("duration_ms") or 0) for e in failed) / 1000,
        "waiting_for_critics": sum(_seconds(e["start"], e["end"]) or 0 for e in critic),
        "waiting_for_the_person": sum(_seconds(e["start"], e["end"]) or 0 for e in person),
    }
    parts = made["model"] + made["tools"] + made["retries"] + made["waiting_for_the_person"]
    made["not_told_apart"] = None if wall is None else max(wall - parts, 0.0)
    return made


def build(kept: list[tuple[str, Json, list[Json], str, int | None]], ledger: Json | None) -> Json:
    """``kept``: for each run, its id, run.json, events, kind and table rows. The rows of every
    level, and each run's split of its wall time with its cuts."""
    lanes = open_at_once(ledger)
    values: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    splits = []
    for run_id, run, events, kind, rows in kept:
        # the base cut is the platform version when the batch names it: versions never pool
        base = run.get("platform") or "all"
        cuts = [base, f"arm: {run.get('arm') or 'logos'}", size_of(rows)]
        if run_id in lanes:
            cuts.append(f"runs open at once: {lanes[run_id]}")
        wall = _seconds(run.get("started"), run.get("finished"))
        for cut in cuts:
            if wall is not None:
                values[("run", kind, cut)].append(wall)
        for e in events:
            if e["kind"] == "workspace" and (took := _seconds(e["start"], e["end"])) is not None:
                for cut in cuts:
                    values[("workspace", e["workspace"], cut)].append(took)
            elif e["layer"] == "model" and e.get("duration_ms") is not None:
                role = (e.get("actor") or "?").split(":")[0]
                values[("model call", f"{e.get('workspace')} / {role}", base)].append(
                    e["duration_ms"] / 1000
                )
            elif e["layer"] == "tool" and e.get("duration_ms") is not None:
                values[("tool", e["kind"], base)].append(e["duration_ms"] / 1000)
            elif (
                e.get("source") == "bench"
                and e["kind"] == "answer"
                and (took := _seconds(e["start"], e["end"])) is not None
            ):
                values[("model call", f"{e.get('workspace')} / person", base)].append(took)
        for space, name, took in phases(events):
            values[("phase", f"{space} / {name}", base)].append(took)
        part = {k: None if v is None else round(v, 1) for k, v in split(run, events).items()}
        splits.append({"run": run_id, "kind": kind, "cuts": cuts[1:], **part,
                       "source": f"{run_id}:events.jsonl"})  # fmt: skip
    bases = {run.get("platform") or "all" for _, run, _, _, _ in kept}
    order = {"run": 0, "workspace": 1, "phase": 2, "model call": 3, "tool": 4}
    rows_ = [row(level, group, cut, v) for (level, group, cut), v in values.items() if v]
    rows_.sort(key=lambda r: (order[r["level"]], r["group"], r["cut"] not in bases, r["cut"]))
    raw = [{"level": level, "group": group, "cut": cut, "seconds": round(x, 3)}
           for (level, group, cut), v in sorted(values.items()) for x in v]  # fmt: skip
    return {"rows": rows_, "splits": splits, "values": raw}


def read(folder: Path) -> list[Json]:
    path = folder / "events.jsonl"
    if not path.is_file():
        return []
    return [json.loads(t) for t in path.read_text(encoding="utf-8").splitlines() if t]
