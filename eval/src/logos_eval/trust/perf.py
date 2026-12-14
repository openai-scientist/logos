"""The software measurements of one run, read from the event stream of the public API.

A stamped event is ``(t, payload)``: ``t`` is the client's clock in seconds since the run started.
``turn_block`` turns the events of one turn into one entry of the ``run`` block of
``bench.claims/v1`` (see ``package.run_problems``), ``run_block`` the whole block.

The marks of a turn are net of the time the turn waited for the person:
``t_first_event - t_request`` is latency of the system whether or not an approval came
between. The waiting is kept apart in ``wait_human_s``. It runs from a ``turn.finished`` that
says the turn waits (``waiting_approval`` or ``paused``) to the ``human.answered`` stamp the client
puts when it posts the decision (the next event of the turn when there is none)."""

from __future__ import annotations

import os
import platform
import subprocess
from collections.abc import Iterable, Sequence
from datetime import datetime, timedelta
from typing import Any

ANSWERED = "human.answered"
WAITING = ("waiting_approval", "paused")
#: a label every report of a run with the scripted model carries
DIAGNOSTIC = "chẩn đoán, không phải số benchmark"

Stamped = tuple[float, dict[str, Any]]
TOKENS = ("input_tokens", "output_tokens", "cached_tokens", "reasoning_tokens")


def _new_tokens(usage: dict[str, Any], counted: dict[str, int]) -> dict[str, Any]:
    """What a ``usage`` event adds; the rule of ``s1.api._new_tokens``, which the scorer's side
    may not import. One that counts ``requests`` holds the running totals of the whole turn."""
    if usage.get("requests") is None:
        return usage
    totals = {name: usage.get(name) or 0 for name in TOKENS}
    new = {name: totals[name] - counted.get(name, 0) for name in TOKENS}
    counted.update(totals)
    return {**usage, **new}


def _usd(usages: list[dict[str, Any]], tokens_in: int, tokens_out: int, price: dict | None):
    stated = [u["cost_usd"] for u in usages if u.get("cost_usd") is not None]
    if stated:
        return round(sum(float(c) for c in stated), 6)
    if price is None:
        return None if tokens_in + tokens_out else 0.0
    return round((tokens_in * price["input"] + tokens_out * price["output"]) / 1_000_000, 6)


def turn_block(
    turn_id: str,
    t_request: float,
    events: Iterable[Stamped],
    price: dict[str, float] | None = None,
    timed_out: bool = False,
) -> dict[str, Any]:
    """One entry of ``run.turns`` from the stamped events of one turn."""
    waited, waiting_from = 0.0, None
    first_event = first_token = finished = None
    status, last = "timeout", t_request
    started: dict[str, float] = {}
    tools: list[dict[str, Any]] = []
    usages: list[dict[str, Any]] = []
    counted: dict[str, int] = {}
    new_in = new_out = 0
    spans: list[list[float]] = []  # [first, last] net time of each burst of message.delta
    in_burst = False
    provider_down = False

    def net(t: float) -> float:
        return t - waited

    for t, payload in events:
        kind = payload.get("type")
        if waiting_from is not None:  # the wait ends at the answer, or at the next event
            waited += t - waiting_from
            waiting_from = None
            if kind == ANSWERED:
                continue
        if kind == ANSWERED:
            continue
        if kind == "message.delta":
            if first_event is None:
                first_event = net(t)
            if first_token is None:
                first_token = net(t)
            if in_burst:
                spans[-1][1] = net(t)
            else:
                spans.append([net(t), net(t)])
                in_burst = True
            last = t
            continue
        in_burst = False
        last = t
        if first_event is None:
            first_event = net(t)
        if kind == "tool.started":
            started[str(payload.get("call_id"))] = net(t)
        elif kind == "tool.finished":
            since = started.pop(str(payload.get("call_id")), None)
            took = payload.get("duration_ms")
            seconds = (
                took / 1000 if took is not None else (None if since is None else net(t) - since)
            )
            if seconds is not None:
                entry: dict[str, Any] = {"name": str(payload.get("tool")), "seconds": seconds}
                if payload.get("queue_ms") is not None:
                    entry["queue_s"] = payload["queue_ms"] / 1000
                tools.append(entry)
        elif kind == "usage":
            usages.append(payload)
            fresh = _new_tokens(payload, counted)
            new_in += int(fresh.get("input_tokens") or 0)
            new_out += int(fresh.get("output_tokens") or 0)
        elif kind == "turn.finished":
            if payload.get("status") in WAITING:
                waiting_from = t
            else:
                finished, status = net(t), payload.get("status") or "failed"
                provider_down = payload.get("reason") == "provider_unavailable"
    if waiting_from is not None:  # the stream ended while it waited: the wait is not latency
        waited += last - waiting_from
    if finished is None:
        finished = net(last)
    retried = sum(int((u.get("retries") or {}).get("retries") or 0) for u in usages)
    if status == "done" and not timed_out:
        status = "retried" if retried else "ok"
    elif timed_out or status == "timeout":
        status = "timeout"
    elif status in ("incomplete", "interrupted"):
        status = "ok"  # the caller sends "continue": the turn is not a failure
    else:
        status = "failed"
    stream = sum(end - begin for begin, end in spans)
    calls = _calls(usages)
    # the turn's work as the platform measured it, its waits for the person apart: a resumed
    # turn's usage holds its earlier runs too, so the last one that says it counts
    worked = [u["timing"]["worked_ms"] for u in usages
              if (u.get("timing") or {}).get("worked_ms") is not None]  # fmt: skip
    return {
        "id": turn_id,
        "status": status,
        "t_request": t_request,
        "t_first_event": first_event,
        "t_first_token": first_token,
        "t_finished": finished,
        "wait_human_s": waited,
        "worked_s": worked[-1] / 1000 if worked else None,
        "tools": tools,
        "tokens_in": new_in,
        "tokens_out": new_out,
        "usd": _usd(usages, new_in, new_out, price),
        "stream_s": stream,
        "out_tokens_per_s": (new_out / stream) if stream > 0 and new_out else None,
        "calls": calls,
        "provider_unavailable": provider_down,
    }


def _calls(usages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Tokens by model and role. A usage that counts ``requests`` holds the running totals of the
    whole turn, so only the last of those is read; the others hold one run each."""
    cumulative = [u for u in usages if u.get("requests") is not None]
    chosen = [u for u in usages if u.get("requests") is None] + cumulative[-1:]
    found: dict[tuple[str, str], list[int]] = {}
    for usage in chosen:
        for call in usage.get("calls") or []:
            key = (str(call.get("model") or "?"), str(call.get("role") or "-"))
            tally = found.setdefault(key, [0, 0])
            tally[0] += int(call.get("input_tokens") or 0)
            tally[1] += int(call.get("output_tokens") or 0)
    return [
        {"model": m, "role": r, "tokens_in": a, "tokens_out": b} for (m, r), (a, b) in found.items()
    ]


def _overlap(start: float, end: float, spans: Sequence[tuple[float, float]]) -> float:
    return sum(max(0.0, min(end, b) - max(start, a)) for a, b in spans)


def phase_blocks(
    progress: Sequence[tuple[float, list[dict[str, Any]]]],
    waits: Sequence[tuple[float, float]],
) -> list[dict[str, Any]]:
    """Each phase of the nine: the system time between its start and its end, and the time the
    person kept it waiting inside that span. ``progress`` is every read of the progress of the
    Workspace, stamped; ``waits`` the (from, to) of every wait for the person."""
    opened: dict[str, float] = {}
    order: list[str] = []
    names: dict[str, str] = {}
    closed: dict[str, float] = {}
    for t, phases in progress:
        for phase in phases:
            key = phase["key"]
            names[key] = phase.get("name", key)
            if phase["state"] == "in_progress" and key not in opened:
                opened[key] = t
                order.append(key)
            elif phase["state"] == "done":
                opened.setdefault(key, t)
                if key not in order:
                    order.append(key)
                closed[key] = t
            elif phase["state"] == "not_started":
                closed.pop(key, None)
    blocks = []
    for key in order:
        if key not in closed:
            continue
        begin, end = opened[key], closed[key]
        human = _overlap(begin, end, waits)
        blocks.append(
            {
                "name": names[key],
                "system_s": max(0.0, end - begin - human),
                "wait_human_s": human,
            }
        )
    return blocks


def machine() -> dict[str, Any]:
    """The class of the machine, as the report of every run must say it. Docker is asked; when
    it does not answer the field says so."""
    try:
        docker = subprocess.run(
            ["docker", "version", "--format", "{{.Server.Version}}"],
            capture_output=True,
            text=True,
            timeout=20,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        docker = ""
    memory = None
    try:
        import ctypes

        class _Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (f"f{i}", ctypes.c_ulonglong) for i in range(7)
            ]

        status = _Status()
        status.length = ctypes.sizeof(_Status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):  # type: ignore[attr-defined]
            memory = round(status.f0 / 2**30, 1)
    except (AttributeError, OSError, ImportError):
        try:
            memory = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
        except (AttributeError, ValueError, OSError):
            memory = None
    return {
        "machine_class": os.environ.get("BENCH_MACHINE_CLASS") or "unnamed",
        "cores": os.cpu_count(),
        "ram_gib": memory,
        "os": platform.platform(),
        "docker": docker or "unknown",
        "start": os.environ.get("BENCH_START", "unknown"),  # "cold" or "warm", said by the person
    }


def commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=20
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def run_block(
    started_at: datetime,
    wall_s: float,
    turns: list[dict[str, Any]],
    phases: list[dict[str, Any]],
    outcome: str,
    *,
    api_errors: int = 0,
    models: Sequence[str] = (),
    role: str = "agent",
    reproduce: dict[str, Any] | None = None,
    diagnostic: bool = False,
    where: dict[str, Any] | None = None,
    sha: str | None = None,
) -> dict[str, Any]:
    """The ``run`` block of a package: the software numbers of one run, in the shape
    ``eval/BENCHMARKS.md`` documents (``api_errors[{code, count}]``, ``models[{name, role}]``)."""
    where = where if where is not None else machine()
    block: dict[str, Any] = {
        "started": started_at.isoformat(),
        "finished": (started_at + timedelta(seconds=wall_s)).isoformat(),
        "outcome": outcome,
        "turns": turns,
        "phases": phases,
        "api_errors": [{"code": "5xx or no answer", "count": api_errors}] if api_errors else [],
        "provider_unavailable": sum(1 for t in turns if t.get("provider_unavailable")),
        "models": [{"name": name, "role": role} for name in sorted(models)],
        "machine_class": where.get("machine_class"),
        "machine": where,
        "commit": sha if sha is not None else commit(),
    }
    if reproduce is not None:
        block["reproduce"] = reproduce
    if diagnostic:
        block["label"] = DIAGNOSTIC
    return block
