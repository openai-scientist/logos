"""Where the wall time of a run went, from the events the Platform already records.

    python -m logos_eval.run_latency EVENTS.jsonl

Buckets, in seconds: the student (a gate open until its answer), the PI's thinking (a consultation
requested until its decision), the wait after the PI's advice (the recommendation until the stage's
next decision is recorded), and the engine, which is the wall time the other three leave. The
engine bucket holds the model calls, the tools and the code of the stages."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterable, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any


def _at(event: Mapping[str, Any]) -> float:
    return datetime.fromisoformat(str(event["ts"]).replace("Z", "+00:00")).timestamp()


def run_latency(events: Iterable[Mapping[str, Any]]) -> dict[str, float]:
    """The seconds of ``student``, ``pi``, ``after_advice`` and ``engine``, and the ``wall``."""
    rows = sorted(events, key=_at)
    if not rows:
        return dict.fromkeys(("wall", "student", "pi", "after_advice", "engine"), 0.0)
    opened: dict[tuple[str, str], float] = {}
    asked: dict[str, float] = {}
    advised: dict[str, float] = {}
    total = dict.fromkeys(("student", "pi", "after_advice"), 0.0)
    for event in rows:
        kind, now = event.get("type"), _at(event)
        payload = event.get("payload") or {}
        stage = str(event.get("stage_run_id") or "")
        gate = (stage, str(payload.get("gate_id")))
        if kind == "run.gate_opened":
            opened[gate] = now
        elif kind == "run.gate_closed" and gate in opened:
            total["student"] += now - opened.pop(gate)
        elif kind == "pi.consultation_requested":
            asked[str(payload.get("consultation_id"))] = now
        elif kind == "pi.decision":
            start = asked.pop(str(payload.get("consultation_id")), None)
            total["pi"] += now - start if start is not None else 0.0
        elif kind == "pi.recommendation":
            advised[stage] = now
        elif kind == "decision.recorded" and stage in advised:
            total["after_advice"] += now - advised.pop(stage)
    wall = _at(rows[-1]) - _at(rows[0])
    engine = max(0.0, wall - sum(total.values()))
    return {"wall": wall, **total, "engine": engine}


def main(argv: list[str]) -> None:
    lines = Path(argv[0]).read_text(encoding="utf-8").splitlines()
    report = run_latency(json.loads(line) for line in lines if line.strip())
    for name, seconds in report.items():
        share = f"{100 * seconds / report['wall']:.0f}%" if report["wall"] else "-"
        print(f"{name:<13}{seconds / 60:6.1f}m {share:>5}")


if __name__ == "__main__":
    main(sys.argv[1:])
