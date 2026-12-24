"""The design step states shared by the phase plan and the Design screen."""

from collections.abc import Iterable

from logos_design.explain import STEPS, step_of
from logos_design.model import Protocol
from logos_design.problems import Problem


def steps(
    status: str, protocol: Protocol | None, problems: Iterable[Problem], running: bool
) -> list[dict]:
    """Where the design stands at each step, for the screen's step list: done, open (with the
    codes that hold it), running, or waiting for an earlier step."""
    held: dict[str, list[str]] = {}
    for p in problems:
        if p.blocking:
            held.setdefault(step_of(p.field), []).append(p.code)
    out = []
    for step in STEPS:
        if protocol is None:
            state = "open" if step == "estimand" else "waiting"
        elif step == "dry_run":
            dry = protocol.dry_run
            state = (
                "running"
                if running
                else ("done" if dry is not None and dry.status == "passed" else "open")
            )
            if protocol.question_type == "explore":
                state = "done"
        elif step == "lock":
            state = {"proposed": "waiting", "approved": "waiting", "committed": "done"}.get(
                status, "open"
            )
        elif (
            step == "power"
            and protocol.diagnosis is not None
            and protocol.diagnosis.method == "pending"
        ):
            state = "running" if running else "waiting"
        else:
            state = "open" if step in held else "done"
        out.append({"step": step, "state": state, "held_by": sorted(set(held.get(step, [])))})
    return out
