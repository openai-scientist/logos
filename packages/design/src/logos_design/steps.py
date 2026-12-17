"""The design step states shared by the phase plan and the Design screen."""

from collections.abc import Iterable

from logos_design.explain import NINE_STEPS, SEVEN_STEPS, nine, step_of
from logos_design.model import Protocol
from logos_design.problems import Problem
from logos_design.standard import load, standard_of


def steps(
    status: str, protocol: Protocol | None, problems: Iterable[Problem], running: bool
) -> list[dict]:
    """Where the design stands at each step, for the screen's step list: done, open (with the
    codes that hold it), running, or waiting for an earlier step. Nine steps under ed-1.2 and
    later (ed-methods.html), seven under ed-1.1."""
    nine_steps = nine(standard_of(protocol) if protocol is not None else load())
    held: dict[str, list[str]] = {}
    for p in problems:
        if p.blocking:
            held.setdefault(step_of(p.field, nine_steps=nine_steps), []).append(p.code)
    first, dry_step, last = ("S1", "S8", "S9") if nine_steps else ("B1", "B5", "B6")
    out = []
    for step in NINE_STEPS if nine_steps else SEVEN_STEPS:
        if step == "B0":
            state = "done"
        elif protocol is None:
            state = "open" if step == first else "waiting"
        elif step == dry_step:
            dry = protocol.dry_run
            state = (
                "running"
                if running
                else ("done" if dry is not None and dry.status == "passed" else "open")
            )
            if protocol.question_type == "explore":
                state = "done"
        elif step == last:
            state = {"proposed": "waiting", "approved": "waiting", "committed": "done"}.get(
                status, "open"
            )
        elif (
            step == "S6"
            and protocol.diagnosis is not None
            and protocol.diagnosis.method == ("pending")
        ):
            state = "running" if running else "waiting"
        else:
            state = "open" if step in held else "done"
        out.append({"step": step, "state": state, "held_by": sorted(set(held.get(step, [])))})
    return out
